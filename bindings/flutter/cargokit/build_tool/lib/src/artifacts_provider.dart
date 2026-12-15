/// This is copied from Cargokit (which is the official way to use it currently)
/// Details: https://fzyzcjy.github.io/flutter_rust_bridge/manual/integrate/builtin

import 'dart:io';
import 'dart:typed_data';

import 'package:collection/collection.dart';
import 'package:http/http.dart' show ClientException;
import 'package:logging/logging.dart';
import 'package:path/path.dart' as path;

import 'builder.dart';
import 'crate_hash.dart';
import 'natives_manifest.dart';
import 'options.dart';
import 'release_downloads.dart';
import 'rustup.dart';
import 'shared_artifact_cache.dart';
import 'target.dart';

export 'target.dart' show AritifactType;

class Artifact {
  /// File system location of the artifact.
  final String path;

  /// Actual file name that the artifact should have in destination folder.
  final String finalFileName;

  AritifactType get type {
    if (finalFileName.endsWith('.dll') ||
        finalFileName.endsWith('.dll.lib') ||
        finalFileName.endsWith('.pdb') ||
        finalFileName.endsWith('.so') ||
        finalFileName.endsWith('.dylib')) {
      return AritifactType.dylib;
    } else if (finalFileName.endsWith('.lib') || finalFileName.endsWith('.a')) {
      return AritifactType.staticlib;
    } else {
      throw Exception('Unknown artifact type for $finalFileName');
    }
  }

  Artifact({
    required this.path,
    required this.finalFileName,
  });
}

final _log = Logger('artifacts_provider');

class ArtifactProvider {
  ArtifactProvider({
    required this.environment,
    required this.userOptions,
    SharedArtifactCache? Function()? resolveSharedCache,
    Future<List<Artifact>> Function(Target target)? buildFromSource,
  })  : _resolveSharedCache =
            resolveSharedCache ?? SharedArtifactCache.fromEnvironment,
        _buildOverride = buildFromSource;

  /// Where the user-level cache lives. A seam for tests, which must not read
  /// or write the real `~/.xybrid`.
  final SharedArtifactCache? Function() _resolveSharedCache;

  /// Builds one target from source. A seam for tests, which must not run
  /// cargo; `null` runs [_buildFromSource].
  final Future<List<Artifact>> Function(Target target)? _buildOverride;

  final BuildEnvironment environment;
  final CargokitUserOptions userOptions;

  /// Whether precompiled binaries should be used for this crate.
  ///
  /// xybrid deviates from upstream cargokit here. Upstream's default is "build
  /// from source whenever Rustup is installed", which silently disabled
  /// precompiled binaries for every consumer who had ever installed Rust and
  /// dropped them into a build the published package cannot perform (#338).
  ///
  /// The default is resolved per crate location instead:
  ///
  /// * Published package — no workspace root, no sibling crates. Precompiled
  ///   binaries are the only viable path, so they are used regardless of the
  ///   local toolchain.
  /// * Monorepo checkout — upstream's rule applies. Source builds matter here
  ///   because [CrateHash] only covers `rust/`, so edits to `xybrid-core`,
  ///   `xybrid-sdk` or `xybrid-ffi-facade` do not change the artifact key and a
  ///   precompiled binary would silently ship stale code.
  ///
  /// An explicit `use_precompiled_binaries` in `cargokit_options.yaml` always
  /// wins.
  late final bool usePrecompiledBinaries = userOptions.usePrecompiledBinaries ??
      (_sourceBuildBlocker() != null || Rustup.executablePath() == null);

  Future<Map<Target, List<Artifact>>> getArtifacts(List<Target> targets) async {
    final failures = <String>{};
    final result = await _getPrecompiledArtifacts(targets, failures);

    final pendingTargets = List.of(targets);
    pendingTargets.removeWhere((element) => result.containsKey(element));

    if (pendingTargets.isEmpty) {
      return result;
    }

    // xybrid addition. Upstream cargokit falls straight through to a source
    // build here. The published `xybrid_flutter` package cannot be built from
    // source — see `_sourceBuildBlocker` — so that fallback used to surface as
    // an unrelated cargo error (#338). Stop with an actionable message instead.
    final blocker = _sourceBuildBlocker();
    if (blocker != null) {
      throw SourceBuildUnavailableException(
        targets: pendingTargets,
        blocker: blocker,
        precompiledFailure: failures.join(' '),
        precompiledEnabled: usePrecompiledBinaries &&
            environment.crateOptions.precompiledBinaries != null,
      );
    }

    // Rebuild every requested target, including the ones a precompiled library
    // already covers, as upstream cargokit does. [CrateHash] does not cover
    // the workspace crates, so a precompiled library can hold different
    // xybrid-core code than a local build, and keeping it next to one would put
    // two revisions in one app (an APK's arm64 and x86_64 slices, say).
    final build = _buildOverride ?? _buildFromSource;
    for (final target in targets) {
      result[target] = await build(target);
    }
    return result;
  }

  late final Rustup _rustup = Rustup();

  Future<List<Artifact>> _buildFromSource(Target target) async {
    final builder = RustBuilder(target: target, environment: environment);
    builder.prepare(_rustup);
    _log.info('Building ${environment.crateInfo.packageName} for $target');
    final targetDir = await builder.build();
    // For local build accept both static and dynamic libraries.
    final artifactNames = <String>{
      ...getArtifactNames(
        target: target,
        libraryName: environment.crateInfo.libName,
        aritifactType: AritifactType.dylib,
        remote: false,
      ),
      ...getArtifactNames(
        target: target,
        libraryName: environment.crateInfo.libName,
        aritifactType: AritifactType.staticlib,
        remote: false,
      )
    };
    return artifactNames
        .map((artifactName) => Artifact(
              path: path.join(targetDir, artifactName),
              finalFileName: artifactName,
            ))
        .where((element) => File(element.path).existsSync())
        .toList();
  }

  /// Returns a description of why this crate cannot be built from source in
  /// its current location, or `null` if a source build is viable.
  ///
  /// Both checks below hold inside the monorepo and fail in the package
  /// published to pub.dev, which ships `rust/` without the workspace root it
  /// inherits from and without the sibling crates its path dependencies point
  /// at.
  String? _sourceBuildBlocker() {
    final manifestFile = File(path.join(environment.manifestDir, 'Cargo.toml'));
    if (!manifestFile.existsSync()) {
      return 'no Cargo.toml in ${environment.manifestDir}';
    }
    final manifest = manifestFile.readAsStringSync();

    if (RegExp(r'workspace\s*=\s*true').hasMatch(manifest) &&
        _workspaceRootDir() == null) {
      return 'Cargo.toml inherits fields from a workspace root '
          '(`workspace = true`) but no workspace root exists above '
          '${environment.manifestDir}';
    }

    final missingPathDeps = RegExp(r'path\s*=\s*"([^"]+)"')
        .allMatches(manifest)
        .map((m) => m.group(1)!)
        .where((dep) =>
            !Directory(path.normalize(path.join(environment.manifestDir, dep)))
                .existsSync())
        .toSet();
    if (missingPathDeps.isNotEmpty) {
      return 'Cargo.toml has path dependencies that are not present: '
          '${missingPathDeps.join(', ')}';
    }

    return null;
  }

  /// Nearest ancestor directory holding a `Cargo.toml` with a `[workspace]`
  /// table, or `null` if there is none.
  String? _workspaceRootDir() {
    var dir = Directory(environment.manifestDir).absolute;
    while (true) {
      final manifest = File(path.join(dir.path, 'Cargo.toml'));
      if (manifest.existsSync() &&
          RegExp(r'^\s*\[workspace[\].]', multiLine: true)
              .hasMatch(manifest.readAsStringSync())) {
        return dir.path;
      }
      if (dir.parent.path == dir.path) {
        return null;
      }
      dir = dir.parent;
    }
  }

  Future<Map<Target, List<Artifact>>> _getPrecompiledArtifacts(
      List<Target> targets, Set<String> failures) async {
    final config = environment.crateOptions.precompiledBinaries;
    if (!usePrecompiledBinaries || config == null || targets.isEmpty) {
      _log.fine('Precompiled binaries are disabled');
      return {};
    }

    final crate = environment.crateInfo;
    final crateHash = CrateHash.compute(environment.manifestDir);
    final appCache = SharedArtifactCache(
        path.join(environment.targetTempDir, 'precompiled'));
    final sharedCache = _resolveSharedCache();
    final downloads = NativeReleaseDownloads(config.uriPrefix, crate.version);

    VerifiedManifest? readManifest(SharedArtifactCache? cache) =>
        cache?.readManifest(
            crate: crate, crateHash: crateHash, publicKey: config.publicKey);

    final VerifiedManifest signed;
    try {
      final local = readManifest(appCache) ?? readManifest(sharedCache);
      if (local != null) {
        signed = local;
      } else {
        final name = manifestName(crate.version);
        final bytes = await downloads.read(name);
        final signature = await downloads.read('$name.sig');
        signed = VerifiedManifest.verify(bytes, signature, config.publicKey,
            crate: crate, crateHash: crateHash);
        sharedCache?.storeManifest(signed);
      }
      appCache.storeManifest(signed);
    } on FormatException catch (e) {
      failures.add(e.message);
      _log.warning(e.message);
      return {};
    } on IOException catch (e) {
      failures.add('Could not download the Flutter natives manifest: $e');
      return {};
    } on ClientException catch (e) {
      failures.add('Could not download the Flutter natives manifest: $e');
      return {};
    }

    final result = <Target, List<Artifact>>{};
    for (final target in targets) {
      final assets = signed.manifest.forTarget(target);
      if (assets.isEmpty) {
        failures.add('No precompiled libraries are published for $target.');
        continue;
      }
      try {
        result[target] = await _restoreTarget(
            target, assets, crateHash, appCache, sharedCache, downloads);
      } on FormatException catch (e) {
        final message = '$target: ${e.message}';
        failures.add(message);
        _log.warning(message);
      } on IOException catch (e) {
        failures.add('Could not prepare precompiled libraries for $target: $e');
      } on ClientException catch (e) {
        failures
            .add('Could not download precompiled libraries for $target: $e');
      }
    }
    return result;
  }

  Future<List<Artifact>> _restoreTarget(
    Target target,
    Iterable<NativeAsset> assets,
    String crateHash,
    SharedArtifactCache appCache,
    SharedArtifactCache? sharedCache,
    NativeReleaseDownloads downloads,
  ) async {
    final unpacked = <NativeAsset, Uint8List>{};
    var source = 'cached';
    for (final asset in assets) {
      var bytes = appCache.readAsset(crateHash, asset);
      if (bytes == null) {
        bytes = sharedCache?.readAsset(crateHash, asset);
        if (bytes == null) {
          bytes = await _tryDownloadArtifact(downloads, asset);
          sharedCache?.storeAsset(crateHash, asset, bytes);
          sharedCache?.pruneStale(keepHash: crateHash);
          source = 'downloaded';
        } else if (source == 'cached') {
          source = 'shared cache';
        }
        appCache.storeAsset(crateHash, asset, bytes);
      }
      unpacked[asset] = asset.unpack(bytes);
    }

    // A target is usable only after every file (including a Windows import
    // library) is verified and decoded.
    final dir = Directory(path.join(appCache.rootDir, crateHash))
      ..createSync(recursive: true);
    final artifacts = <Artifact>[];
    for (final entry in unpacked.entries) {
      final file = entry.key.file;
      final output = path.join(dir.path, '${target.rust}_$file');
      // Rewrite only a missing or different copy. Comparing reads the file;
      // rewriting writes a temporary copy of a library that can exceed 100 MB,
      // flushes and renames it, on every warm build.
      if (!_holds(output, entry.value)) {
        writeFileAtomically(output, entry.value);
      }
      artifacts.add(Artifact(path: output, finalFileName: file));
    }
    _log.info('Using precompiled ${environment.crateInfo.packageName} '
        'for $target ($source)');
    return artifacts;
  }

  Future<Uint8List> _tryDownloadArtifact(
      NativeReleaseDownloads downloads, NativeAsset asset) async {
    final bytes = await downloads.read(asset.asset);
    if (!asset.matches(bytes)) {
      throw FormatException(
          'Verification failed for ${asset.asset}: size or SHA-256 mismatch.');
    }
    return bytes;
  }
}

/// Whether [file] exists and holds exactly [bytes].
bool _holds(String file, List<int> bytes) {
  final existing = File(file);
  try {
    return existing.existsSync() &&
        existing.lengthSync() == bytes.length &&
        const ListEquality<int>().equals(existing.readAsBytesSync(), bytes);
  } on FileSystemException {
    // An unreadable copy is replaced, as it was before this check existed.
    return false;
  }
}

/// Thrown when precompiled binaries did not cover every target and the crate
/// cannot be built from source either.
class SourceBuildUnavailableException implements Exception {
  SourceBuildUnavailableException({
    required this.targets,
    required this.blocker,
    required this.precompiledEnabled,
    required this.precompiledFailure,
  });

  /// Targets left without an artifact.
  final List<Target> targets;

  /// Why the source-build fallback cannot succeed.
  final String blocker;

  /// Whether precompiled binaries were attempted before this fallback.
  final bool precompiledEnabled;
  final String precompiledFailure;

  @override
  String toString() {
    return [
      ' ',
      'No native library available for: ${targets.join(', ')}.',
      ' ',
      if (precompiledEnabled) precompiledFailure,
      if (precompiledEnabled)
        'Building from source is not possible here:'
      else
        'Precompiled binaries are disabled (`use_precompiled_binaries: false`), '
            'and building from source is not possible here:',
      ' ',
      '  $blocker',
      ' ',
      if (!precompiledEnabled)
        'Remove `use_precompiled_binaries: false` from cargokit_options.yaml '
            'to use the precompiled binaries.'
      else
        'Please report this at https://github.com/xybrid-ai/xybrid/issues '
            'with the target above and your Flutter version.',
      ' ',
    ].join('\n');
  }
}
