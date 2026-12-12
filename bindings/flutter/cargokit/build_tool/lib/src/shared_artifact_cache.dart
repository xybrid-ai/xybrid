/// xybrid addition — not part of upstream cargokit.
///
/// A user-level cache of precompiled binaries, shared by every app and project
/// on the machine.
///
/// Upstream keeps downloads under the consuming app's build directory only, so
/// `flutter clean` — or simply starting a second project — fetches the same
/// signed binary again. For xybrid that is a static library well over 100 MB.
///
/// Each use verifies the cached manifest's signature and checks the gzip
/// assets against its sizes and hashes. Invalid entries are cache misses.
///
////// The cache is an optimisation and must never fail a build. Every file-system
/// error here degrades to "cache miss" or "not stored".
library;

import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:ed25519_edwards/ed25519_edwards.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as path;

import 'cargo.dart';
import 'natives_manifest.dart';

final _log = Logger('shared_artifact_cache');

/// Writes [bytes] to [finalPath] through a temporary sibling and a rename, so
/// an interrupted build can never leave a truncated file behind under a name
/// that later builds trust.
void writeFileAtomically(String finalPath, List<int> bytes) {
  final suffix = '$pid.${Random().nextInt(1 << 32).toRadixString(16)}.tmp';
  final temp = File('$finalPath.$suffix');
  try {
    temp.writeAsBytesSync(bytes, flush: true);
    temp.renameSync(finalPath);
  } catch (_) {
    if (temp.existsSync()) {
      temp.deleteSync();
    }
    rethrow;
  }
}

class SharedArtifactCache {
  SharedArtifactCache(this.rootDir);

  /// Relocates the cache (for example into a directory a CI system persists
  /// between runs). Set to an empty value to turn the shared cache off.
  static const overrideVariable = 'XYBRID_PRECOMPILED_CACHE_DIR';

  /// Entries untouched for this long are removed the next time something new
  /// is stored. Every SDK release adds a directory of several hundred MB, so
  /// without pruning the cache only ever grows.
  static const defaultMaxAge = Duration(days: 90);

  static const _lastUsedMarker = '.last-used';

  /// Only directories named like a cargokit crate hash are ever pruned, so
  /// pointing [overrideVariable] at a directory that holds other things cannot
  /// delete them.
  static final _crateHashPattern = RegExp(r'^[0-9a-f]{32}$');

  final String rootDir;

  /// Resolves the cache location, or `null` when it is disabled or there is no
  /// home directory to put it in (some sandboxes and CI containers).
  ///
  /// Defaults to `~/.xybrid/cache/precompiled`, next to the SDK's model cache
  /// and the iOS ONNX Runtime cache.
  ///
  /// The home directory is read the way `rustup.dart` reads it: `USERPROFILE`
  /// on Windows, `HOME` everywhere else. On Windows `HOME` is only set by Git
  /// Bash / MSYS, as a POSIX-style path (`/c/Users/name`) that `dart:io` would
  /// resolve against the current drive's root — a cache in the wrong place
  /// that builds started from cmd or PowerShell would never find.
  static SharedArtifactCache? fromEnvironment({
    Map<String, String>? environment,
    bool? isWindows,
  }) {
    final env = environment ?? Platform.environment;
    final override = env[overrideVariable];
    if (override != null) {
      return override.trim().isEmpty ? null : SharedArtifactCache(override);
    }
    final windows = isWindows ?? Platform.isWindows;
    final home = env[windows ? 'USERPROFILE' : 'HOME'];
    if (home == null || home.isEmpty) {
      return null;
    }
    final context =
        path.Context(style: windows ? path.Style.windows : path.Style.posix);
    return SharedArtifactCache(
        context.join(home, '.xybrid', 'cache', 'precompiled'));
  }

  VerifiedManifest? readManifest({
    required CrateInfo crate,
    required String crateHash,
    required PublicKey publicKey,
  }) {
    final name = manifestName(crate.version);
    try {
      final bytes = File(path.join(rootDir, crateHash, name)).readAsBytesSync();
      final signature =
          File(path.join(rootDir, crateHash, '$name.sig')).readAsBytesSync();
      final verified = VerifiedManifest.verify(bytes, signature, publicKey,
          crate: crate, crateHash: crateHash);
      _markUsed(crateHash);
      return verified;
    } on FormatException catch (e) {
      _log.warning('Ignoring cached $name: ${e.message}');
      return null;
    } on FileSystemException {
      return null;
    }
  }

  void storeManifest(VerifiedManifest signed) {
    final name = manifestName(signed.manifest.version);
    _store(signed.manifest.crateHash, '$name.sig', signed.signature);
    _store(signed.manifest.crateHash, name, signed.bytes);
  }

  Uint8List? readAsset(String crateHash, NativeAsset asset) {
    try {
      final bytes =
          File(path.join(rootDir, crateHash, asset.asset)).readAsBytesSync();
      if (!asset.matches(bytes)) {
        _log.warning(
            'Ignoring cached ${asset.asset}: size or SHA-256 mismatch.');
        return null;
      }
      _markUsed(crateHash);
      return bytes;
    } on FileSystemException {
      return null;
    }
  }

  void storeAsset(String crateHash, NativeAsset asset, Uint8List bytes) {
    _store(crateHash, asset.asset, bytes);
  }

  void _store(String crateHash, String name, Uint8List bytes) {
    try {
      final dir = Directory(path.join(rootDir, crateHash))
        ..createSync(recursive: true);
      writeFileAtomically(path.join(dir.path, name), bytes);
      _markUsed(crateHash);
    } on FileSystemException catch (e) {
      _log.info('Could not store $name in cache $rootDir: $e');
    }
  }

  /// Removes crate-hash directories, other than [keepHash], that have not been
  /// used for [maxAge].
  void pruneStale({
    required String keepHash,
    Duration maxAge = defaultMaxAge,
    DateTime? now,
  }) {
    final reference = now ?? DateTime.now();
    try {
      final root = Directory(rootDir);
      if (!root.existsSync()) {
        return;
      }
      for (final dir in root.listSync().whereType<Directory>()) {
        final name = path.basename(dir.path);
        if (name == keepHash || !_crateHashPattern.hasMatch(name)) {
          continue;
        }
        final marker = File(path.join(dir.path, _lastUsedMarker));
        final lastUsed = marker.existsSync()
            ? marker.lastModifiedSync()
            : dir.statSync().modified;
        if (reference.difference(lastUsed) > maxAge) {
          _log.fine('Pruning shared cache entry $name, last used $lastUsed');
          dir.deleteSync(recursive: true);
        }
      }
    } on FileSystemException catch (e) {
      _log.fine('Could not prune the shared cache at $rootDir: $e');
    }
  }

  void _markUsed(String crateHash) {
    final marker = File(path.join(rootDir, crateHash, _lastUsedMarker));
    try {
      if (!marker.existsSync()) {
        marker.createSync(recursive: true);
      }
      marker.setLastModifiedSync(DateTime.now());
    } on FileSystemException catch (e) {
      _log.fine('Could not update ${marker.path}: $e');
    }
  }
}
