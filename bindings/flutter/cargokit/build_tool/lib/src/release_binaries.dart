import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:collection/collection.dart';
import 'package:ed25519_edwards/ed25519_edwards.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as path;

import 'artifact_compression.dart';
import 'builder.dart';
import 'cargo.dart';
import 'crate_hash.dart';
import 'natives_manifest.dart';
import 'options.dart';
import 'rustup.dart';
import 'shared_artifact_cache.dart' show writeFileAtomically;
import 'target.dart';

final _log = Logger('release_binaries');

class StageBinaries {
  StageBinaries({
    required this.manifestDir,
    required this.outputDir,
    required this.targets,
    this.prebuiltArtifacts = const {},
    this.androidSdkLocation,
    this.androidNdkVersion,
    this.androidMinSdkVersion,
    this.tempDir,
  });

  final String manifestDir;
  final String outputDir;
  final List<Target> targets;
  final Map<String, String> prebuiltArtifacts;
  final String? androidSdkLocation;
  final String? androidNdkVersion;
  final int? androidMinSdkVersion;
  final String? tempDir;

  Future<void> run() async {
    final crate = CrateInfo.load(manifestDir);
    Directory(outputDir).createSync(recursive: true);

    final temporaryBuild = tempDir == null &&
            targets.any((target) => !prebuiltArtifacts.containsKey(target.rust))
        ? Directory.systemTemp.createTempSync('flutter-natives-')
        : null;
    Rustup? rustup;
    try {
      for (final target in targets) {
        var inputDir = prebuiltArtifacts[target.rust];
        if (inputDir == null) {
          final builder = RustBuilder(
            target: target,
            environment: BuildEnvironment(
              configuration: BuildConfiguration.release,
              crateOptions: CargokitCrateOptions.load(manifestDir: manifestDir),
              targetTempDir: tempDir ?? temporaryBuild!.path,
              manifestDir: manifestDir,
              crateInfo: crate,
              isAndroid: target.android != null,
              androidSdkPath: androidSdkLocation,
              androidNdkVersion: androidNdkVersion,
              androidMinSdkVersion: androidMinSdkVersion,
            ),
          );
          builder.prepare(rustup ??= Rustup());
          inputDir = await builder.build();
        }
        for (final file in getArtifactNames(
            target: target, libraryName: crate.libName, remote: true)) {
          final bytes = File(path.join(inputDir, file)).readAsBytesSync();
          if (bytes.isEmpty) {
            throw FormatException('Empty library for $target: $file');
          }
          final compressed = compressArtifact(bytes);
          if (!const ListEquality<int>()
              .equals(decompressArtifact(compressed), bytes)) {
            throw FormatException(
                'Compressed library does not round-trip: $file');
          }
          final asset = releaseAssetName(crate.version, target, file);
          writeFileAtomically(path.join(outputDir, asset), compressed);
          _log.info('Staged $asset');
        }
      }
    } finally {
      temporaryBuild?.deleteSync(recursive: true);
    }
  }
}

void signManifest({
  required String manifestDir,
  required String stagedDir,
  required String outputDir,
  required String commit,
  required String nativeInputsDigest,
  required PrivateKey privateKey,
}) {
  final crate = CrateInfo.load(manifestDir);
  final crateHash = CrateHash.compute(manifestDir);
  final config = CargokitCrateOptions.load(manifestDir: manifestDir);
  final publicKey = config.precompiledBinaries?.publicKey;
  if (publicKey == null) {
    throw ArgumentError('No precompiled binaries public key in cargokit.yaml.');
  }

  final expected = NativesManifest.expectedAssets(crate).toList();
  final names = expected.map((entry) => entry.asset).toSet();
  final staged = Directory(stagedDir).listSync(followLinks: false);
  final actual =
      staged.whereType<File>().map((file) => path.basename(file.path)).toSet();
  final missing = names.difference(actual);
  final unexpected = staged
      .where((entry) =>
          entry is! File || !names.contains(path.basename(entry.path)))
      .map((entry) => path.basename(entry.path));
  if (missing.isNotEmpty || unexpected.isNotEmpty) {
    throw FormatException('Expected exactly the Flutter native assets. '
        'Missing: ${missing.join(', ')}. Unexpected: ${unexpected.join(', ')}.');
  }

  final artifacts = <NativeAsset>[];
  for (final entry in expected) {
    final bytes = File(path.join(stagedDir, entry.asset)).readAsBytesSync();
    artifacts.add(NativeAsset(
      target: entry.target,
      file: entry.file,
      asset: entry.asset,
      size: bytes.length,
      sha256: sha256Hex(bytes),
    ));
  }
  final manifest = NativesManifest(
    package: crate.packageName,
    version: crate.version,
    crateHash: crateHash,
    commit: commit,
    nativeInputsDigest: nativeInputsDigest,
    artifacts: artifacts,
  );
  final bytes =
      Uint8List.fromList(utf8.encode('${jsonEncode(manifest.toJson())}\n'));
  final signature = sign(privateKey, bytes);
  NativesManifest.verifyAndParse(bytes, signature, publicKey,
      crate: crate, crateHash: crateHash);

  Directory(outputDir).createSync(recursive: true);
  final name = manifestName(crate.version);
  writeFileAtomically(path.join(outputDir, '$name.sig'), signature);
  writeFileAtomically(path.join(outputDir, name), bytes);
  _log.info('Signed $name for ${artifacts.length} Flutter native assets');
}

List<Target> parseReleaseTargets(List<String> triples) => triples.map((triple) {
      final target = Target.forRustTriple(triple);
      if (!Target.released.contains(target)) {
        throw ArgumentError('Unsupported Flutter release target: $triple');
      }
      return target!;
    }).toList(growable: false);
