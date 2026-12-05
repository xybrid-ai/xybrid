import 'dart:io';
import 'dart:typed_data';

import 'package:logging/logging.dart';
import 'package:path/path.dart' as path;

import 'cargo.dart';
import 'crate_hash.dart';
import 'natives_manifest.dart';
import 'options.dart';
import 'release_downloads.dart';
import 'target.dart';

final _log = Logger('verify_binaries');

class VerifyBinaries {
  VerifyBinaries({
    required this.manifestDir,
    this.localDir,
    this.expectedNativeInputsDigest,
    this.targets = const [],
  });

  final String manifestDir;
  final String? localDir;
  final String? expectedNativeInputsDigest;
  final List<Target> targets;

  Future<void> run() async {
    final crate = CrateInfo.load(manifestDir);
    final config = CargokitCrateOptions.load(manifestDir: manifestDir);
    final precompiled = config.precompiledBinaries;
    if (precompiled == null) {
      throw ArgumentError('Crate does not support precompiled binaries.');
    }
    final downloads =
        NativeReleaseDownloads(precompiled.uriPrefix, crate.version);
    final local = localDir;

    Future<Uint8List> read(String name) => local == null
        ? downloads.read(name)
        : File(path.join(local, name)).readAsBytes();

    final name = manifestName(crate.version);
    final bytes = await read(name);
    final signature = await read('$name.sig');
    final manifest = NativesManifest.verifyAndParse(
        bytes, signature, precompiled.publicKey,
        crate: crate, crateHash: CrateHash.compute(manifestDir));
    if (expectedNativeInputsDigest != null &&
        manifest.nativeInputsDigest != expectedNativeInputsDigest) {
      throw FormatException(
          'Flutter native inputs differ from the staged build '
          'at ${manifest.commit}. Expected $expectedNativeInputsDigest, '
          'found ${manifest.nativeInputsDigest}.');
    }

    for (final target in targets.isEmpty ? Target.released : targets) {
      for (final asset in manifest.forTarget(target)) {
        final compressed = await read(asset.asset);
        if (!asset.matches(compressed)) {
          throw FormatException('Verification failed for ${asset.asset}: '
              'size or SHA-256 mismatch.');
        }
        asset.unpack(compressed);
        _log.info('Verified ${asset.asset}');
      }
    }
  }
}
