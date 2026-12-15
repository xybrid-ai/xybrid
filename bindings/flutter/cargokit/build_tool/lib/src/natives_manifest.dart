import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:ed25519_edwards/ed25519_edwards.dart';

import 'artifact_compression.dart';
import 'cargo.dart';
import 'target.dart';

String sha256Hex(List<int> bytes) => sha256.convert(bytes).toString();

String manifestName(String version) => 'xybrid-flutter-v$version.manifest.json';

String releaseAssetName(String version, Target target, String file) {
  final extension = file.endsWith('.dll.lib')
      ? '.dll.lib'
      : file.substring(file.lastIndexOf('.'));
  return 'xybrid-flutter-v$version-${target.rust}$extension$compressedExtension';
}

Uri releaseAssetUri(String prefix, String version, String name) {
  final base = Uri.parse(
      Platform.environment['XYBRID_PRECOMPILED_URL_PREFIX'] ?? prefix);
  final segments = base.pathSegments.toList();
  if (segments.isNotEmpty && segments.last.isEmpty) {
    segments.removeLast();
  }
  return base.replace(pathSegments: [...segments, 'v$version', name]);
}

class NativeAsset {
  const NativeAsset({
    required this.target,
    required this.file,
    required this.asset,
    required this.size,
    required this.sha256,
  });

  final Target target;
  final String file;
  final String asset;
  final int size;
  final String sha256;

  bool matches(List<int> bytes) =>
      bytes.length == size && sha256Hex(bytes) == sha256;

  Uint8List unpack(List<int> bytes) {
    try {
      return decompressArtifact(bytes);
    } on FormatException catch (error) {
      throw FormatException('Verification failed for $asset: ${error.message}');
    }
  }

  Map<String, Object> toJson() => {
        'target': target.rust,
        'file': file,
        'asset': asset,
        'size': size,
        'sha256': sha256,
      };
}

class NativesManifest {
  const NativesManifest({
    required this.package,
    required this.version,
    required this.crateHash,
    required this.commit,
    required this.nativeInputsDigest,
    required this.artifacts,
  });

  final String package;
  final String version;
  final String crateHash;
  final String commit;
  final String nativeInputsDigest;
  final List<NativeAsset> artifacts;

  static final _crateHash = RegExp(r'^[0-9a-f]{32}$');
  static final _commit = RegExp(r'^[0-9a-f]{40}$');
  static final _sha256 = RegExp(r'^[0-9a-f]{64}$');

  static Iterable<({Target target, String file, String asset})> expectedAssets(
      CrateInfo crate) sync* {
    for (final target in Target.released) {
      for (final file in getArtifactNames(
          target: target, libraryName: crate.libName, remote: true)) {
        yield (
          target: target,
          file: file,
          asset: releaseAssetName(crate.version, target, file),
        );
      }
    }
  }

  Map<String, Object> toJson() => {
        'schema': 1,
        'package': package,
        'version': version,
        'crate_hash': crateHash,
        'commit': commit,
        'native_inputs_digest': nativeInputsDigest,
        'artifacts': artifacts.map((asset) => asset.toJson()).toList(),
      };

  static NativesManifest verifyAndParse(
    Uint8List bytes,
    Uint8List signature,
    PublicKey publicKey, {
    required CrateInfo crate,
    required String crateHash,
  }) {
    if (!signatureVerifies(publicKey, bytes, signature)) {
      throw const FormatException('Manifest signature verification failed.');
    }
    final json = jsonDecode(utf8.decode(bytes));
    if (json is! Map<String, dynamic> ||
        json['schema'] is! int ||
        json['schema'] != 1 ||
        json['package'] is! String ||
        json['version'] is! String ||
        !_isHex(json['crate_hash'], _crateHash) ||
        !_isHex(json['commit'], _commit) ||
        !_isHex(json['native_inputs_digest'], _sha256) ||
        json['artifacts'] is! List) {
      throw const FormatException('Invalid Flutter natives manifest.');
    }
    if (json['package'] != crate.packageName ||
        json['version'] != crate.version) {
      throw FormatException('Manifest package or version differs from '
          '${crate.packageName} ${crate.version}.');
    }
    if (json['crate_hash'] != crateHash) {
      throw const FormatException(
          'Local Flutter crate differs from the release.');
    }

    final remaining = {
      for (final expected in expectedAssets(crate)) expected.asset: expected,
    };
    final artifacts = <NativeAsset>[];
    for (final row in json['artifacts'] as List) {
      if (row is! Map<String, dynamic>) {
        throw const FormatException(
            'Invalid artifact in Flutter natives manifest.');
      }
      final expected = remaining.remove(row['asset']);
      final size = row['size'];
      if (expected == null ||
          row['target'] != expected.target.rust ||
          row['file'] != expected.file ||
          size is! int ||
          size <= 0 ||
          !_isHex(row['sha256'], _sha256)) {
        throw FormatException(
            'Unexpected or invalid Flutter native asset: ${row['asset']}');
      }
      artifacts.add(NativeAsset(
        target: expected.target,
        file: expected.file,
        asset: expected.asset,
        size: size,
        sha256: row['sha256'] as String,
      ));
    }
    if (remaining.isNotEmpty) {
      throw FormatException(
          'Manifest is missing assets: ${remaining.keys.join(', ')}');
    }

    return NativesManifest(
      package: crate.packageName,
      version: crate.version,
      crateHash: crateHash,
      commit: json['commit'] as String,
      nativeInputsDigest: json['native_inputs_digest'] as String,
      artifacts: List.unmodifiable(artifacts),
    );
  }

  Iterable<NativeAsset> forTarget(Target target) =>
      artifacts.where((asset) => asset.target.rust == target.rust);

  static bool _isHex(Object? value, RegExp pattern) =>
      value is String && pattern.hasMatch(value);
}

/// Whether [signature] is a valid ed25519 signature of [bytes] under [key].
///
/// Never throws. `ed25519_edwards` answers `false` for a signature of the
/// wrong length today, but "a bad signature means try the next source" is a
/// property callers rely on to keep a build going, so it must not hinge on how
/// one library version treats malformed input.
bool signatureVerifies(PublicKey key, Uint8List bytes, Uint8List signature) {
  try {
    return verify(key, bytes, signature);
  } catch (_) {
    return false;
  }
}

/// The signed bytes travel together so a cache can preserve the original encoding.
class VerifiedManifest {
  const VerifiedManifest._(this.manifest, this.bytes, this.signature);

  final NativesManifest manifest;
  final Uint8List bytes;
  final Uint8List signature;

  factory VerifiedManifest.verify(
      Uint8List bytes, Uint8List signature, PublicKey publicKey,
      {required CrateInfo crate, required String crateHash}) {
    final manifest = NativesManifest.verifyAndParse(bytes, signature, publicKey,
        crate: crate, crateHash: crateHash);
    return VerifiedManifest._(manifest, bytes, signature);
  }
}
