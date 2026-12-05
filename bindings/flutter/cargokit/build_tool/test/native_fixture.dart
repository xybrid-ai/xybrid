import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:build_tool/src/artifact_compression.dart';
import 'package:build_tool/src/cargo.dart';
import 'package:build_tool/src/crate_hash.dart';
import 'package:build_tool/src/natives_manifest.dart';
import 'package:ed25519_edwards/ed25519_edwards.dart' as ed25519;
import 'package:hex/hex.dart';
import 'package:path/path.dart' as path;

class NativeFixture {
  NativeFixture()
      : root = Directory.systemTemp.createTempSync('flutter-natives-test');

  static const commit = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';
  static const digest =
      'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
  static const linux = 'x86_64-unknown-linux-gnu';
  static const windows = 'x86_64-pc-windows-msvc';

  final Directory root;
  final keys = ed25519.generateKey();
  final requests = <String>[];
  final assets = <String, Uint8List>{};

  late final rust = Directory(path.join(root.path, 'rust'))..createSync();
  String get hash => CrateHash.compute(rust.path);
  late final crate = CrateInfo.load(rust.path);
  late final name = manifestName(crate.version);

  void writeCrate({String prefix = 'https://example.invalid/download/'}) {
    Directory(path.join(rust.path, 'src')).createSync(recursive: true);
    File(path.join(rust.path, 'src', 'lib.rs'))
        .writeAsStringSync('pub fn run() {}');
    File(path.join(rust.path, 'Cargo.toml')).writeAsStringSync('''
[package]
name = "xybrid_flutter"
version = "0.23.0-dev.1"
edition.workspace = true

[lib]
name = "xybrid_flutter_ffi"
''');
    File(path.join(rust.path, 'cargokit.yaml')).writeAsStringSync('''
precompiled_binaries:
  url_prefix: "$prefix"
  public_key: "${HEX.encode(keys.publicKey.bytes)}"
''');
  }

  Map<String, Object> manifestJson() {
    final artifacts = <NativeAsset>[];
    for (final entry in NativesManifest.expectedAssets(crate)) {
      final bytes = assets.putIfAbsent(
          entry.asset, () => compressArtifact(utf8.encode(entry.file)));
      artifacts.add(NativeAsset(
          target: entry.target,
          file: entry.file,
          asset: entry.asset,
          size: bytes.length,
          sha256: sha256Hex(bytes)));
    }
    return NativesManifest(
      package: crate.packageName,
      version: crate.version,
      crateHash: hash,
      commit: commit,
      nativeInputsDigest: digest,
      artifacts: artifacts,
    ).toJson();
  }

  void sign([Map<String, Object>? json]) {
    final bytes =
        Uint8List.fromList(utf8.encode(jsonEncode(json ?? manifestJson())));
    assets[name] = bytes;
    assets['$name.sig'] = ed25519.sign(keys.privateKey, bytes);
  }

  Future<HttpServer> serve() async {
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    server.listen((request) async {
      requests.add(request.uri.path);
      final parts = request.uri.pathSegments;
      final body = parts.length == 3 &&
              parts[0] == 'download' &&
              parts[1] == 'v${crate.version}'
          ? assets[parts.last]
          : null;
      if (body == null) {
        request.response.statusCode = HttpStatus.notFound;
      } else {
        request.response.add(body);
      }
      await request.response.close();
    });
    return server;
  }

  Directory writeAssets() {
    final local = Directory(path.join(root.path, 'assets'))..createSync();
    for (final entry in assets.entries) {
      File(path.join(local.path, entry.key)).writeAsBytesSync(entry.value);
    }
    return local;
  }
}
