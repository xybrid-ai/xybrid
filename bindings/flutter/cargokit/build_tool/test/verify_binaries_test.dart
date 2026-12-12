import 'dart:io';
import 'dart:typed_data';

import 'package:build_tool/src/target.dart';
import 'package:build_tool/src/verify_binaries.dart';
import 'package:test/test.dart';

import 'native_fixture.dart';

void main() {
  late NativeFixture fixture;
  late HttpServer server;

  setUp(() async {
    fixture = NativeFixture();
    server = await fixture.serve();
    fixture.writeCrate(prefix: 'http://127.0.0.1:${server.port}/download/');
    fixture.sign();
  });
  tearDown(() async {
    await server.close(force: true);
    fixture.root.deleteSync(recursive: true);
  });

  test('verifies all local release assets with no HTTP requests', () async {
    await VerifyBinaries(
      manifestDir: fixture.rust.path,
      localDir: fixture.writeAssets().path,
      expectedNativeInputsDigest: NativeFixture.digest,
    ).run();
    expect(fixture.requests, isEmpty);
  });

  test('downloads the manifest, signature and every asset', () async {
    await VerifyBinaries(manifestDir: fixture.rust.path).run();
    expect(fixture.requests, hasLength(12));
  });

  test('downloads only the selected Windows target when requested', () async {
    await VerifyBinaries(
      manifestDir: fixture.rust.path,
      targets: [Target.forRustTriple(NativeFixture.windows)!],
    ).run();
    expect(fixture.requests, hasLength(4));
    expect(fixture.requests.last, endsWith('.dll.lib.gz'));
  });

  test('rejects native-input mismatch before downloading libraries', () async {
    await expectLater(
      VerifyBinaries(
              manifestDir: fixture.rust.path,
              expectedNativeInputsDigest: 'c' * 64)
          .run(),
      throwsFormatException,
    );
    expect(fixture.requests, hasLength(2));
  });

  test('rejects a missing library', () async {
    fixture.assets.removeWhere((name, _) => name.endsWith('.dll.lib.gz'));
    await expectLater(VerifyBinaries(manifestDir: fixture.rust.path).run(),
        throwsFormatException);
  });

  test('rejects signed bytes that are not valid gzip', () async {
    final library = fixture.assets.keys.first;
    fixture.assets[library] = Uint8List.fromList([1, 2, 3, 4]);
    fixture.sign();
    await expectLater(VerifyBinaries(manifestDir: fixture.rust.path).run(),
        throwsFormatException);
  });

  test('uses the environment URL override with the pinned public key',
      () async {
    fixture.writeCrate();
    fixture.sign();
    final result = await Process.run(Platform.resolvedExecutable, [
      'run',
      'bin/build_tool.dart',
      'verify-binaries',
      '--manifest-dir',
      fixture.rust.path,
    ], environment: {
      'XYBRID_PRECOMPILED_URL_PREFIX':
          'http://127.0.0.1:${server.port}/download',
    });
    expect(result.exitCode, 0, reason: '${result.stdout}\n${result.stderr}');
    expect(fixture.requests, hasLength(12));
  });
}
