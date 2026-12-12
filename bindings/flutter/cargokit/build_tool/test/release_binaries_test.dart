import 'dart:io';

import 'package:build_tool/src/artifact_compression.dart';
import 'package:build_tool/src/natives_manifest.dart';
import 'package:build_tool/src/release_binaries.dart';
import 'package:build_tool/src/target.dart';
import 'package:path/path.dart' as path;
import 'package:test/test.dart';

import 'native_fixture.dart';

void main() {
  late NativeFixture fixture;
  late Directory staged;
  late Directory input;

  setUp(() {
    fixture = NativeFixture()..writeCrate();
    staged = Directory(path.join(fixture.root.path, 'staged'))..createSync();
    input = Directory(path.join(fixture.root.path, 'prebuilt'))..createSync();
    for (final asset in NativesManifest.expectedAssets(fixture.crate)) {
      File(path.join(input.path, asset.file)).writeAsStringSync(asset.file);
    }
  });
  tearDown(() => fixture.root.deleteSync(recursive: true));

  Future<void> stage(List<Target> targets) => StageBinaries(
        manifestDir: fixture.rust.path,
        outputDir: staged.path,
        targets: targets,
        prebuiltArtifacts: {
          for (final target in targets) target.rust: input.path
        },
      ).run();

  void sign() => signManifest(
      manifestDir: fixture.rust.path,
      stagedDir: staged.path,
      outputDir: staged.path,
      commit: NativeFixture.commit,
      nativeInputsDigest: NativeFixture.digest,
      privateKey: fixture.keys.privateKey);

  test(
      'stages versioned gzip files that round-trip and signs their exact hashes',
      () async {
    await stage(Target.released);
    expect(staged.listSync(), hasLength(10));
    sign();
    expect(staged.listSync(), hasLength(12));

    final manifest = NativesManifest.verifyAndParse(
        File(path.join(staged.path, fixture.name)).readAsBytesSync(),
        File(path.join(staged.path, '${fixture.name}.sig')).readAsBytesSync(),
        fixture.keys.publicKey,
        crate: fixture.crate,
        crateHash: fixture.hash);
    for (final artifact in manifest.artifacts) {
      final compressed =
          File(path.join(staged.path, artifact.asset)).readAsBytesSync();
      expect(artifact.matches(compressed), isTrue);
      expect(
          String.fromCharCodes(decompressArtifact(compressed)), artifact.file);
    }
  });

  test('refuses a missing or stray staged file', () async {
    expect(sign, throwsFormatException);
    await stage(Target.released);
    File(path.join(staged.path, 'stray.gz')).writeAsStringSync('stray');
    expect(sign, throwsFormatException);
    expect(File(path.join(staged.path, fixture.name)).existsSync(), isFalse);
  });

  test('fails if the Windows import library is missing', () async {
    File(path.join(input.path, 'xybrid_flutter_ffi.dll.lib')).deleteSync();
    await expectLater(stage([Target.forRustTriple(NativeFixture.windows)!]),
        throwsA(isA<FileSystemException>()));
  });
}
