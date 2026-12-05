import 'dart:typed_data';

import 'package:build_tool/src/cargo.dart';
import 'package:build_tool/src/natives_manifest.dart';
import 'package:test/test.dart';

import 'native_fixture.dart';

void main() {
  late NativeFixture fixture;
  setUp(() {
    fixture = NativeFixture()..writeCrate();
  });
  tearDown(() => fixture.root.deleteSync(recursive: true));

  NativesManifest parse() => NativesManifest.verifyAndParse(
      fixture.assets[fixture.name]!,
      fixture.assets['${fixture.name}.sig']!,
      fixture.keys.publicKey,
      crate: fixture.crate,
      crateHash: fixture.hash);

  test('verifies the exact bytes before decoding JSON', () {
    fixture.sign();
    fixture.assets[fixture.name] = Uint8List.fromList([0xff]);
    expect(
        parse,
        throwsA(isA<FormatException>().having(
            (error) => error.message, 'message', contains('signature'))));
  });

  test('parses all ten assets and distinguishes a Windows import library', () {
    fixture.sign();
    final manifest = parse();
    expect(manifest.artifacts, hasLength(10));
    expect(
        manifest.artifacts.map((asset) => asset.target).toSet(), hasLength(9));
    expect(
        manifest.artifacts.map((asset) => asset.asset),
        contains(
            'xybrid-flutter-v0.23.0-dev.1-x86_64-pc-windows-msvc.dll.lib.gz'));
    expect(manifest.nativeInputsDigest, NativeFixture.digest);
  });

  test('rejects incomplete, duplicate and path-bearing entries', () {
    for (final mutate in <void Function(List<Map<String, Object>>)>[
      (rows) => rows.removeLast(),
      (rows) => rows.add(rows.first),
      (rows) => rows.first['asset'] = '../library.gz',
      (rows) => rows.first['file'] = r'..\library.dll',
      (rows) => rows.first['size'] = 0,
      (rows) => rows.first['sha256'] = '0' * 32,
    ]) {
      final json = fixture.manifestJson();
      mutate(json['artifacts'] as List<Map<String, Object>>);
      fixture.sign(json);
      expect(parse, throwsFormatException);
    }
  });

  test('reads the literal Cargo package version', () {
    final crate = CrateInfo.parseManifest(
        '[package]\nname = "crate"\nversion = "1.2.3-rc.1"\n');
    expect(crate.version, '1.2.3-rc.1');
    expect(
        () => CrateInfo.parseManifest(
            '[package]\nname = "crate"\nversion.workspace = true\n'),
        throwsA(isA<ManifestException>()));
  });
}
