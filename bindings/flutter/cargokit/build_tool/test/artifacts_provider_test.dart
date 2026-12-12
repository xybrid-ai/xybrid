import 'dart:io';

import 'package:build_tool/src/artifacts_provider.dart';
import 'package:build_tool/src/builder.dart';
import 'package:build_tool/src/options.dart';
import 'package:build_tool/src/shared_artifact_cache.dart';
import 'package:build_tool/src/target.dart';
import 'package:logging/logging.dart';
import 'package:path/path.dart' as path;
import 'package:test/test.dart';

import 'native_fixture.dart';

void main() {
  late NativeFixture fixture;
  late HttpServer server;
  late SharedArtifactCache shared;
  late List<String> messages;
  final linux = Target.forRustTriple(NativeFixture.linux)!;
  final windows = Target.forRustTriple(NativeFixture.windows)!;

  setUp(() async {
    fixture = NativeFixture();
    server = await fixture.serve();
    fixture.writeCrate(prefix: 'http://127.0.0.1:${server.port}/download/');
    fixture.sign();
    shared = SharedArtifactCache(path.join(fixture.root.path, 'shared'));
    messages = [];
    Logger.root.level = Level.INFO;
    final subscription =
        Logger.root.onRecord.listen((record) => messages.add(record.message));
    addTearDown(subscription.cancel);
  });

  tearDown(() async {
    await server.close(force: true);
    fixture.root.deleteSync(recursive: true);
  });

  ArtifactProvider provider(
    String app, {
    bool useSharedCache = true,
    bool? usePrecompiledBinaries,
    Future<List<Artifact>> Function(Target target)? buildFromSource,
  }) =>
      ArtifactProvider(
        environment: BuildEnvironment(
          configuration: BuildConfiguration.debug,
          crateOptions:
              CargokitCrateOptions.load(manifestDir: fixture.rust.path),
          targetTempDir: path.join(fixture.root.path, app),
          manifestDir: fixture.rust.path,
          crateInfo: fixture.crate,
          isAndroid: false,
        ),
        userOptions: CargokitUserOptions(
            usePrecompiledBinaries: usePrecompiledBinaries,
            verboseLogging: false),
        resolveSharedCache: () => useSharedCache ? shared : null,
        buildFromSource: buildFromSource,
      );

  String linuxAsset() => fixture.assets.keys
      .singleWhere((name) => name.endsWith('${linux.rust}.so.gz'));

  Matcher failsWith(String reason) =>
      throwsA(isA<SourceBuildUnavailableException>()
          .having((error) => error.toString(), 'message', contains(reason)));

  test('downloads once and reuses the verified shared cache without requests',
      () async {
    final first = await provider('first').getArtifacts([linux]);
    expect(File(first[linux]!.single.path).readAsStringSync(),
        'libxybrid_flutter_ffi.so');
    expect(fixture.requests, [
      '/download/v${fixture.crate.version}/${fixture.name}',
      '/download/v${fixture.crate.version}/${fixture.name}.sig',
      '/download/v${fixture.crate.version}/${linuxAsset()}',
    ]);
    expect(messages, contains(endsWith('(downloaded)')));

    fixture.requests.clear();
    final second = await provider('second').getArtifacts([linux]);
    expect(fixture.requests, isEmpty);
    expect(messages, contains(endsWith('(shared cache)')));
    expect(second[linux]!.single.path, isNot(first[linux]!.single.path));
    expect(File(second[linux]!.single.path).readAsBytesSync(),
        File(first[linux]!.single.path).readAsBytesSync());

    await provider('second', useSharedCache: false).getArtifacts([linux]);
    expect(fixture.requests, isEmpty);
    expect(messages, contains(endsWith('(cached)')));
  });

  test('repairs a damaged per-app copy using verified compressed bytes',
      () async {
    final first = await provider('app').getArtifacts([linux]);
    final file = File(first[linux]!.single.path)..writeAsStringSync('corrupt');
    fixture.requests.clear();
    await provider('app', useSharedCache: false).getArtifacts([linux]);
    expect(file.readAsStringSync(), 'libxybrid_flutter_ffi.so');
    expect(fixture.requests, isEmpty);
  });

  test('leaves an unchanged per-app copy untouched', () async {
    final first = await provider('app').getArtifacts([linux]);
    final file = File(first[linux]!.single.path);
    final old = DateTime(2020);
    file.setLastModifiedSync(old);
    await provider('app').getArtifacts([linux]);
    // A rewrite, even of the same bytes, would bump the timestamp.
    expect(file.lastModifiedSync(), old);
    expect(file.readAsStringSync(), 'libxybrid_flutter_ffi.so');
  });

  test('replaces a per-app copy it cannot read', () async {
    final first = await provider('app').getArtifacts([linux]);
    final file = File(first[linux]!.single.path);
    Process.runSync('chmod', ['000', file.path]);
    try {
      file.readAsBytesSync();
      markTestSkipped('this user can still read a mode 000 file');
      return;
    } on FileSystemException {
      // Unreadable, as intended.
    }
    await provider('app').getArtifacts([linux]);
    expect(file.readAsStringSync(), 'libxybrid_flutter_ffi.so');
  }, testOn: '!windows');

  test('provides both Windows files only when both have verified', () async {
    final importLib =
        fixture.assets.keys.singleWhere((name) => name.endsWith('.dll.lib.gz'));
    final original = fixture.assets.remove(importLib)!;
    await expectLater(
        provider('app').getArtifacts([windows]), failsWith('HTTP 404'));
    final appDir = Directory(
        path.join(fixture.root.path, 'app', 'precompiled', fixture.hash));
    expect(
        appDir.listSync().where((file) => file.path.endsWith('.dll')), isEmpty);

    fixture.assets[importLib] = original;
    final result = await provider('app').getArtifacts([windows]);
    expect(result[windows]!.map((file) => file.finalFileName),
        ['xybrid_flutter_ffi.dll', 'xybrid_flutter_ffi.dll.lib']);
  });

  test('builds every target from source when one has no precompiled library',
      () async {
    // A monorepo checkout, where a source build is possible, that opted into
    // precompiled binaries. Linux restores from the release; Windows cannot.
    File(path.join(fixture.root.path, 'Cargo.toml'))
        .writeAsStringSync('[workspace]\nmembers = ["rust"]\n');
    fixture.assets.remove(fixture.assets.keys
        .singleWhere((name) => name.endsWith('.dll.lib.gz')));
    final built = <Target>[];
    final result = await provider('app', usePrecompiledBinaries: true,
        buildFromSource: (target) async {
      built.add(target);
      return [Artifact(path: 'built-$target', finalFileName: 'lib')];
    }).getArtifacts([linux, windows]);
    // The downloaded Linux library may hold different workspace code than a
    // local build, so it must not ship next to one.
    expect(built, [linux, windows]);
    expect(result[linux]!.single.path, 'built-$linux');
    expect(result[windows]!.single.path, 'built-$windows');
  });

  test('rejects corrupted bytes even at the signed size', () async {
    fixture.assets[linuxAsset()]![0] ^= 1;
    await expectLater(provider('app').getArtifacts([linux]),
        failsWith('size or SHA-256 mismatch'));
  });

  test('rejects a signed asset mapped to the wrong target', () async {
    final json = fixture.manifestJson();
    final assets = json['artifacts'] as List<Map<String, Object>>;
    assets.singleWhere((row) => row['target'] == linux.rust)['target'] =
        windows.rust;
    fixture.sign(json);
    await expectLater(provider('app').getArtifacts([linux]),
        failsWith('Unexpected or invalid Flutter native asset'));
  });

  test('rejects a signed manifest for a different version', () async {
    fixture.sign(fixture.manifestJson()..['version'] = '0.22.0');
    await expectLater(provider('app').getArtifacts([linux]),
        failsWith('package or version differs'));
  });

  test('rejects a signed manifest for a different checkout', () async {
    fixture.sign(fixture.manifestJson()..['crate_hash'] = 'e' * 32);
    await expectLater(provider('app').getArtifacts([linux]),
        failsWith('Local Flutter crate differs'));
  });

  test('rejects a bad signature before requesting any library', () async {
    fixture.assets['${fixture.name}.sig']![0] ^= 1;
    await expectLater(provider('app').getArtifacts([linux]),
        failsWith('Manifest signature verification failed'));
    expect(fixture.requests, hasLength(2));
  });

  test('reports an unpublished version', () async {
    fixture.assets.clear();
    await expectLater(provider('app').getArtifacts([linux]),
        failsWith('No precompiled Flutter natives published'));
  });
}
