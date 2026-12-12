import 'dart:io';
import 'dart:typed_data';

import 'package:build_tool/src/natives_manifest.dart';
import 'package:build_tool/src/shared_artifact_cache.dart';
import 'package:ed25519_edwards/ed25519_edwards.dart';
import 'package:path/path.dart' as path;
import 'package:test/test.dart';

import 'native_fixture.dart';

const hash = '0123456789abcdef0123456789abcdef';
const otherHash = 'fedcba9876543210fedcba9876543210';

void main() {
  late NativeFixture fixture;
  late Directory temp;
  late SharedArtifactCache cache;

  setUp(() {
    fixture = NativeFixture()
      ..writeCrate()
      ..sign();
    temp = fixture.root;
    cache = SharedArtifactCache(path.join(temp.path, 'shared'));
  });

  tearDown(() => temp.deleteSync(recursive: true));

  VerifiedManifest? readManifest({PublicKey? key}) => cache.readManifest(
      crate: fixture.crate,
      crateHash: fixture.hash,
      publicKey: key ?? fixture.keys.publicKey);

  VerifiedManifest signed() => VerifiedManifest.verify(
      fixture.assets[fixture.name]!,
      fixture.assets['${fixture.name}.sig']!,
      fixture.keys.publicKey,
      crate: fixture.crate,
      crateHash: fixture.hash);

  test('rejects malformed signatures without throwing', () {
    for (final bytes in [Uint8List(0), Uint8List(3), Uint8List(64)]) {
      expect(signatureVerifies(fixture.keys.publicKey, signed().bytes, bytes),
          isFalse);
    }
  });

  group('fromEnvironment', () {
    test('defaults to ~/.xybrid/cache/precompiled', () {
      final resolved = SharedArtifactCache.fromEnvironment(
          environment: {'HOME': '/home/u'}, isWindows: false);

      expect(resolved!.rootDir, '/home/u/.xybrid/cache/precompiled');
    });

    test('uses USERPROFILE on Windows', () {
      final resolved = SharedArtifactCache.fromEnvironment(
          environment: {'USERPROFILE': r'C:\Users\u'}, isWindows: true);

      expect(resolved!.rootDir, r'C:\Users\u\.xybrid\cache\precompiled');
    });

    test('ignores the POSIX-style HOME that Git Bash sets on Windows', () {
      final resolved = SharedArtifactCache.fromEnvironment(
        environment: {'HOME': '/c/Users/u', 'USERPROFILE': r'C:\Users\u'},
        isWindows: true,
      );

      expect(resolved!.rootDir, r'C:\Users\u\.xybrid\cache\precompiled');
    });

    test('is disabled on Windows when only a POSIX-style HOME exists', () {
      expect(
          SharedArtifactCache.fromEnvironment(
              environment: {'HOME': '/c/Users/u'}, isWindows: true),
          isNull);
    });

    test('ignores USERPROFILE off Windows', () {
      final resolved = SharedArtifactCache.fromEnvironment(
        environment: {'HOME': '/home/u', 'USERPROFILE': r'C:\Users\u'},
        isWindows: false,
      );

      expect(resolved!.rootDir, '/home/u/.xybrid/cache/precompiled');
    });

    test('honours the override variable', () {
      final resolved = SharedArtifactCache.fromEnvironment(environment: {
        'HOME': '/home/u',
        SharedArtifactCache.overrideVariable: '/ci/cache',
      }, isWindows: false);

      expect(resolved!.rootDir, '/ci/cache');
    });

    test('is disabled by an empty override or a missing home', () {
      expect(
          SharedArtifactCache.fromEnvironment(environment: {
            'HOME': '/home/u',
            SharedArtifactCache.overrideVariable: '',
          }, isWindows: false),
          isNull);
      expect(
          SharedArtifactCache.fromEnvironment(
              environment: {}, isWindows: false),
          isNull);
    });
  });

  group('manifest and asset cache', () {
    test('misses when nothing was stored', () {
      expect(readManifest(), isNull);
    });

    test('reads a signed manifest and misses with a different key', () {
      cache.storeManifest(signed());
      expect(readManifest()!.bytes, signed().bytes);
      expect(readManifest(key: generateKey().publicKey), isNull);
    });

    test('misses when a cached signature is missing or modified', () {
      cache.storeManifest(signed());
      final file =
          File(path.join(cache.rootDir, fixture.hash, '${fixture.name}.sig'));
      file.writeAsBytesSync(Uint8List(64));
      expect(readManifest(), isNull);
      file.deleteSync();
      expect(readManifest(), isNull);
    });

    test('rechecks cached asset size and hash', () {
      final asset = signed().manifest.artifacts.first;
      final payload = fixture.assets[asset.asset]!;
      cache.storeAsset(fixture.hash, asset, payload);
      expect(cache.readAsset(fixture.hash, asset), payload);
      final fil = File(path.join(cache.rootDir, fixture.hash, asset.asset));
      fil.writeAsBytesSync(payload.sublist(1));
      expect(cache.readAsset(fixture.hash, asset), isNull);
      payload[0] ^= 1;
      fil.writeAsBytesSync(payload);
      expect(cache.readAsset(fixture.hash, asset), isNull);
    });

    test('stores the files atomically and updates last-used', () {
      cache.storeManifest(signed());
      final names = Directory(path.join(cache.rootDir, fixture.hash))
          .listSync()
          .map((file) => path.basename(file.path));
      expect(names,
          unorderedEquals([fixture.name, '${fixture.name}.sig', '.last-used']));
    });

    test('misses when the cache cannot be created', () {
      File(cache.rootDir).writeAsStringSync('not a directory');
      expect(() => cache.storeManifest(signed()), returnsNormally);
      expect(readManifest(), isNull);
    });
  });

  group('pruneStale', () {
    void storeEntry(String key) {
      final manifest = signed().manifest;
      final asset = manifest.artifacts.first;
      cache.storeAsset(key, asset, fixture.assets[asset.asset]!);
    }

    final now = DateTime(2026, 9, 18);

    void age(String crateHash, Duration age) =>
        File(path.join(cache.rootDir, crateHash, '.last-used'))
            .setLastModifiedSync(now.subtract(age));

    test('removes entries unused for longer than the maximum age', () {
      storeEntry(hash);
      storeEntry(otherHash);
      age(otherHash, const Duration(days: 120));

      cache.pruneStale(keepHash: hash, now: now);

      expect(
          Directory(path.join(cache.rootDir, otherHash)).existsSync(), isFalse);
      expect(Directory(path.join(cache.rootDir, hash)).existsSync(), isTrue);
    });

    test('keeps recent entries and always keeps the current hash', () {
      storeEntry(hash);
      storeEntry(otherHash);
      age(otherHash, const Duration(days: 30));
      age(hash, const Duration(days: 400));

      cache.pruneStale(keepHash: hash, now: now);

      expect(
          Directory(path.join(cache.rootDir, otherHash)).existsSync(), isTrue);
      expect(Directory(path.join(cache.rootDir, hash)).existsSync(), isTrue);
    });

    test('never touches directories that are not crate hashes', () {
      final unrelated = Directory(path.join(cache.rootDir, 'my-other-stuff'))
        ..createSync(recursive: true);
      File(path.join(unrelated.path, '.last-used'))
        ..createSync()
        ..setLastModifiedSync(now.subtract(const Duration(days: 999)));

      cache.pruneStale(keepHash: hash, now: now);

      expect(unrelated.existsSync(), isTrue);
    });
  });
}
