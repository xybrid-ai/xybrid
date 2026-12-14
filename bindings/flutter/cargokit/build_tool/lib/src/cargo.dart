/// This is copied from Cargokit (which is the official way to use it currently)
/// Details: https://fzyzcjy.github.io/flutter_rust_bridge/manual/integrate/builtin

import 'dart:io';

import 'package:path/path.dart' as path;
import 'package:toml/toml.dart';

class ManifestException {
  ManifestException(this.message, {required this.fileName});

  final String? fileName;
  final String message;

  @override
  String toString() {
    if (fileName != null) {
      return 'Failed to parse package manifest at $fileName: $message';
    } else {
      return 'Failed to parse package manifest: $message';
    }
  }
}

class CrateInfo {
  CrateInfo({
    required this.packageName,
    required this.version,
    this.libraryName,
  });

  final String packageName;
  final String version;

  /// The library name from [lib] section, if specified.
  /// Falls back to packageName if not set.
  final String? libraryName;

  /// Get the actual library name (prefers [lib] name over package name).
  String get libName => libraryName ?? packageName;

  static CrateInfo parseManifest(String manifest, {final String? fileName}) {
    final toml = TomlDocument.parse(manifest);
    final package = toml.toMap()['package'];
    if (package == null) {
      throw ManifestException('Missing package section', fileName: fileName);
    }
    final name = package['name'];
    if (name == null) {
      throw ManifestException('Missing package name', fileName: fileName);
    }
    final version = package['version'];
    if (version is! String ||
        !RegExp(r'^[0-9][0-9A-Za-z.+-]*$').hasMatch(version)) {
      throw ManifestException('Expected a literal package version',
          fileName: fileName);
    }
    // Check for [lib] section with custom name
    final lib = toml.toMap()['lib'];
    final libName = lib != null ? lib['name'] : null;
    return CrateInfo(packageName: name, version: version, libraryName: libName);
  }

  static CrateInfo load(String manifestDir) {
    final manifestFile = File(path.join(manifestDir, 'Cargo.toml'));
    final manifest = manifestFile.readAsStringSync();
    return parseManifest(manifest, fileName: manifestFile.path);
  }
}
