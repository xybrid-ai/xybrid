/// This is copied from Cargokit (which is the official way to use it currently)
/// Details: https://fzyzcjy.github.io/flutter_rust_bridge/manual/integrate/builtin

import 'dart:io';

import 'package:args/command_runner.dart';
import 'package:ed25519_edwards/ed25519_edwards.dart';
import 'package:hex/hex.dart';
import 'package:logging/logging.dart';

import 'android_environment.dart';
import 'artifacts_provider.dart';
import 'build_cmake.dart';
import 'build_gradle.dart';
import 'build_pod.dart';
import 'logging.dart';
import 'options.dart';
import 'release_binaries.dart';
import 'util.dart';
import 'verify_binaries.dart';

final log = Logger('build_tool');

abstract class BuildCommand extends Command {
  Future<void> runBuildCommand(CargokitUserOptions options);

  @override
  Future<void> run() async {
    final options = CargokitUserOptions.load();

    if (options.verboseLogging ||
        Platform.environment['CARGOKIT_VERBOSE'] == '1') {
      enableVerboseLogging();
    }

    await runBuildCommand(options);
  }
}

class BuildPodCommand extends BuildCommand {
  @override
  final name = 'build-pod';

  @override
  final description = 'Build cocoa pod library';

  @override
  Future<void> runBuildCommand(CargokitUserOptions options) async {
    final build = BuildPod(userOptions: options);
    await build.build();
  }
}

class BuildGradleCommand extends BuildCommand {
  @override
  final name = 'build-gradle';

  @override
  final description = 'Build android library';

  @override
  Future<void> runBuildCommand(CargokitUserOptions options) async {
    final build = BuildGradle(userOptions: options);
    await build.build();
  }
}

class BuildCMakeCommand extends BuildCommand {
  @override
  final name = 'build-cmake';

  @override
  final description = 'Build CMake library';

  @override
  Future<void> runBuildCommand(CargokitUserOptions options) async {
    final build = BuildCMake(userOptions: options);
    await build.build();
  }
}

class GenKeyCommand extends Command {
  @override
  final name = 'gen-key';

  @override
  final description = 'Generate key pair for signing precompiled binaries';

  @override
  void run() {
    final kp = generateKey();
    final private = HEX.encode(kp.privateKey.bytes);
    final public = HEX.encode(kp.publicKey.bytes);
    print("Private Key: $private");
    print("Public Key: $public");
  }
}

class StageBinariesCommand extends Command {
  StageBinariesCommand() {
    argParser
      ..addOption('manifest-dir', mandatory: true, help: 'Crate directory')
      ..addOption('output-dir', mandatory: true, help: 'Stage gzip assets here')
      ..addMultiOption('target', help: 'Rust target triple. Can be repeated.')
      ..addMultiOption('prebuilt-artifact',
          help:
              'Use a built library from <rust-triple>=<dir>. Can be repeated.')
      ..addOption('android-sdk-location')
      ..addOption('android-ndk-version')
      ..addOption('android-min-sdk-version')
      ..addOption('temp-dir', help: 'Cargo target directory')
      ..addFlag('verbose', abbr: 'v', negatable: false);
  }

  @override
  final name = 'stage-binaries';

  @override
  final description = 'Stage gzip libraries for a versioned GitHub release';

  @override
  Future<void> run() async {
    final args = argResults!;
    if (args['verbose'] as bool) {
      enableVerboseLogging();
    }
    final targets = parseReleaseTargets(args['target'] as List<String>);
    if (targets.isEmpty) {
      throw ArgumentError('Pass at least one --target.');
    }
    final prebuilt = <String, String>{};
    for (final entry in args['prebuilt-artifact'] as List<String>) {
      final separator = entry.indexOf('=');
      if (separator < 1 || separator == entry.length - 1) {
        throw ArgumentError(
            'Expected --prebuilt-artifact <triple>=<dir>: $entry');
      }
      final triple = entry.substring(0, separator);
      final directory = entry.substring(separator + 1);
      if (!targets.any((target) => target.rust == triple) ||
          !Directory(directory).existsSync() ||
          prebuilt.containsKey(triple)) {
        throw ArgumentError('Invalid or duplicate --prebuilt-artifact: $entry');
      }
      prebuilt[triple] = directory;
    }

    final minSdk = args['android-min-sdk-version'] as String?;
    await StageBinaries(
      manifestDir: args['manifest-dir'] as String,
      outputDir: args['output-dir'] as String,
      targets: targets,
      prebuiltArtifacts: prebuilt,
      androidSdkLocation: args['android-sdk-location'] as String?,
      androidNdkVersion: args['android-ndk-version'] as String?,
      androidMinSdkVersion: minSdk == null ? null : int.parse(minSdk),
      tempDir: args['temp-dir'] as String?,
    ).run();
  }
}

class SignManifestCommand extends Command {
  SignManifestCommand() {
    argParser
      ..addOption('manifest-dir', mandatory: true, help: 'Crate directory')
      ..addOption('staged-dir',
          mandatory: true, help: 'Directory with all gzip assets')
      ..addOption('output-dir', help: 'Defaults to --staged-dir')
      ..addOption('commit', mandatory: true)
      ..addOption('native-inputs-digest', mandatory: true);
  }

  @override
  final name = 'sign-manifest';

  @override
  final description = 'Sign the Flutter natives manifest with PRIVATE_KEY';

  @override
  void run() {
    final args = argResults!;
    final privateKey = Platform.environment['PRIVATE_KEY'];
    if (privateKey == null ||
        !RegExp(r'^[0-9A-Fa-f]{128}$').hasMatch(privateKey)) {
      throw ArgumentError(
          'PRIVATE_KEY must be a 64-byte hex Ed25519 private key.');
    }
    final stagedDir = args['staged-dir'] as String;
    signManifest(
      manifestDir: args['manifest-dir'] as String,
      stagedDir: stagedDir,
      outputDir: args['output-dir'] as String? ?? stagedDir,
      commit: args['commit'] as String,
      nativeInputsDigest: args['native-inputs-digest'] as String,
      privateKey: PrivateKey(HEX.decode(privateKey)),
    );
  }
}

class VerifyBinariesCommand extends Command {
  VerifyBinariesCommand() {
    argParser
      ..addOption('manifest-dir', mandatory: true, help: 'Crate directory')
      ..addOption('dir', help: 'Read staged files instead of downloading')
      ..addOption('expect-native-inputs-digest',
          help: 'Expected Git tree digest')
      ..addMultiOption('target',
          help: 'Limit verification to these Rust triples');
  }

  @override
  final name = 'verify-binaries';

  @override
  final description = 'Verify the signed manifest and Flutter native assets';

  @override
  Future<void> run() async {
    final args = argResults!;
    await VerifyBinaries(
      manifestDir: args['manifest-dir'] as String,
      localDir: args['dir'] as String?,
      expectedNativeInputsDigest:
          args['expect-native-inputs-digest'] as String?,
      targets: parseReleaseTargets(args['target'] as List<String>),
    ).run();
  }
}

Future<void> runMain(List<String> args) async {
  try {
    // Init logging before options are loaded
    initLogging();

    if (Platform.environment['_CARGOKIT_NDK_LINK_TARGET'] != null) {
      return AndroidEnvironment.clangLinkerWrapper(args);
    }

    final runner = CommandRunner('build_tool', 'Cargokit built_tool')
      ..addCommand(BuildPodCommand())
      ..addCommand(BuildGradleCommand())
      ..addCommand(BuildCMakeCommand())
      ..addCommand(GenKeyCommand())
      ..addCommand(StageBinariesCommand())
      ..addCommand(SignManifestCommand())
      ..addCommand(VerifyBinariesCommand());

    await runner.run(args);
  } on ArgumentError catch (e) {
    stderr.writeln(e.toString());
    exit(1);
  } catch (e, s) {
    log.severe(kDoubleSeparator);
    log.severe('Cargokit BuildTool failed with error:');
    log.severe(kSeparator);
    log.severe(e);
    // These carry a complete, actionable message; a stack trace would only
    // pollute the log.
    if (e is! RustupNotFoundException &&
        e is! SourceBuildUnavailableException) {
      log.severe(kSeparator);
      log.severe(s);
      log.severe(kSeparator);
      log.severe('BuildTool arguments: $args');
    }
    log.severe(kDoubleSeparator);
    exit(1);
  }
}
