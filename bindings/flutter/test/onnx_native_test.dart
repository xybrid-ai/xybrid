import 'dart:io';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart'
    show ExternalLibrary;
import 'package:flutter_test/flutter_test.dart';
import 'package:xybrid_flutter/src/rust/frb_generated.dart';
import 'package:xybrid_flutter/xybrid_flutter.dart';

// tools/scripts/flutter-consumer-check.sh runs this from a separate app, with
// the two libraries that app installed.
void main() {
  final model = Platform.environment['XYBRID_ONNX_MODEL'];
  test('the installed Flutter library runs an ONNX model', () async {
    final library = Platform.environment['XYBRID_FLUTTER_NATIVE_LIBRARY']!;
    await XybridRustLib.init(externalLibrary: ExternalLibrary.open(library));
    await Xybrid.init();
    final tts = await XybridModelLoader.fromDirectory(model!).load();
    final result = await tts.run(XybridEnvelope.text('hello world'));
    expect(result.success, isTrue);
    expect(result.audioBytes, isNotEmpty);
    await tts.unload();
  }, skip: model == null);
}
