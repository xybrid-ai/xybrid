import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart'
    show ExternalLibrary;
import 'package:flutter_test/flutter_test.dart';
import 'package:xybrid_flutter/src/rust/frb_generated.dart';
import 'package:xybrid_flutter/xybrid_flutter.dart';

// Release preparation runs this from a separate app using its installed .so.
void main() {
  test('the installed Flutter library synthesizes speech', () async {
    final library = Platform.environment['XYBRID_FLUTTER_NATIVE_LIBRARY']!;
    await XybridRustLib.init(externalLibrary: ExternalLibrary.open(library));
    await Xybrid.init();
    await synthesize(Xybrid.model('phonon-31m-en'));
    final kitten = Platform.environment['XYBRID_KITTEN_DIR'];
    if (kitten != null && kitten.isNotEmpty) {
      final metadata = jsonDecode(
        await File('$kitten/model_metadata.json').readAsString(),
      );
      expect(metadata['execution_template']['type'], 'ZzzEmbed');
      await synthesize(XybridModelLoader.fromDirectory(kitten));
    }
  }, skip: Platform.environment['XYBRID_SPEECH'] != '1');
}

Future<void> synthesize(XybridModelLoader loader) async {
  final model = await loader.load();
  try {
    const text = 'Hello from the installed Xybrid package.';
    final packets = BytesBuilder();
    FfiTtsStreamResult? summary;
    await for (final chunk in model.runTtsStreaming(
      XybridEnvelope.text(text),
      onComplete: (result) => summary = result,
    )) {
      expect(chunk.sampleRate, 24000);
      expect(chunk.pcm, isNotEmpty);
      expect(chunk.pcm.length.isEven, isTrue);
      packets.add(chunk.pcm);
    }
    expect(summary?.status, FfiTtsStatus.completed);
    expect(summary?.channels, 1);
    expect(summary?.samples, BigInt.from(packets.length ~/ 2));
    checkAudio(packets.takeBytes());

    final result = await model.run(XybridEnvelope.text(text));
    expect(result.success, isTrue);
    checkAudio(result.audioBytes!);
  } finally {
    await model.unload();
  }
}

void checkAudio(Uint8List bytes) {
  final pcm = ByteData.sublistView(bytes);
  expect(pcm.lengthInBytes, greaterThanOrEqualTo(4800));
  expect(pcm.lengthInBytes.isEven, isTrue);
  var peak = 0;
  for (var i = 0; i < pcm.lengthInBytes; i += 2) {
    final amplitude = pcm.getInt16(i, Endian.little).abs();
    if (amplitude > peak) peak = amplitude;
  }
  expect(peak, greaterThan(327));
}
