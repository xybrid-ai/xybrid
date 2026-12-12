import 'package:flutter_test/flutter_test.dart';
import 'package:xybrid_flutter/src/rust/frb_generated.dart';
import 'package:xybrid_flutter/xybrid_flutter.dart';

class _LabelApi implements XybridRustLibApi {
  final List<String> labels = [];

  @override
  void crateApiSdkClientXybridSdkClientSetAppLabel({required String label}) =>
      labels.add(label);

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

void main() {
  final api = _LabelApi();
  setUpAll(() => XybridRustLib.initMock(api: api));
  tearDownAll(XybridRustLib.dispose);
  setUp(api.labels.clear);

  test('init passes the app label to the native SDK unchanged', () async {
    await Xybrid.init(appLabel: 'offlinegpt');
    expect(api.labels, ['offlinegpt']);
  });

  test('init without an app label sets none', () async {
    await Xybrid.init();
    await Xybrid.init(appLabel: '');
    expect(api.labels, isEmpty);
  });

  test('the native SDK validates labels, so Dart does not rewrite them',
      () async {
    await Xybrid.init(appLabel: ' OfflineGPT ');
    expect(api.labels, [' OfflineGPT ']);
  });
}
