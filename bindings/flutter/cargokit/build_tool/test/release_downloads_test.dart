import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:build_tool/src/release_downloads.dart';
import 'package:test/test.dart';

void main() {
  late HttpServer server;
  late List<Completer<void>> held;
  final body = utf8.encode('libxybrid_flutter_ffi.so');

  setUp(() async {
    server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    held = [];
  });

  tearDown(() async {
    for (final hold in held) {
      hold.complete();
    }
    await server.close(force: true);
  });

  NativeReleaseDownloads downloads() => NativeReleaseDownloads(
      'http://127.0.0.1:${server.port}/download/', '1.2.3',
      stallTimeout: const Duration(milliseconds: 300));

  /// Serves the first request with [stall], every later one in full.
  List<String> serve(Future<void> Function(HttpResponse response) stall) {
    final requests = <String>[];
    server.listen((request) async {
      requests.add(request.uri.path);
      if (requests.length == 1) {
        await stall(request.response);
        return;
      }
      request.response.add(body);
      await request.response.close();
    });
    return requests;
  }

  Future<void> holdOpen() {
    final hold = Completer<void>();
    held.add(hold);
    return hold.future;
  }

  test('retries a response whose body stops arriving', () async {
    final requests = serve((response) async {
      response.contentLength = body.length;
      response.add(body.sublist(0, 4));
      await response.flush();
      await holdOpen();
    });
    expect(await downloads().read('lib.so.gz'), body);
    expect(
        requests, ['/download/v1.2.3/lib.so.gz', '/download/v1.2.3/lib.so.gz']);
  });

  test('retries a request that never gets response headers', () async {
    final requests = serve((response) => holdOpen());
    expect(await downloads().read('lib.so.gz'), body);
    expect(requests, hasLength(2));
  });
}
