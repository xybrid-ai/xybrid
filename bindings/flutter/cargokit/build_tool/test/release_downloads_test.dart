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
      connectTimeout: const Duration(milliseconds: 300),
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

  test('fails at once when the host never accepts the connection', () async {
    final stopwatch = Stopwatch()..start();
    await HttpOverrides.runWithHttpOverrides(
        () => expectLater(
            downloads().read('lib.so.gz'), throwsA(isA<SocketException>())),
        _NeverConnects());
    // Ten retries of a stalled request would take over 13 s.
    expect(stopwatch.elapsed, lessThan(const Duration(seconds: 5)));
  });
}

/// Makes every connection hang like one to a host behind a firewall that
/// drops packets: it neither connects nor fails.
class _NeverConnects extends HttpOverrides {
  @override
  HttpClient createHttpClient(SecurityContext? context) =>
      super.createHttpClient(context)
        ..connectionFactory = (uri, proxyHost, proxyPort) async =>
            ConnectionTask.fromSocket(Completer<Socket>().future, () {});
}
