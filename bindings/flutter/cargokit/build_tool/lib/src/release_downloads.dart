import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:http/http.dart';
import 'package:http/io_client.dart';
import 'package:logging/logging.dart';

import 'download_progress.dart';
import 'natives_manifest.dart';

final _log = Logger('release_downloads');

class NativeReleaseDownloads {
  NativeReleaseDownloads(this.prefix, this.version,
      {this.connectTimeout = const Duration(seconds: 30),
      this.stallTimeout = const Duration(seconds: 60)});

  final String prefix;
  final String version;

  /// How long a download may take to connect to the release host (xybrid
  /// addition).
  ///
  /// A host that never accepts the connection fails the download with a
  /// [SocketException], which [_withRetry] does not retry, as before
  /// [stallTimeout] existed. Without this limit the operating system's
  /// connect timeout applies, about two minutes on Linux, and [stallTimeout]
  /// would fire first and retry the dead host ten times.
  final Duration connectTimeout;

  /// How long a download may receive nothing before it counts as stalled
  /// (xybrid addition): at most [stallTimeout] between pieces of the body,
  /// and at most [connectTimeout] + [stallTimeout] from the request to the
  /// response headers, because one bound covers the connect and that wait.
  ///
  /// package:http sets no timeout. A host that sent headers and then went
  /// quiet without closing the connection hung the build: nothing threw, so
  /// nothing retried. A stall now fails the attempt as a [ClientException],
  /// which [_withRetry] retries and callers report like any failed download.
  final Duration stallTimeout;

  Future<Uint8List> read(String name) async {
    final url = releaseAssetUri(prefix, version, name);
    final response = await _download(url, label: name);
    if (response.statusCode == 200) {
      return response.bodyBytes;
    }
    if (response.statusCode == 404 && name == manifestName(version)) {
      throw FormatException(
          'No precompiled Flutter natives published for v$version.');
    }
    throw FormatException(
        'Failed to download $name (HTTP ${response.statusCode}).');
  }

  /// Streams [url] so its size can be announced before the body arrives and
  /// progress reported while it does (xybrid addition).
  ///
  /// A precompiled static library can exceed 100 MB. Upstream fetched it with
  /// a buffered `get` and logged at FINE, so the build step sat silent for
  /// minutes and read as "the Rust engine is compiling". A non-200 response
  /// comes back with an empty body and is logged by the caller.
  Future<({int statusCode, Uint8List bodyBytes})> _download(
    Uri url, {
    required String label,
  }) {
    return _withRetry(url, () async {
      final client = IOClient(HttpClient()..connectionTimeout = connectTimeout);
      try {
        // send() connects too. The connect timeout fails that part first, so
        // this bound only ends a wait for headers on a live connection.
        final response = await client
            .send(Request('GET', url))
            .timeout(connectTimeout + stallTimeout);
        final stream = response.stream.timeout(stallTimeout);
        if (response.statusCode != 200) {
          await stream.drain<void>();
          return (statusCode: response.statusCode, bodyBytes: Uint8List(0));
        }

        final total = response.contentLength;
        final size = total == null ? 'size unknown' : formatByteSize(total);
        _log.info('Downloading precompiled $label ($size) from $url');

        final progress = DownloadProgress(label: label, totalBytes: total);
        final stopwatch = Stopwatch()..start();
        final body = BytesBuilder(copy: false);
        await for (final chunk in stream) {
          body.add(chunk);
          final line = progress.add(chunk.length, stopwatch.elapsed);
          if (line != null) {
            _log.info(line);
          }
        }
        _log.info(progress.summary(stopwatch.elapsed));
        return (statusCode: response.statusCode, bodyBytes: body.takeBytes());
      } on TimeoutException catch (e) {
        // e.duration is the bound that fired: headers or the next body piece.
        final waited = e.duration ?? stallTimeout;
        throw ClientException(
            'The release host sent nothing for ${waited.inSeconds} s', url);
      } finally {
        // Also drops a stalled connection, so the retry starts a fresh one.
        client.close();
      }
    });
  }

  /// Runs [attempt], retrying the transport failures the release host is
  /// known to produce. A retried download starts over from the first byte.
  static Future<T> _withRetry<T>(
    Uri url,
    Future<T> Function() attempt,
  ) async {
    int attempts = 0;
    const maxAttempts = 10;
    while (true) {
      try {
        return await attempt();
      } on SocketException catch (e) {
        // Try to detect reset by peer error and retry.
        if (attempts++ < maxAttempts &&
            (e.osError?.errorCode == 54 || e.osError?.errorCode == 10054)) {
          _log.severe(
              'Failed to download $url: $e, attempt $attempts of $maxAttempts, will retry...');
          await Future.delayed(Duration(seconds: 1));
          continue;
        } else {
          rethrow;
        }
      } on ClientException catch (e) {
        // The release host sometimes drops the connection mid-response
        // ("Connection closed before full header was received"). That is a
        // transport hiccup, not a verdict on whether the artifact exists,
        // so retry instead of failing the build on it.
        if (attempts++ < maxAttempts) {
          _log.severe(
              'Failed to download $url: $e, attempt $attempts of $maxAttempts, will retry...');
          await Future.delayed(Duration(seconds: 1));
          continue;
        } else {
          rethrow;
        }
      }
    }
  }
}
