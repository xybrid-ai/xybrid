// Runs ios/XybridCodec.swift against the real bolt records (xybrid_bolt.swift)
// on a Mac host. Nothing here calls into Rust — the codec is pure — so the
// test links with undefined FFI symbols (see scripts/test-ios.sh).

import Foundation

var failures = 0

func check(_ condition: @autoclosure () -> Bool, _ message: String, line: Int = #line) {
  if !condition() {
    failures += 1
    print("FAIL line \(line): \(message)")
  }
}

func expectInvalidArgument(_ message: String, line: Int = #line, _ body: () throws -> Void) {
  do {
    try body()
    failures += 1
    print("FAIL line \(line): \(message) — did not throw")
  } catch BridgeError.invalidArgument {
    // expected
  } catch {
    failures += 1
    print("FAIL line \(line): \(message) — threw \(error)")
  }
}

func expectHandle(_ message: String, line: Int = #line, _ body: () throws -> Void) {
  do {
    try body()
    failures += 1
    print("FAIL line \(line): \(message) — did not throw")
  } catch BridgeError.handle {
    // expected
  } catch {
    failures += 1
    print("FAIL line \(line): \(message) — threw \(error)")
  }
}

/// Round-trip through JSONSerialization, as React Native hands values over.
func js(_ value: Any) -> Any {
  let data = try! JSONSerialization.data(withJSONObject: value)
  return try! JSONSerialization.jsonObject(with: data)
}

/// The C++ byte store's contract in memory: `put` copies, `take` is one-use.
final class FakeTickets: NSObject, XybridByteTickets {
  private(set) var stored: [String: Data] = [:]
  private var next = 0

  func put(_ data: Data) -> String {
    next += 1
    let ticket = "bytes:\(next)"
    stored[ticket] = data
    return ticket
  }

  func take(_ ticket: String) -> Data? {
    stored.removeValue(forKey: ticket)
  }
}

let tickets = FakeTickets()

// MARK: - Envelopes

do {
  let text = try XybridCodec.decodeEnvelope(js([
    "kind": "text", "text": "hi", "metadata": ["voice_id": "af", "speed": "1.5"],
  ]), tickets: tickets)
  check(text.kind == .text(text: "hi"), "text payload")
  check(text.metadata.map(\.key) == ["speed", "voice_id"], "metadata sorted by key")

  let audio = try XybridCodec.decodeEnvelope(
    js(["kind": "audio", "bytesTicket": tickets.put(Data([1, 2, 3])), "metadata": [:]]), tickets: tickets)
  check(audio.kind == .audio(bytes: Data([1, 2, 3])), "audio bytes taken from the store")

  let embedding = try XybridCodec.decodeEnvelope(js(["kind": "embedding", "data": [0.5, 1, -2]]), tickets: tickets)
  check(embedding.kind == .embedding(values: [0.5, 1, -2]), "embedding values")

  let multi = try XybridCodec.decodeEnvelope(js([
    "kind": "multipart",
    "metadata": ["xybrid.role": "user"],
    "parts": [
      ["kind": "text", "text": "what?"],
      ["kind": "image", "bytesTicket": tickets.put(Data([0x89, 0x50, 0x4E])), "format": "png",
       "metadata": NSNull()],
    ],
  ]), tickets: tickets)
  if case .multiPart(let parts) = multi.kind {
    check(parts.count == 2, "two parts")
    check(parts[1].kind == .image(bytes: Data([0x89, 0x50, 0x4E]), format: "png"), "image part")
  } else {
    check(false, "multipart kind")
  }
  check(tickets.stored.isEmpty, "decoding takes every ticket it reads")

  // Encoding is the exact inverse, byte for byte, for empty and large
  // payloads too.
  let empty = XybridEnvelope(kind: .audio(bytes: Data()), metadata: [])
  let large = XybridEnvelope(kind: .audio(bytes: Data((0..<(1 << 20)).map { UInt8($0 % 251) })), metadata: [])
  for envelope in [text, audio, embedding, multi, empty, large] {
    let decoded = try XybridCodec.decodeEnvelope(js(XybridCodec.encodeEnvelope(envelope, tickets: tickets)),
                                                 tickets: tickets)
    check(decoded == envelope, "round trip \(envelope.kind)")
  }
  check(tickets.stored.isEmpty, "every ticket a round trip puts is taken")

  let encodedAudio = XybridCodec.encodeEnvelope(audio, tickets: tickets)
  check(encodedAudio["bytesBase64"] == nil, "no base64 on the wire")
  if let ticket = encodedAudio["bytesTicket"] as? String {
    check(tickets.take(ticket) == Data([1, 2, 3]), "an encoded payload waits in the store")
  } else {
    check(false, "encoded audio carries a ticket")
  }
} catch {
  check(false, "envelope decoding threw \(error)")
}

expectInvalidArgument("unknown kind") { _ = try XybridCodec.decodeEnvelope(js(["kind": "video"]), tickets: tickets) }
expectInvalidArgument("missing text") { _ = try XybridCodec.decodeEnvelope(js(["kind": "text"]), tickets: tickets) }
expectInvalidArgument("missing ticket") {
  _ = try XybridCodec.decodeEnvelope(js(["kind": "audio"]), tickets: tickets)
}
expectInvalidArgument("non-string ticket") {
  _ = try XybridCodec.decodeEnvelope(js(["kind": "audio", "bytesTicket": 7]), tickets: tickets)
}
expectHandle("unknown ticket") {
  _ = try XybridCodec.decodeEnvelope(js(["kind": "audio", "bytesTicket": "bytes:999"]), tickets: tickets)
}
do {
  let ticket = tickets.put(Data([1]))
  _ = try? XybridCodec.decodeEnvelope(js(["kind": "audio", "bytesTicket": ticket]), tickets: tickets)
  expectHandle("a ticket is one-use") {
    _ = try XybridCodec.decodeEnvelope(js(["kind": "audio", "bytesTicket": ticket]), tickets: tickets)
  }
}
expectInvalidArgument("non-string metadata") {
  _ = try XybridCodec.decodeEnvelope(js(["kind": "text", "text": "x", "metadata": ["n": 1]]), tickets: tickets)
}
expectInvalidArgument("not an object") { _ = try XybridCodec.decodeEnvelope("text", tickets: tickets) }

// MARK: - Run options

do {
  let request = try XybridCodec.decodeRunRequest(js([
    "generationConfig": [
      "maxTokens": 64, "temperature": 0.2, "topK": 40, "stopSequences": ["\n"], "grammar": "root ::= x",
      "tools": [["name": "f", "description": "d", "parametersJson": "{}"]],
    ],
    "abortOn": ["thermalHot", "memoryPressureCritical"],
    "fallbackToCloud": true,
    "maxGraceTokens": 8,
    "correlationId": "req",
    "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
    "tracestate": "vendor=1",
    "conversationId": "conv-1",
    "suppressTrace": true,
    "frameSessionId": "camera-7",
    "context": "context:1",
    "cancel": "cancel:1",
  ]))
  let options = request.options!
  check(options.generationConfig?.maxTokens == 64, "maxTokens")
  check(options.generationConfig?.temperature == Float(0.2), "temperature")
  check(options.generationConfig?.topK == 40, "topK")
  check(options.generationConfig?.stopSequences == ["\n"], "stop sequences")
  check(options.generationConfig?.grammar == "root ::= x", "grammar")
  check(options.generationConfig?.tools == [XybridToolDefinition(name: "f", description: "d", parametersJson: "{}")], "tools")
  check(options.abortOn == [.thermalHot, .memoryPressureCritical], "abort signals")
  check(options.fallbackToCloud && options.maxGraceTokens == 8, "platform knobs")
  check(options.correlationId == "req", "correlation id")
  check(options.traceparent == "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01", "traceparent")
  check(options.tracestate == "vendor=1" && options.conversationId == "conv-1", "trace context")
  check(options.suppressTrace, "suppress trace")
  check(request.context == "context:1" && request.cancel == "cancel:1", "handles")
  let untraced = try XybridCodec.decodeRunRequest(js([:]))
  check(options.frameSessionId == "camera-7", "frame session")
  check(untraced.options?.suppressTrace == false, "suppressTrace defaults off")
  check(untraced.options?.frameSessionId == nil, "no frame session by default")

  let empty = try XybridCodec.decodeRunRequest(nil)
  check(empty.options == nil && empty.context == nil, "null options")
} catch {
  check(false, "run options threw \(error)")
}

expectInvalidArgument("negative maxTokens") {
  _ = try XybridCodec.decodeRunRequest(js(["generationConfig": ["maxTokens": -1]]))
}
expectInvalidArgument("unknown abort signal") { _ = try XybridCodec.decodeRunRequest(js(["abortOn": ["hot"]])) }
expectInvalidArgument("string where a boolean belongs") {
  _ = try XybridCodec.decodeRunRequest(js(["fallbackToCloud": "yes"]))
}
expectInvalidArgument("number where a boolean belongs") {
  _ = try XybridCodec.decodeRunRequest(js(["fallbackToCloud": 1]))
}

// MARK: - Results

let outputTypes: [XybridOutputType: String] = [
  .text: "text", .audio: "audio", .embedding: "embedding",
  .unknown: "unknown", .decisions: "decisions",
]
check(Set(outputTypes.keys) == Set(XybridOutputType.allCases), "every output type has a wire test")
for (type, wire) in outputTypes {
  check(XybridCodec.encodeOutputType(type) == wire, "output type \(type) encodes as \(wire)")
}

let metrics = XybridInferenceMetrics(
  totalMs: 120, ttftMs: 18, tokensPerSecond: 42.5, prefillTps: nil, decodeTps: 39.75, tokensOut: 24,
  stageLatenciesMs: [XybridStageLatency(stageId: "a", latencyMs: 7), XybridStageLatency(stageId: "b", latencyMs: 108)]
)
let encodedMetrics = XybridCodec.encodeMetrics(metrics)
check(encodedMetrics["totalMs"] as? UInt32 == 120, "totalMs")
check(encodedMetrics["tokensPerSecond"] as? Double == 42.5, "tokens per second")
check(encodedMetrics["prefillTps"] == nil, "absent optional metric stays absent")
check((encodedMetrics["stageLatenciesMs"] as? [[String: Any]])?.map { $0["stageId"] as? String } == ["a", "b"],
      "stage order preserved")

let result = XybridResult(
  envelope: XybridEnvelope(kind: .text(text: "hello"), metadata: [XybridMetadataEntry(key: "xybrid.role", value: "assistant")]),
  outputType: .text, modelId: "qwen", latencyMs: 120, executionTarget: .cloud, metrics: metrics,
  toolCalls: [XybridToolCall(id: "1", name: "f", argumentsJson: "{\"a\":1}")],
  reasoningContent: "because",
  observation: XybridObservationRef(traceId: String(repeating: "a", count: 32), spanId: String(repeating: "b", count: 16))
)
let encodedResult = XybridCodec.encodeResult(result, tickets: tickets)
check((encodedResult["observation"] as? [String: Any])?["span_id"] as? String == String(repeating: "b", count: 16),
      "observation")
check(XybridCodec.encodeResult(XybridResult(envelope: result.envelope, outputType: .text, modelId: "qwen", latencyMs: 1,
                                            executionTarget: .local, metrics: metrics, toolCalls: []),
                               tickets: tickets)["observation"] == nil,
      "untraced run has no observation")
check(encodedResult["outputType"] as? String == "text", "output type")
check(encodedResult["executionTarget"] as? String == "cloud", "execution target")
check(encodedResult["reasoningContent"] as? String == "because", "reasoning")
check((encodedResult["toolCalls"] as? [[String: Any]])?.first?["argumentsJson"] as? String == "{\"a\":1}", "tool calls")
check(JSONSerialization.isValidJSONObject(encodedResult), "result is JSON-safe")

// Audio results and every pipeline stage ride as tickets too.
let speech = XybridEnvelope(kind: .audio(bytes: Data([9, 8, 7])), metadata: [])
let pipelineResult = XybridPipelineResult(
  envelope: speech, outputType: .audio, latencyMs: 3,
  stages: [XybridStageResult(stageId: "tts", envelope: speech, outputType: .audio, latencyMs: 3,
                             executionTarget: .local, metrics: metrics)]
)
let encodedPipeline = XybridCodec.encodePipelineResult(pipelineResult, tickets: tickets)
let stageEnvelope = ((encodedPipeline["stages"] as? [JSObject])?.first?["envelope"]) as? JSObject
for (label, envelope) in [("pipeline", encodedPipeline["envelope"] as? JSObject), ("stage", stageEnvelope)] {
  if let ticket = envelope?["bytesTicket"] as? String {
    check(tickets.take(ticket) == Data([9, 8, 7]), "\(label) audio waits in the store")
  } else {
    check(false, "\(label) audio carries a ticket")
  }
}
check(tickets.stored.isEmpty, "nothing left behind")

let token = XybridStreamToken(token: "lo", tokenId: 7, index: 1, cumulativeText: "Hello", finishReason: "tool_calls",
                              toolCalls: [], rawText: "<tool_call>")
let encodedToken = XybridCodec.encodeStreamToken(token)
check(encodedToken["index"] as? Double == 1 && encodedToken["tokenId"] as? Double == 7, "token numbers")
check(encodedToken["rawText"] as? String == "<tool_call>", "raw text")

let unknownSize = XybridCodec.encodeDownloadStatus(
  XybridDownloadStatus(state: .downloading, progress: 0.25, downloadedBytes: 5_000_000_000, totalBytes: nil))
check(unknownSize["totalBytes"] == nil, "unknown total is absent")
check(unknownSize["downloadedBytes"] as? Double == 5_000_000_000, "u64 bytes as Double")
check(unknownSize["state"] as? String == "downloading", "state tag")

// MARK: - Observability

do {
  let ref = try XybridCodec.decodeObservationRef(js(["trace_id": "t", "span_id": "s"]))
  check(ref == XybridObservationRef(traceId: "t", spanId: "s"), "observation ref")
  let idle = XybridSignalStats(accepted: 0, exported: 0, dropped: 0, failed: 0, pending: 0)
  let stats = XybridCodec.encodeObservabilityStats(XybridObservabilityStats(
    enabled: true,
    traces: XybridSignalStats(accepted: 5_000_000_001, exported: 5_000_000_000, dropped: 1, failed: 0, pending: 0),
    logs: idle,
    metrics: XybridSignalStats(accepted: 2, exported: 1, dropped: 0, failed: 1, pending: 0)))
  let traces = stats["traces"] as? JSObject
  check(stats["enabled"] as? Bool == true && traces?["exported"] as? Double == 5_000_000_000, "per-signal stats")
  check(traces?["accepted"] as? Double == 5_000_000_001 && traces?["dropped"] as? Double == 1, "trace counters")
  check((stats["metrics"] as? JSObject)?["failed"] as? Double == 1, "metric counters")
  check((stats["logs"] as? JSObject)?["pending"] as? Double == 0, "log counters")
  check(stats["spansExported"] == nil, "no legacy span counters")

  let options = try XybridCodec.decodeObservation(js([
    "traceparent": "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
    "conversationId": "chat-42",
  ]))
  check(options?.traceparent == "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01", "observation parent")
  check(options?.conversationId == "chat-42" && options?.suppressTrace == false, "observation defaults")
  let absent = try XybridCodec.decodeObservation(NSNull())
  check(absent == nil, "absent observation")
  let observedConfig = try XybridCodec.decodeStreamingConfig(js(["observation": ["suppressTrace": true]]))
  check(observedConfig.observation?.suppressTrace == true, "ASR config observation")

  let transcript = XybridCodec.encodeTranscription(XybridTranscriptionResult(
    text: "hello", durationMs: 200, chunksProcessed: 2, observation: ref))
  check(transcript["text"] as? String == "hello" && transcript["chunksProcessed"] as? Double == 2, "transcript")
  check((transcript["observation"] as? JSObject)?["span_id"] as? String == "s", "transcript reference")
  let partial = XybridCodec.encodePartial(XybridPartialResult(
    text: "he", isStable: false, chunkSequence: 0, audioDurationMs: 100, decoderObservation: nil))
  check(partial["decoderObservation"] is NSNull, "partial without a decoder run")
  let headers = try XybridCodec.stringMap(js(["headers": ["b": "2", "a": "1"]]) as! JSObject, "headers", "config")
  check(headers.map { $0.0 } == ["a", "b"] && headers.map { $0.1 } == ["1", "2"], "string map in key order")
} catch {
  check(false, "observability codec threw \(error)")
}
expectInvalidArgument("observation without a span id") {
  _ = try XybridCodec.decodeObservationRef(js(["trace_id": "t"]))
}
expectInvalidArgument("non-string header") {
  _ = try XybridCodec.stringMap(js(["headers": ["a": 1]]) as! JSObject, "headers", "config")
}

// MARK: - Live ASR

do {
  let defaults = try XybridCodec.decodeStreamingConfig(nil)
  check(defaults.sampleRate == 16_000 && defaults.vad == .off && defaults.vadThreshold == 0.5, "streaming defaults")
  let vad = try XybridCodec.decodeStreamingConfig(js(["vad": ["modelDir": "file:///tmp/silero"], "language": "en"]))
  check(vad.vad == .enabled(modelDir: "/tmp/silero"), "vad dir from a file URL")
  check(vad.language == "en", "language")

  var bytes = Data()
  for sample: Float in [0, 1, -0.5] {
    withUnsafeBytes(of: sample.bitPattern.littleEndian) { bytes.append(contentsOf: $0) }
  }
  let samples = try XybridCodec.float32Samples(bytes)
  check(samples == [0, 1, -0.5], "little-endian PCM")
} catch {
  check(false, "streaming config threw \(error)")
}
expectInvalidArgument("partial float") { _ = try XybridCodec.float32Samples(Data([1, 2, 3])) }

// MARK: - Decisions (no native model required)

do {
  let raw = #"{"z":18446744073709551615,"a":9007199254740993,"zero":-0.0}"#
  let request = try XybridCodec.decodeDecisionRequest(js([
    "state": ["kind": "json", "jsonText": raw],
    "questions": [["id": "q", "instructions": ["kind": "text", "text": "choose"],
      "kind": ["kind": "choice", "options": [["key": "a"]]]]],
  ]))
  if case .json(let text)? = request.state { check(text == raw, "decision JSON is verbatim") }
  else { check(false, "decision JSON content") }
  let requestAgain = try XybridCodec.decodeDecisionRequest(js(XybridCodec.encodeDecisionRequest(request)))
  check(requestAgain == request, "ordered decision request round trip")
  let probability = 0.5000000018693014
  let decisions = XybridDecisions(answers: [XybridDecisionAnswer(questionId: "q", distribution: [
    XybridDecisionScore(key: "0", rawScore: 0, probability: 1 - probability, origin: .caller),
    XybridDecisionScore(key: "1", rawScore: 0, probability: probability, origin: .caller),
    XybridDecisionScore(key: "2", rawScore: -.infinity, probability: 0, origin: .caller),
  ], value: .score(value: 1, statistic: .median), confidence: probability)], passes: 1, inputTokens: 512)
  let encoded = js(XybridCodec.encodeDecisions(decisions)) as! [String: Any]
  let answers = encoded["answers"] as! [[String: Any]]
  let distribution = answers[0]["distribution"] as! [[String: Any]]
  check((distribution[1]["probability"] as! NSNumber).doubleValue == probability, "decision f64 preserved")
  check(distribution[2]["rawScore"] as? String == "-Infinity", "decision infinity is a string")
} catch { check(false, "decision codec threw an error") }

// MARK: - Errors

check(XybridCodec.rejection(for: XybridError.rateLimited(retryAfterSecs: 3)).code == "xybrid_rate_limited", "sdk code")
check(XybridCodec.rejection(for: BridgeError.handle("x")).code == "xybrid_handle", "handle code")
check(XybridCodec.rejection(for: BridgeError.invalidArgument("x")).code == "xybrid_invalid_argument", "argument code")
check(XybridCodec.rejection(for: CocoaError(.fileNoSuchFile)).code == "xybrid_unknown", "foreign error code")

if failures > 0 {
  print("\(failures) codec check(s) failed")
  exit(1)
}
print("iOS codec: all checks passed")
