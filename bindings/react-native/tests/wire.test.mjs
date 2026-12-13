// The TS half of the wire contract (src/wire.ts). The native halves are
// covered by tests/swift and tests/kotlin against the same shapes. Binary
// payloads ride as tickets into the fake byte store (tests/support).

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { byteStore, loadBytes, loadLibrary, loadWire } from './support/fake-native.mjs';

const wire = loadWire();
const { bytesToBase64, float32ToBase64 } = loadLibrary();
const { Tickets, withTickets } = loadBytes();

/** Encode, then free the tickets: for tests about everything but the bytes. */
function encode(envelope) {
  const tickets = new Tickets();
  try {
    return wire.toWireEnvelope(envelope, tickets);
  } finally {
    tickets.discard();
  }
}

test('text sugar folds into metadata and lifts back out', () => {
  const envelope = {
    kind: 'text',
    text: 'hi',
    voiceId: 'af_bella',
    speed: 1.25,
    role: 'assistant',
    metadata: { custom: 'x', voice_id: 'overridden' },
  };
  const encoded = encode(envelope);
  assert.deepEqual(encoded, {
    kind: 'text',
    text: 'hi',
    metadata: { custom: 'x', voice_id: 'af_bella', speed: '1.25', 'xybrid.role': 'assistant' },
  });
  const decoded = wire.fromWireEnvelope(encoded);
  assert.equal(decoded.voiceId, 'af_bella');
  assert.equal(decoded.speed, 1.25);
  assert.equal(decoded.role, 'assistant');
  assert.equal(decoded.metadata.custom, 'x');
  // Round trip is stable.
  assert.deepEqual(encode(decoded), encoded);
});

test('audio input defaults to 16 kHz mono unless told otherwise', () => {
  const bytesArray = new Uint8Array(4);

  assert.deepEqual(encode({ kind: 'audio', bytes: bytesArray }).metadata, {
    sample_rate: '16000',
    channels: '1',
  });
  assert.deepEqual(
    encode({ kind: 'audio', bytes: bytesArray, sampleRate: 24000, channels: 2 }).metadata,
    { sample_rate: '24000', channels: '2' },
  );
  assert.deepEqual(
    encode({ kind: 'audio', bytes: bytesArray, metadata: { sample_rate: '8000' } }).metadata,
    { sample_rate: '8000', channels: '1' },
  );
});

test('images normalize their format and multipart recurses', () => {
  const png = new Uint8Array([137, 80, 78, 71]);

  const tickets = new Tickets();
  const encoded = wire.toWireEnvelope({
    kind: 'multipart',
    role: 'user',
    parts: [
      { kind: 'text', text: 'what is this?' },
      { kind: 'image', bytes: png, format: 'JPG' },
    ],
  }, tickets);
  const { bytesTicket } = encoded.parts[1];
  assert.match(bytesTicket, /^bytes:\d+$/);
  assert.deepEqual(encoded, {
    kind: 'multipart',
    metadata: { 'xybrid.role': 'user' },
    parts: [
      { kind: 'text', text: 'what is this?', metadata: {} },
      { kind: 'image', bytesTicket, format: 'jpeg', metadata: {} },
    ],
  });
  assert.deepEqual(byteStore.take(bytesTicket), png);
  tickets.discard();
  assert.throws(() => wire.normalizeImageFormat('gif'), /Unsupported image format/);
  assert.throws(() => encode({ kind: 'image', bytes: png, format: 'gif' }), /Unsupported image format/);
  assert.equal(byteStore.size, 0, 'a rejected format never reaches the store');
});

test('malformed envelopes fail in JS, before the bridge', () => {
  assert.throws(() => encode({ kind: 'video' }), /Unknown envelope kind/);
  assert.throws(() => encode({ kind: 'text' }), /text envelope/);
  assert.throws(() => encode({ kind: 'embedding', data: 'nope' }), /number array/);
  assert.throws(() => encode(null), /must be an object/);
  assert.throws(() => encode({ kind: 'audio', bytes: 'AAAA' }), /must be a Uint8Array/);
  assert.throws(() => encode({ kind: 'audio', bytes: [1, 2] }), /must be a Uint8Array/);
});

test('a call frees its tickets when it fails, even half-way through encoding', async () => {
  const bad = {
    kind: 'multipart',
    parts: [{ kind: 'audio', bytes: new Uint8Array([1, 2]) }, { kind: 'video' }],
  };
  // A synchronous throw stays synchronous, with the first part already freed.
  assert.throws(
    () => withTickets((tickets) => Promise.resolve(wire.toWireEnvelope(bad, tickets))),
    /Unknown envelope kind/,
  );
  assert.equal(byteStore.size, 0);

  // A native call that rejects before taking its tickets frees them too.
  await assert.rejects(
    withTickets(async (tickets) => {
      wire.toWireEnvelope({ kind: 'audio', bytes: new Uint8Array(8) }, tickets);
      assert.equal(byteStore.size, 1);
      throw new Error('xybrid_handle: stale model');
    }),
    /stale model/,
  );
  assert.equal(byteStore.size, 0);
});

test('run options carry sampling, platform knobs and handles', () => {
  assert.equal(wire.toWireRunOptions(undefined), null);
  assert.equal(wire.toWireRunOptions({}), null);
  assert.deepEqual(
    wire.toWireRunOptions(
      {
        generationConfig: {
          maxTokens: 64,
          tools: [{ name: 'f', description: 'd', parameters: { type: 'object' } }],
        },
        abortOn: ['thermalHot'],
        fallbackToCloud: true,
        maxGraceTokens: 8,
        correlationId: 'req-1',
      },
      { context: 'context:1', cancel: 'cancel:1' },
    ),
    {
      generationConfig: {
        maxTokens: 64,
        tools: [{ name: 'f', description: 'd', parametersJson: '{"type":"object"}' }],
      },
      abortOn: ['thermalHot'],
      fallbackToCloud: true,
      maxGraceTokens: 8,
      correlationId: 'req-1',
      context: 'context:1',
      cancel: 'cancel:1',
    },
  );
});

test('run options carry the trace fields, false suppressTrace included', () => {
  const trace = {
    traceparent: '00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01',
    tracestate: 'vendor=1',
    conversationId: 'conv-1',
    suppressTrace: false,
  };
  assert.deepEqual(wire.toWireRunOptions(trace), trace);
  assert.deepEqual(wire.toWireTraceOptions({ correlationId: 'c', suppressTrace: true }), {
    correlationId: 'c',
    suppressTrace: true,
  });
});

test('a frame session rides model run options, not the trace fields pipelines share', () => {
  const live = { frameSessionId: 'camera-7', conversationId: 'conv-1' };
  assert.deepEqual(wire.toWireRunOptions(live), live);
  assert.deepEqual(wire.toWireTraceOptions(live), { conversationId: 'conv-1' });
  assert.equal(wire.toWireRunOptions({}), null);
});

test('top-level sampling parameters are rejected instead of ignored', () => {
  assert.throws(
    () => wire.toWireRunOptions({ maxTokens: 64, temperature: 0 }),
    /belong under `generationConfig` \(got maxTokens, temperature/,
  );
});

test('tool results stringify content unless it is already JSON', () => {
  assert.deepEqual(wire.toWireToolResult({ callId: 'c', name: 'n', content: { ok: true } }), {
    callId: 'c',
    name: 'n',
    contentJson: '{"ok":true}',
  });
  assert.equal(wire.toWireToolResult({ callId: 'c', name: 'n', content: '[1]' }).contentJson, '[1]');
  assert.equal(wire.toWireToolResult({ callId: 'c', name: 'n', content: undefined }).contentJson, 'null');
});

test('results expose the lossless envelope plus payload shortcuts', () => {
  const metrics = { totalMs: 5, stageLatenciesMs: [] };
  const text = wire.fromWireResult({
    envelope: { kind: 'text', text: 'hello', metadata: { 'xybrid.role': 'assistant' } },
    outputType: 'text',
    modelId: 'm',
    latencyMs: 5,
    executionTarget: 'cloud',
    metrics,
    toolCalls: [{ id: '1', name: 'f', argumentsJson: '{}' }],
    reasoningContent: 'thinking',
    observation: { trace_id: 'a'.repeat(32), span_id: 'b'.repeat(16) },
  });
  assert.deepEqual(text.observation, { trace_id: 'a'.repeat(32), span_id: 'b'.repeat(16) });
  assert.equal(text.text, 'hello');
  assert.equal(text.envelope.role, 'assistant');
  assert.equal(text.reasoningContent, 'thinking');
  assert.equal(text.executionTarget, 'cloud');
  assert.equal(text.toolCalls.length, 1);
  assert.equal('audioBytes' in text, false);

  const payloadBytes = new Uint8Array([82, 73, 70]);

  const audio = wire.fromWireResult({
    envelope: { kind: 'audio', bytesTicket: byteStore.put(payloadBytes), metadata: { sample_rate: '24000' } },
    outputType: 'audio',
    modelId: 'tts',
    latencyMs: 1,
    executionTarget: 'local',
    metrics,
    toolCalls: [],
  });
  assert.deepEqual(audio.audioBytes, payloadBytes);
  assert.equal(audio.audioBytes, audio.envelope.bytes);
  assert.equal(audio.envelope.sampleRate, 24000);
  assert.equal('reasoningContent' in audio, false);
  assert.equal('observation' in audio, false, 'an untraced run has no observation');
  assert.equal(byteStore.size, 0, 'the result took its bytes');
});

test('an unknown download size reads as undefined on every platform', () => {
  const base = { state: 'downloading', progress: 0.5, downloadedBytes: 10 };
  assert.equal('totalBytes' in wire.fromWireDownloadStatus({ ...base, totalBytes: null }), false);
  assert.equal(wire.fromWireDownloadStatus({ ...base, totalBytes: 20 }).totalBytes, 20);
});

test('pipeline results carry each stage with payload shortcuts', () => {
  const metrics = { totalMs: 1, stageLatenciesMs: [] };
  const payloadBytes = new Uint8Array([0]);
  const result = wire.fromWirePipelineResult({
    envelope: { kind: 'audio', bytesTicket: byteStore.put(payloadBytes), metadata: {} },
    outputType: 'audio',
    latencyMs: 30,
    stages: [
      { stageId: 'asr', envelope: { kind: 'text', text: 'hi', metadata: {} }, outputType: 'text', latencyMs: 10, executionTarget: 'local', metrics },
      { stageId: 'tts', envelope: { kind: 'audio', bytesTicket: byteStore.put(payloadBytes), metadata: {} }, outputType: 'audio', latencyMs: 20, executionTarget: 'local', metrics },
    ],
  });
  assert.equal(result.stages[0].text, 'hi');
  assert.deepEqual(result.audioBytes, payloadBytes);
  assert.deepEqual(result.stages[1].audioBytes, result.audioBytes);
  assert.equal(byteStore.size, 0, 'every stage took its bytes');
});

test('base64 matches Node for every length and PCM stays little-endian', () => {
  for (let length = 0; length < 70; length++) {
    const bytes = Uint8Array.from({ length }, (_, i) => (i * 37 + length) & 0xff);
    assert.equal(bytesToBase64(bytes), Buffer.from(bytes).toString('base64'));
  }
  const samples = new Float32Array([0, 1, -1, 0.5]);
  const decoded = Buffer.from(float32ToBase64(samples), 'base64');
  assert.equal(decoded.readFloatLE(4), 1);
  assert.equal(decoded.readFloatLE(8), -1);
  assert.equal(float32ToBase64([0.5]), float32ToBase64(new Float32Array([0.5])));
});

test('decision input keeps raw JSON and typed content byte-for-byte', () => {
  const { Envelope } = loadLibrary();
  const raw = '{"state":{"z":18446744073709551615,"a":9007199254740993,"n":-0.0},"questions":{}}';
  const envelope = Envelope.decisionRequestJson(raw);
  assert.equal(encode(envelope).requestJson, raw);
  const request = { state: { kind: 'json', jsonText: '{"z":1,"a":1.0}' }, questions: [
    { id: 'q', instructions: { kind: 'text', text: 'choose\u0000' }, kind: { kind: 'choice', options: [{ key: 'a' }] } },
  ] };
  assert.deepEqual(wire.fromWireEnvelope(encode(Envelope.decisionRequest(request))),
    { kind: 'decisionRequest', request, metadata: {} });
  assert.throws(() => encode({ kind: 'decisionRequest', request, requestJson: raw }), /exactly one/);
});

test('decision results preserve f64 median boundary and negative infinity', () => {
  const decisions = { passes: 1, inputTokens: 512, answers: [{ questionId: 'q',
    value: { kind: 'score', value: 1, statistic: 'median' }, confidence: 0.5000000018693014,
    distribution: [
      { key: '0', rawScore: 0, probability: 0.4999999981306987, origin: 'caller' },
      { key: '1', rawScore: 1e-8, probability: 0.5000000018693014, origin: 'caller' },
      { key: '2', rawScore: '-Infinity', probability: 0, origin: 'caller' },
    ],
  }] };
  const result = wire.fromWireResult({ envelope: { kind: 'decisions', decisions, metadata: { tokens_in: '512', tokens_out: '0' } },
    outputType: 'decisions', modelId: 'd1', latencyMs: 1, executionTarget: 'local', metrics: { totalMs: 1, stageLatenciesMs: [] }, toolCalls: [] });
  assert.equal(result.decisions, decisions);
  assert.equal(result.tokensIn, 512);
  assert.equal(result.tokensOut, 0);
  assert.equal(result.decisions.answers[0].distribution[1].probability, 0.5000000018693014);
  assert.equal(JSON.parse(JSON.stringify(result)).decisions.answers[0].distribution[2].rawScore, '-Infinity');
  assert.throws(() => encode(result.envelope), /cannot be used as model input/);
});

test('bytes survive the round trip through the store byte for byte', () => {
  const roundTrip = (bytes) => {
    const tickets = new Tickets();
    const decoded = wire.fromWireEnvelope(wire.toWireEnvelope({ kind: 'audio', bytes }, tickets));
    tickets.discard();
    return decoded.bytes;
  };

  assert.deepEqual(roundTrip(new Uint8Array([1, 2, 3, 250])), new Uint8Array([1, 2, 3, 250]));
  assert.deepEqual(roundTrip(new Uint8Array(0)), new Uint8Array(0));
  const large = Uint8Array.from({ length: 8 << 20 }, (_, i) => i % 251);
  assert.deepEqual(roundTrip(large), large);

  // A view into a bigger buffer: only its own bytes cross.
  const big = new Uint8Array([9, 9, 9, 9, 1, 2, 3, 9, 9, 9]);
  const view = new Uint8Array(big.buffer, 4, 3);
  const fromView = roundTrip(view);
  assert.deepEqual(fromView, new Uint8Array([1, 2, 3]));
  assert.equal(fromView.byteOffset, 0);
  assert.equal(fromView.buffer.byteLength, 3);
  assert.equal(byteStore.size, 0);
});

test('put copies, so the caller may reuse its buffer at once', () => {
  const tickets = new Tickets();
  const bytes = new Uint8Array([1, 2, 3]);
  const encoded = wire.toWireEnvelope({ kind: 'audio', bytes }, tickets);
  bytes.fill(0);
  assert.deepEqual(wire.fromWireEnvelope(encoded).bytes, new Uint8Array([1, 2, 3]));
  tickets.discard();
});

test('a native envelope can be decoded once: its ticket is one-use', () => {
  const encoded = { kind: 'image', bytesTicket: byteStore.put(new Uint8Array([7])), format: 'png', metadata: {} };
  assert.deepEqual(wire.fromWireEnvelope(encoded).bytes, new Uint8Array([7]));
  assert.throws(() => wire.fromWireEnvelope(encoded), /unknown or already-taken ticket/);
  assert.throws(
    () => wire.fromWireEnvelope({ kind: 'audio', bytesTicket: 'bytes:0', metadata: {} }),
    /unknown or already-taken ticket/,
  );
});
