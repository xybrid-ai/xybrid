// The public TS facade against a recording fake of the TurboModule: which
// native calls each API makes, in what order, and how handles, stop buttons
// and streams are cleaned up.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { byteStore, installFakeNative, loadLibrary, loadReactNativeStub } from './support/fake-native.mjs';

const lib = loadLibrary();
const {
  ConversationContext,
  Envelope,
  GenerationConfigs,
  Model,
  ModelLoader,
  Observability,
  ObservabilityConfig,
  Pipeline,
  Xybrid,
  isRetryable,
  isXybridError,
  jsonSchemaToGbnf,
} = lib;

const metrics = { totalMs: 3, stageLatenciesMs: [] };
const wireResult = (text = 'ok') => ({
  envelope: { kind: 'text', text, metadata: {} },
  outputType: 'text',
  modelId: 'qwen',
  latencyMs: 3,
  executionTarget: 'local',
  metrics,
  toolCalls: [],
});
const names = (calls) => calls.map(([name]) => name);

class Signal {
  aborted = false;
  listeners = new Set();
  addEventListener(_type, listener) {
    this.listeners.add(listener);
  }
  removeEventListener(_type, listener) {
    this.listeners.delete(listener);
  }
  abort() {
    this.aborted = true;
    for (const listener of this.listeners) listener();
  }
}

test('initialize forwards options; the SDK needs no init for local use', async () => {
  const calls = installFakeNative();
  await Xybrid.initialize({ apiKey: 'key' });
  assert.deepEqual(calls, [['initialize', { apiKey: 'key' }]]);
  assert.equal(Xybrid.isInitialized, true);

  const loadCalls = installFakeNative({ loadModel: () => 'model:1' });
  await ModelLoader.fromRegistry('qwen').load();
  assert.deepEqual(names(loadCalls), ['loadModel'], 'load() must not call initialize()');
});

test('model sources cross as { kind, value, revision? }', async () => {
  const calls = installFakeNative({ loadModel: () => 'model:1' });
  await ModelLoader.fromRegistry('a').load();
  await ModelLoader.fromRegistrySpeculative('b').load();
  await ModelLoader.fromBundle('/x.xyb').load();
  await ModelLoader.fromDirectory('/dir').load();
  await ModelLoader.fromHuggingFace('org/repo', { revision: 'v2' }).load();
  await ModelLoader.fromHuggingFace('org/repo').load();
  await ModelLoader.fromModelFile('/m.gguf').load();
  assert.deepEqual(
    calls.map(([, source]) => source),
    [
      { kind: 'registry', value: 'a' },
      { kind: 'registrySpeculative', value: 'b' },
      { kind: 'bundle', value: '/x.xyb' },
      { kind: 'directory', value: '/dir' },
      { kind: 'huggingFace', value: 'org/repo', revision: 'v2' },
      { kind: 'huggingFace', value: 'org/repo' },
      { kind: 'modelFile', value: '/m.gguf' },
    ],
  );
  assert.equal(Xybrid.model('z').source.kind, 'registry');
});

test('willSpeculate and download only apply to registry sources', async () => {
  const calls = installFakeNative({ willSpeculate: () => true, startDownload: () => 'download:1' });
  assert.equal(await ModelLoader.fromRegistry('a').willSpeculate(), false);
  assert.equal(await ModelLoader.fromRegistrySpeculative('a').willSpeculate(), true);
  assert.equal(await ModelLoader.fromDirectory('/d').download(), null);
  const download = await ModelLoader.fromRegistry('a').download({ platform: 'ios' });
  assert.equal(download.handle, 'download:1');
  assert.deepEqual(calls, [
    ['willSpeculate', 'a'],
    ['startDownload', 'a', 'ios'],
  ]);
});

test('run sends the wire envelope and options and decorates the result', async () => {
  const calls = installFakeNative({ run: () => wireResult('bonjour') });
  const model = new Model('model:1');
  const result = await model.run(Envelope.text('hi', { voiceId: 'v' }), {
    generationConfig: GenerationConfigs.greedy({ maxTokens: 8 }),
    correlationId: 'req',
  });
  assert.equal(result.text, 'bonjour');
  assert.deepEqual(calls, [
    [
      'run',
      'model:1',
      { kind: 'text', text: 'hi', metadata: { voice_id: 'v' } },
      {
        generationConfig: { temperature: 0, topP: 1, topK: 0, stopSequences: [], maxTokens: 8 },
        correlationId: 'req',
      },
    ],
  ]);
});

test('a signal becomes a native stop button, released after the run', async () => {
  const signal = new Signal();
  let release;
  const calls = installFakeNative({
    run: () => new Promise((resolve) => (release = resolve)),
  });
  const pending = new Model('model:1').run(Envelope.text('hi'), { signal });
  await new Promise((resolve) => setImmediate(resolve));
  signal.abort();
  await new Promise((resolve) => setImmediate(resolve));
  release(wireResult());
  await pending;
  assert.deepEqual(names(calls), ['createCancelToken', 'run', 'cancel', 'dispose']);
  const token = calls[1][3].cancel;
  assert.match(token, /^cancel:/);
  assert.deepEqual(calls[2], ['cancel', token]);
  assert.deepEqual(calls[3], ['dispose', token]);
  assert.equal(signal.listeners.size, 0);
});

test('an already-aborted signal cancels before the run starts', async () => {
  const signal = new Signal();
  signal.abort();
  const calls = installFakeNative({ run: () => wireResult() });
  await new Model('model:1').run(Envelope.text('hi'), { signal });
  assert.deepEqual(names(calls), ['createCancelToken', 'cancel', 'run', 'dispose']);
});

test('a context crosses as its handle', async () => {
  const calls = installFakeNative({ createContext: () => 'context:7', run: () => wireResult() });
  const chat = await ConversationContext.create('chat-1');
  await chat.setSystem('Be brief.');
  await chat.push(Envelope.user('hello'));
  await new Model('model:1').run(Envelope.user('again'), { context: chat });
  assert.deepEqual(calls[0], ['createContext', 'chat-1']);
  assert.deepEqual(calls[1], [
    'contextSetSystem',
    'context:7',
    { kind: 'text', text: 'Be brief.', metadata: { 'xybrid.role': 'system' } },
  ]);
  assert.deepEqual(calls[2][2].metadata, { 'xybrid.role': 'user' });
  assert.equal(calls[3][3].context, 'context:7');
});

test('streaming yields tokens, returns the result and disposes the stream', async () => {
  const events = [
    { kind: 'token', token: { token: 'Hel', index: 0, cumulativeText: 'Hel', toolCalls: [] } },
    { kind: 'token', token: { token: 'lo', index: 1, cumulativeText: 'Hello', toolCalls: [] } },
    { kind: 'complete', result: wireResult('Hello') },
  ];
  const calls = installFakeNative({ streamStart: () => 'stream:1', streamNext: () => events.shift() });
  const generator = new Model('model:1').runStreaming(Envelope.text('hi'));
  const tokens = [];
  let next = await generator.next();
  while (!next.done) {
    tokens.push(next.value.token);
    next = await generator.next();
  }
  assert.deepEqual(tokens, ['Hel', 'lo']);
  assert.equal(next.value.text, 'Hello');
  assert.deepEqual(names(calls), ['streamStart', 'streamNext', 'streamNext', 'streamNext', 'dispose']);
  assert.deepEqual(calls.at(-1), ['dispose', 'stream:1']);
});

test('breaking out of a stream disposes it (which aborts generation)', async () => {
  const calls = installFakeNative({
    streamStart: () => 'stream:2',
    streamNext: () => ({ kind: 'token', token: { token: 'x', index: 0, cumulativeText: 'x', toolCalls: [] } }),
  });
  for await (const token of new Model('model:1').runStreaming(Envelope.text('hi'))) {
    assert.equal(token.token, 'x');
    break;
  }
  assert.deepEqual(names(calls), ['streamStart', 'streamNext', 'dispose']);
});

test('speech streaming preserves audio packets, observation controls and terminal reference', async () => {
  const observation = { trace_id: 'a'.repeat(32), span_id: 'b'.repeat(16) };
  const audio = { pcmBase64: 'AQA=', sampleRate: 24000, channels: 1, firstSample: 0 };
  const events = [
    { kind: 'audio', audio },
    { kind: 'complete', result: { ...wireResult(''), observation } },
  ];
  const calls = installFakeNative({ streamStart: () => 'speech:1', streamNext: () => events.shift() });
  const traceparent = `00-${'a'.repeat(32)}-${'c'.repeat(16)}-01`;
  const stream = new Model('model:1').runTtsStreaming(Envelope.text('Hello'), { traceparent });
  assert.deepEqual(await stream.next(), { done: false, value: audio });
  const terminal = await stream.next();
  assert.equal(terminal.done, true);
  assert.deepEqual(terminal.value.observation, observation);
  assert.equal(calls[0][3].traceparent, traceparent);
  assert.deepEqual(calls.at(-1), ['dispose', 'speech:1']);
});

test('ending speech iteration cancels the native stream', async () => {
  const calls = installFakeNative({
    streamStart: () => 'speech:2',
    streamNext: () => ({ kind: 'audio', audio: { pcmBase64: '', sampleRate: 24000, channels: 1, firstSample: 0 } }),
  });
  for await (const _ of new Model('model:1').runTtsStreaming(Envelope.text('Hello'))) break;
  assert.deepEqual(calls.at(-1), ['dispose', 'speech:2']);
});

test('a failing pull still disposes the stream and rethrows', async () => {
  const failure = Object.assign(new Error('boom'), { code: 'xybrid_inference_error' });
  const calls = installFakeNative({
    streamStart: () => 'stream:3',
    streamNext: () => {
      throw failure;
    },
  });
  await assert.rejects(async () => {
    for await (const _ of new Model('model:1').runStreaming(Envelope.text('hi'))) {
      // unreachable
    }
  }, failure);
  assert.deepEqual(calls.at(-1), ['dispose', 'stream:3']);
});

test('model info and loaded state use the opaque handle and preserve native metadata', async () => {
  const metadata = {
    modelId: 'fixture-model',
    version: '1.2.3',
    outputType: 'audio',
    isLlm: false,
    supportsStreaming: true,
    supportsTokenStreaming: false,
    supportsToolCalling: null,
    hasVoices: true,
    loadObservationRef: null,
  };
  const calls = installFakeNative({
    modelInfo: () => ({
      ...metadata,
      defaultGenerationConfig: {
        maxTokens: 256,
        stopSequences: [],
        tools: [{ name: 'f', description: 'd', parametersJson: '{}' }],
      },
    }),
    isLoaded: () => false,
  });
  const model = new Model('model:7');
  assert.deepEqual(await model.info(), {
    ...metadata,
    defaultGenerationConfig: {
      maxTokens: 256,
      stopSequences: [],
      tools: [{ name: 'f', description: 'd', parameters: '{}' }],
    },
  });
  assert.equal(await model.isLoaded(), false);
  assert.deepEqual(calls, [['modelInfo', 'model:7'], ['isLoaded', 'model:7']]);
});

test('model queries propagate the native handle error', async () => {
  const failure = Object.assign(new Error('unknown or released model handle'), { code: 'xybrid_handle' });
  const rejectHandle = () => { throw failure; };
  installFakeNative({ modelInfo: rejectHandle, isLoaded: rejectHandle });
  const model = new Model('missing');
  await assert.rejects(model.info(), (error) => error === failure);
  await assert.rejects(model.isLoaded(), (error) => error === failure);
});

test('download progress polls until a terminal state and yields changes only', async () => {
  const statuses = [
    { state: 'downloading', progress: 0, downloadedBytes: 0 },
    { state: 'downloading', progress: 0, downloadedBytes: 0 },
    { state: 'downloading', progress: 0.5, downloadedBytes: 5, totalBytes: 10 },
    { state: 'ready', progress: 1, downloadedBytes: 10, totalBytes: 10 },
  ];
  installFakeNative({ startDownload: () => 'download:9', downloadHandleStatus: () => statuses.shift() });
  const download = await ModelLoader.fromRegistry('a').download();
  const seen = [];
  for await (const status of download.progress({ intervalMs: 1 })) seen.push(status.progress);
  assert.deepEqual(seen, [0, 0.5, 1]);
});

test('live ASR sessions feed Float32 samples as a ticket and pull partials until null', async () => {
  const partials = [
    { text: 'he', isStable: false, chunkSequence: 0, audioDurationMs: 100 },
    { text: 'hello', isStable: true, chunkSequence: 1, audioDurationMs: 200 },
    null,
  ];
  const fed = [];
  const calls = installFakeNative({
    openStreamingSession: () => 'session:1',
    sessionFeed: (_session, ticket) => {
      fed.push(byteStore.take(ticket));
    },
    sessionNextPartial: () => partials.shift(),
    sessionFlush: () => ({ text: 'hello', durationMs: 200, chunksProcessed: 2,
      observation: { trace_id: 'a'.repeat(32), span_id: 'b'.repeat(16) } }),
  });
  const session = await new Model('model:1').stream({ language: 'en' });
  await session.feed(new Float32Array([0.25]));
  // A view into a bigger buffer, and a plain number array.
  await session.feed(new Float32Array([9, -0.5, 9]).subarray(1, 2));
  await session.feed([1]);
  const texts = [];
  for await (const partial of session.partials()) texts.push(partial.text);
  const terminal = await session.flush();
  assert.equal(terminal.text, 'hello');
  assert.equal(terminal.observation.span_id, 'b'.repeat(16));
  await session.release();
  assert.deepEqual(texts, ['he', 'hello']);
  assert.deepEqual(calls[0], ['openStreamingSession', 'model:1', { language: 'en' }]);
  assert.match(calls[1][2], /^bytes:\d+$/);
  const samples = fed.map((bytes) => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)]);
  assert.deepEqual(samples, [[0.25], [-0.5], [1]]);
  assert.equal(byteStore.size, 0);
  assert.deepEqual(calls.at(-1), ['dispose', 'session:1']);
});

test('observability configs build natively only on init, with every setter applied', async () => {
  const calls = installFakeNative();
  const config = ObservabilityConfig.otlp('http://collector:4318')
    .setTracesEndpoint('http://collector:4318/v1/traces')
    .setHeader('x-tenant', 'a')
    .setHeader('x-env', 'dev')
    .setJsonProtocol(true)
    .setService('demo', '1.2.3')
    .setResourceAttribute('deployment.environment', 'dev')
    .setMetadataOnly(true)
    .setMaxContentBytes(4096)
    .setLiveTraceIntervalMs(250);
  assert.equal(calls.length, 0, 'setters stay in JS');
  await config.init();
  assert.deepEqual(calls, [
    [
      'observabilityInit',
      {
        kind: 'otlp',
        endpoint: 'http://collector:4318',
        tracesEndpoint: 'http://collector:4318/v1/traces',
        headers: { 'x-tenant': 'a', 'x-env': 'dev' },
        jsonProtocol: true,
        service: { name: 'demo', version: '1.2.3' },
        resourceAttributes: { 'deployment.environment': 'dev' },
        metadataOnly: true,
        maxContentBytes: 4096,
        liveTraceIntervalMs: 250,
      },
    ],
  ]);

  await ObservabilityConfig.xybrid('key').setService('demo').init();
  assert.deepEqual(calls[1], ['observabilityInit', { kind: 'xybrid', apiKey: 'key', service: { name: 'demo' } }]);
});

test('observability controls forward timeouts, refs and feedback', async () => {
  const signal = (exported) => ({ accepted: exported, exported, dropped: 0, failed: 0, pending: 0 });
  const stats = { enabled: true, traces: signal(3), logs: signal(0), metrics: signal(1) };
  const calls = installFakeNative({
    observabilityStats: () => stats,
    observabilityDefaultTracesEndpoint: () => 'https://ingest.xybrid.dev/v1/traces',
    observabilityRecordFeedback: () => true,
    observabilityRecordEvaluation: () => false,
  });
  const ref = { trace_id: 'a'.repeat(32), span_id: 'b'.repeat(16) };
  assert.deepEqual(await Observability.stats(), stats);
  assert.equal(await Observability.defaultTracesEndpoint(), 'https://ingest.xybrid.dev/v1/traces');
  await Observability.flush();
  await Observability.shutdown(1000);
  assert.equal(await Observability.recordFeedback(ref, { score: 1, comment: 'great' }), true);
  assert.equal(await Observability.recordEvaluation(ref, { name: 'relevance', scoreValue: 0.8 }), false);
  assert.deepEqual(calls.slice(2), [
    ['observabilityFlush', 5000],
    ['observabilityShutdown', 1000],
    ['observabilityRecordFeedback', ref, { score: 1, comment: 'great' }],
    ['observabilityRecordEvaluation', ref, { name: 'relevance', scoreValue: 0.8 }],
  ]);
});

test('run results carry the observation and runs forward the trace fields', async () => {
  const observation = { trace_id: 'c'.repeat(32), span_id: 'd'.repeat(16) };
  const calls = installFakeNative({ run: () => ({ ...wireResult(), observation }) });
  const result = await new Model('model:1').run(Envelope.text('hi'), {
    traceparent: '00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01',
    conversationId: 'conv-1',
    suppressTrace: false,
    frameSessionId: 'camera-7',
  });
  assert.deepEqual(result.observation, observation);
  assert.deepEqual(calls[0][3], {
    traceparent: '00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01',
    conversationId: 'conv-1',
    suppressTrace: false,
    frameSessionId: 'camera-7',
  });
});

test('pipelines load from any source and forward only the trace fields', async () => {
  const calls = installFakeNative({
    loadPipeline: () => 'pipeline:1',
    runPipeline: () => ({
      envelope: { kind: 'text', text: 'done', metadata: {} },
      outputType: 'text',
      latencyMs: 2,
      stages: [],
    }),
  });
  const pipeline = await Pipeline.fromYaml('name: x');
  const result = await pipeline.run(Envelope.text('go'), {
    correlationId: 'c',
    tracestate: 's',
    generationConfig: { maxTokens: 1 },
    frameSessionId: 'camera-7',
  });
  await (await Pipeline.fromFile('file:///p.yaml')).run(Envelope.text('go'));
  assert.equal(result.text, 'done');
  assert.deepEqual(calls[0], ['loadPipeline', { kind: 'yaml', value: 'name: x' }]);
  assert.deepEqual(calls[1][3], { correlationId: 'c', tracestate: 's' });
  assert.equal(calls[3][3], null);
});

test('tool results round-trip through the native envelope builder', async () => {
  const calls = installFakeNative({
    toolResultsEnvelope: () => ({
      kind: 'text',
      text: 'continuation',
      metadata: { 'xybrid.role': 'user', 'xybrid.tool_results': '[]' },
    }),
  });
  const envelope = await Envelope.toolResults('weather?', '<tool_call>…', [
    { callId: '1', name: 'weather', content: { tempC: 21 } },
  ]);
  assert.equal(envelope.role, 'user');
  assert.equal(envelope.metadata['xybrid.tool_results'], '[]');
  assert.deepEqual(calls[0][3], [{ callId: '1', name: 'weather', contentJson: '{"tempC":21}' }]);
});

test('userMessage builds a user multipart and rejects non-images', () => {
  const image = Envelope.image(new Uint8Array([105, 86, 66, 79]), 'jpg');
  assert.equal(image.format, 'jpeg');
  const message = Envelope.userMessage('what is this?', [image]);
  assert.equal(message.kind, 'multipart');
  assert.equal(message.role, 'user');
  assert.throws(() => Envelope.userMessage('x', [Envelope.text('nope')]), /only image envelopes/);
});

test('jsonSchemaToGbnf serializes object schemas', async () => {
  const calls = installFakeNative({ jsonSchemaToGbnf: () => 'root ::= ...' });
  assert.equal(await jsonSchemaToGbnf({ type: 'object' }), 'root ::= ...');
  await jsonSchemaToGbnf('{"type":"string"}');
  assert.deepEqual(calls.map(([, schema]) => schema), ['{"type":"object"}', '{"type":"string"}']);
});

test('releaseMemoryOnWarning follows AppState memory warnings', async () => {
  const calls = installFakeNative({ releaseMemory: () => 2 });
  const appState = loadReactNativeStub().AppState;
  const unsubscribe = Xybrid.releaseMemoryOnWarning();
  appState.__emit('memoryWarning');
  appState.__emit('change');
  unsubscribe();
  appState.__emit('memoryWarning');
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(names(calls), ['releaseMemory']);
  assert.equal(appState.__listenerCount(), 0);
});

test('cache helpers use the Swift/Kotlin names', async () => {
  const calls = installFakeNative();
  await Xybrid.modelCacheStatus();
  await Xybrid.modelCacheEntries();
  await Xybrid.hasCachedModelData('a');
  await Xybrid.cachedModelPath('a');
  await Xybrid.extractedModelIds();
  await Xybrid.removeCachedModel('a');
  await Xybrid.clearModelCache();
  assert.deepEqual(names(calls), [
    'cacheStatus',
    'cacheEntries',
    'cacheIsModelCached',
    'cacheModelPath',
    'cacheExtractedModelIds',
    'cacheRemoveModel',
    'cacheClear',
  ]);
});

test('error helpers recognise native rejections', () => {
  const offline = Object.assign(new Error('no network'), { code: 'xybrid_offline' });
  const handle = Object.assign(new Error('gone'), { code: 'xybrid_handle' });
  assert.equal(isXybridError(offline), true);
  assert.equal(isRetryable(offline), true);
  assert.equal(isRetryable(handle), false);
  assert.equal(isXybridError(Object.assign(new Error('x'), { code: 'EFOO' })), false);
  assert.equal(isXybridError('xybrid_offline'), false);
});

test('every public entry point named in parity.json exists', async () => {
  const { readFile } = await import('node:fs/promises');
  const parity = JSON.parse(await readFile(new URL('../parity.json', import.meta.url), 'utf8'));
  const apis = new Set(
    [...Object.values(parity.functions), ...Object.values(parity.methods)]
      .map((entry) => entry.api)
      .filter(Boolean),
  );
  for (const api of apis) {
    if (api.includes('#')) {
      const [owner, method] = api.split('#');
      assert.equal(typeof lib[owner]?.prototype?.[method], 'function', `${api} is not a method`);
    } else {
      const value = api.split('.').reduce((object, key) => object?.[key], lib);
      assert.equal(typeof value, 'function', `${api} is not exported`);
    }
  }
});

test('manual operations forward parents, measurements and disposal', async () => {
  const parent = { traceparent: '00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-00' };
  const reference = { trace_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', span_id: 'cccccccccccccccc' };
  const calls = installFakeNative({
    observationStart: (kind) => `observation:${kind}`,
    observationContext: () => parent,
    observationReference: () => reference,
    observationIsFinished: () => true,
  });
  const workflow = await lib.WorkflowObservation.start('chat', parent);
  assert.deepEqual(await workflow.context(), parent);
  assert.deepEqual(await workflow.observationRef(), reference);
  const inference = await lib.InferenceObservation.start({ operation: 'chat', provider: 'litert' }, await workflow.context());
  await inference.recordChunk();
  await inference.recordFirstToken(123);
  await inference.recordUsage({ inputTokens: 0, outputTokens: 3 });
  await inference.recordInputMessages('[{"role":"user","parts":[]}]');
  await inference.recordOutputMessages('[{"role":"assistant","parts":[]}]');
  await inference.recordSystemInstructions('[]');
  await inference.recordToolDefinitions('[]');
  await inference.recordFinishReasons(['stop']);
  await inference.recordResponse('resp', 'model');
  await inference.complete();
  assert.equal(await inference.isFinished(), true);
  await inference.dispose();
  const tool = await lib.ToolObservation.start({ name: 'lookup', argumentsJson: '{}' }, parent);
  await tool.recordResult('{"ok":true}');
  await tool.fail('application_error');
  await tool.dispose();
  const load = await lib.ModelLoadObservation.start({ model: 'm', sizeBytes: 0 }, parent);
  await load.recordCacheHit(false);
  await load.cancel();
  await load.dispose();
  await workflow.complete();
  await workflow.dispose();
  assert.deepEqual(calls[0], ['observationStart', 'workflow', { name: 'chat' }, parent]);
  assert.ok(calls.some(([method, handle, field, value]) => method === 'observationRecord'
    && handle === 'observation:inference' && field === 'usage'
    && value.inputTokens === 0 && value.outputTokens === 3));
  assert.deepEqual(calls.filter(([method]) => method === 'dispose').map(([, handle]) => handle),
    ['observation:inference', 'observation:tool', 'observation:modelLoad', 'observation:workflow']);
});

test('pipeline wire conversion preserves workflow and stage references', async () => {
  const reference = { trace_id: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', span_id: 'bbbbbbbbbbbbbbbb' };
  installFakeNative({
    loadPipeline: () => 'pipeline:refs',
    runPipeline: () => ({ envelope: { kind: 'text', text: 'ok', metadata: {} }, outputType: 'text', latencyMs: 1,
      observation: reference, stages: [{ stageId: 's', envelope: { kind: 'text', text: 'ok', metadata: {} },
        outputType: 'text', latencyMs: 1, executionTarget: 'local', metrics, observation: reference }] }),
  });
  const pipeline = await Pipeline.fromYaml('name: refs');
  const result = await pipeline.run(Envelope.text('hi'));
  assert.deepEqual(result.observation, reference);
  assert.deepEqual(result.stages[0].observation, reference);
  await pipeline.release();
});

test('model loads forward observation controls and expose the load reference', async () => {
  const reference = { trace_id: 'e'.repeat(32), span_id: 'f'.repeat(16) };
  const calls = installFakeNative({
    loadModel: () => 'model:observed',
    modelInfo: () => ({ modelId: 'm', loadObservationRef: reference, defaultGenerationConfig: {} }),
  });
  const parent = { traceparent: `00-${'e'.repeat(32)}-${'1'.repeat(16)}-01`, conversationId: 'chat-42' };
  const loader = ModelLoader.fromDirectory('/models/m');
  const observed = loader.withObservation(parent);
  parent.conversationId = 'mutated-after-capture';
  const model = await observed.load();
  await loader.load();
  assert.deepEqual(calls[0], ['loadModel', {
    kind: 'directory', value: '/models/m',
    observation: { traceparent: `00-${'e'.repeat(32)}-${'1'.repeat(16)}-01`, conversationId: 'chat-42' },
  }]);
  assert.deepEqual(calls[1], ['loadModel', { kind: 'directory', value: '/models/m' }], 'the original loader is unchanged');
  assert.deepEqual((await model.info()).loadObservationRef, reference);
});

test('live ASR sessions forward observation controls and decoder references', async () => {
  const decoder = { trace_id: 'a'.repeat(32), span_id: 'c'.repeat(16) };
  const workflow = { trace_id: 'a'.repeat(32), span_id: 'b'.repeat(16) };
  const partials = [{ text: 'hi', isStable: true, chunkSequence: 0, audioDurationMs: 100, decoderObservation: decoder }, null];
  const calls = installFakeNative({
    openStreamingSession: () => 'session:observed',
    sessionNextPartial: () => partials.shift(),
    sessionFlush: () => ({ text: 'hi', durationMs: 100, chunksProcessed: 1, observation: workflow }),
  });
  const observation = { traceparent: `00-${'a'.repeat(32)}-${'d'.repeat(16)}-01`, suppressTrace: false };
  const session = await new Model('model:1').stream({ observation });
  const seen = [];
  for await (const partial of session.partials()) seen.push(partial.decoderObservation);
  const terminal = await session.flush();
  await session.release();
  assert.deepEqual(calls[0], ['openStreamingSession', 'model:1', { observation }]);
  assert.deepEqual(seen, [decoder]);
  assert.deepEqual(terminal.observation, workflow);
  assert.deepEqual(calls.at(-1), ['dispose', 'session:observed']);
});

test('observability configs forward propagation, device identity and content rules', async () => {
  const calls = installFakeNative();
  await ObservabilityConfig.otlp('http://collector:4318')
    .allowProviderContext('https://api.provider.example')
    .allowProviderContext('https://other.example:8443')
    .setDeviceId('device-1')
    .addLiteralRedaction('secret', '[redacted]')
    .omitContentAttribute('gen_ai.tool.call.arguments')
    .init();
  assert.deepEqual(calls, [['observabilityInit', {
    kind: 'otlp',
    endpoint: 'http://collector:4318',
    providerOrigins: ['https://api.provider.example', 'https://other.example:8443'],
    deviceId: 'device-1',
    redactionRules: [
      { kind: 'replaceLiteral', find: 'secret', replacement: '[redacted]' },
      { kind: 'omitAttribute', key: 'gen_ai.tool.call.arguments' },
    ],
  }]]);
  assert.throws(() => ObservabilityConfig.otlp('http://c').addLiteralRedaction('', 'x'), TypeError);
  assert.throws(() => ObservabilityConfig.otlp('http://c').omitContentAttribute(''), TypeError);
});

test('a released observation handle rejects later calls with a typed handle error', async () => {
  // A registry-backed fake, shaped like XybridHandles: dispose removes the
  // entry (the native side then cancels unfinished work), later calls reject.
  const live = new Map();
  const released = (handle) => Object.assign(new Error(`unknown or released handle: ${handle}`), { code: 'xybrid_handle' });
  const entry = (handle) => {
    if (!live.has(handle)) throw released(handle);
    return live.get(handle);
  };
  const calls = installFakeNative({
    observationStart: (kind) => { const handle = `observation:${kind}:${live.size}`; live.set(handle, { finished: false }); return handle; },
    observationComplete: (handle) => { entry(handle).finished = true; },
    observationIsFinished: (handle) => entry(handle).finished,
    dispose: (handle) => { live.delete(handle); },
  });
  const workflow = await lib.WorkflowObservation.start('released');
  await workflow.dispose();
  await workflow.dispose(); // idempotent, like the native registry
  await assert.rejects(workflow.complete(), (error) => isXybridError(error) && error.code === 'xybrid_handle');
  await assert.rejects(workflow.isFinished(), (error) => error.code === 'xybrid_handle');
  assert.equal(live.size, 0);
  assert.deepEqual(names(calls), ['observationStart', 'dispose', 'dispose', 'observationComplete', 'observationIsFinished']);
});

test('observation handles live in the registry that module invalidation disposes', () => {
  // Native shims cannot run here, so pin the wiring the cancellation-on-
  // teardown guarantee rests on: each observation is an entry of the module's
  // one handle registry, invalidate() disposes that registry, and disposing an
  // entry releases the generated handle (cancel without flush).
  const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
  const kotlinModule = read('android/src/main/java/ai/xybrid/reactnative/XybridModule.kt');
  const kotlinEntry = read('android/src/main/java/ai/xybrid/reactnative/XybridObservationEntry.kt');
  const kotlinHandles = read('android/src/main/java/ai/xybrid/reactnative/XybridHandles.kt');
  const swiftModule = read('ios/XybridModuleImpl.swift');
  const swiftEntry = read('ios/XybridObservationEntry.swift');

  assert.match(kotlinModule, /handles\.insert\(entry, "observation"\)/);
  assert.match(kotlinModule, /override fun invalidate\(\) \{[\s\S]*?handles\.disposeAll\(\)[\s\S]*?\n  \}/);
  assert.match(kotlinEntry, /class XybridObservationEntry[\s\S]*?: AutoCloseable \{\s*override fun close\(\) = owner\.close\(\)/);
  assert.match(kotlinHandles, /onClose: \(\(\) -> Unit\)\? = \(value as\? AutoCloseable\)/);
  for (const kind of ['XybridWorkflowObservation', 'XybridToolObservation', 'XybridInferenceObservation', 'XybridModelLoadObservation']) {
    assert.match(kotlinEntry, new RegExp(`val op = ${kind}\\.new\\([^\\n]*\\n\\s*XybridObservationEntry\\(op,`), `${kind} is the entry's owner`);
    assert.match(swiftEntry, new RegExp(`let op = try ${kind}\\(`), `${kind} is retained by the entry`);
  }
  assert.match(swiftModule, /self\.handles\.insert\(entry, kind: "observation"\)/);
  assert.match(swiftModule, /@objc public func invalidate\(\) \{[\s\S]*?handles\.disposeAll\(\)[\s\S]*?\n  \}/);
});

test('binary inputs cross as tickets and are freed whether or not native takes them', async () => {
  const audio = Envelope.audio(new Uint8Array([1, 2, 3]), { sampleRate: 16000 });
  const taken = [];
  installFakeNative({
    run: (_model, envelope) => {
      taken.push(byteStore.take(envelope.bytesTicket));
      return wireResult('heard');
    },
  });
  assert.equal((await new Model('model:1').run(audio)).text, 'heard');
  assert.deepEqual(taken, [new Uint8Array([1, 2, 3])]);
  assert.equal(byteStore.size, 0);

  // Native rejects before it reaches the envelope (a stale handle): JS frees it.
  const rejecting = () => {
    throw Object.assign(new Error('unknown handle'), { code: 'xybrid_handle' });
  };
  installFakeNative({ run: rejecting, contextPush: rejecting, runPipeline: rejecting, streamStart: rejecting });
  await assert.rejects(new Model('model:1').run(audio), /unknown handle/);
  const context = new ConversationContext('context:1');
  await assert.rejects(
    context.push(Envelope.userMessage('what is this?', [Envelope.image(new Uint8Array([4]), 'png')])),
    /unknown handle/,
  );
  await assert.rejects((await Pipeline.fromYaml('name: x')).run(audio), /unknown handle/);
  await assert.rejects(new Model('model:1').runStreaming(audio).next(), /unknown handle/);
  assert.equal(byteStore.size, 0);

  // A malformed envelope still throws synchronously from a non-async API.
  assert.throws(() => context.push({ kind: 'audio', bytes: 'AQID' }), /must be a Uint8Array/);
  assert.equal(byteStore.size, 0);
});

test('binary results arrive as Uint8Array, taken out of the store once', async () => {
  const speech = new Uint8Array([82, 73, 70, 70]);
  installFakeNative({
    run: () => ({
      ...wireResult(),
      envelope: { kind: 'audio', bytesTicket: byteStore.put(speech), metadata: { sample_rate: '24000' } },
      outputType: 'audio',
    }),
    contextHistory: () => [
      { kind: 'image', bytesTicket: byteStore.put(new Uint8Array([5])), format: 'png', metadata: {} },
    ],
  });
  const result = await new Model('model:1').run(Envelope.text('hi'));
  assert.ok(result.audioBytes instanceof Uint8Array);
  assert.deepEqual(result.audioBytes, speech);
  assert.equal(result.envelope.sampleRate, 24000);
  const [turn] = await new ConversationContext('context:1').history();
  assert.deepEqual(turn.bytes, new Uint8Array([5]));
  assert.equal(byteStore.size, 0);
});
