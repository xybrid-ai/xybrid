// Translation between the public types and the plain objects that cross the
// TurboModule boundary. Every convenience field (voiceId, speed, sampleRate,
// channels, role) is folded into / lifted out of envelope metadata HERE, once,
// so the native codecs stay generic and lossless: an envelope is a payload
// kind plus string metadata, exactly like bolt's `XybridEnvelope`.
//
// No TurboModule calls, so tests/wire.test.mjs covers these on Node. Binary
// payloads are the one exception to "plain objects": they cross as tickets
// into the byte store (src/bytes.ts), which the tests fake.

import { takeBytes, type Tickets } from './bytes';
import type {
  Decisions,
  DecisionRequest,
  DownloadStatus,
  Envelope,
  EnvelopeMetadata,
  GenerationConfig,
  InferenceMetrics,
  InferenceResult,
  MessageRole,
  ObservationRef,
  OutputType,
  PipelineResult,
  StageResult,
  StreamToken,
  ToolCall,
  ToolDefinition,
  ToolResult,
} from './types';

// Metadata keys the Rust core reads; see the Swift/Kotlin envelope factories.
const KEY_VOICE_ID = 'voice_id';
const KEY_SPEED = 'speed';
const KEY_SAMPLE_RATE = 'sample_rate';
const KEY_CHANNELS = 'channels';
const KEY_ROLE = 'xybrid.role';

const ROLES: readonly MessageRole[] = ['system', 'user', 'assistant'];

// -- Wire shapes --------------------------------------------------------------

export type WireEnvelope =
  | { kind: 'text'; text: string; metadata: EnvelopeMetadata }
  | { kind: 'audio'; bytesTicket: string; metadata: EnvelopeMetadata }
  | { kind: 'embedding'; data: number[]; metadata: EnvelopeMetadata }
  | { kind: 'image'; bytesTicket: string; format: string; metadata: EnvelopeMetadata }
  | { kind: 'multipart'; parts: WireEnvelope[]; metadata: EnvelopeMetadata }
  | { kind: 'decisionRequest'; request?: DecisionRequest; requestJson?: string; metadata: EnvelopeMetadata }
  | { kind: 'decisions'; decisions: Decisions; metadata: EnvelopeMetadata };

export interface WireToolDefinition {
  name: string;
  description: string;
  parametersJson: string;
}

export interface WireGenerationConfig {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  minP?: number;
  topK?: number;
  repetitionPenalty?: number;
  stopSequences?: string[];
  grammar?: string;
  tools?: WireToolDefinition[];
}

export interface WireRunOptions {
  generationConfig?: WireGenerationConfig;
  abortOn?: string[];
  fallbackToCloud?: boolean;
  maxGraceTokens?: number;
  correlationId?: string;
  traceparent?: string;
  tracestate?: string;
  conversationId?: string;
  suppressTrace?: boolean;
  frameSessionId?: string;
  /** Conversation-context handle. */
  context?: string;
  /** Cancellation-token handle. */
  cancel?: string;
}

export interface WireResult {
  envelope: WireEnvelope;
  outputType: OutputType;
  modelId: string;
  latencyMs: number;
  executionTarget: 'local' | 'cloud';
  metrics: InferenceMetrics;
  toolCalls: ToolCall[];
  reasoningContent?: string;
  observation?: ObservationRef | null;
}

export interface WireStreamToken {
  token: string;
  tokenId?: number;
  index: number;
  cumulativeText: string;
  finishReason?: string;
  toolCalls: ToolCall[];
  rawText?: string;
}

export type WireStreamEvent =
  | { kind: 'token'; token: WireStreamToken }
  | { kind: 'audio'; audio: import('./types').TtsAudioChunk }
  | { kind: 'complete'; result: WireResult };

export interface WireStageResult {
  observation?: ObservationRef | null;
  stageId: string;
  envelope: WireEnvelope;
  outputType: OutputType;
  latencyMs: number;
  executionTarget: 'local' | 'cloud';
  metrics: InferenceMetrics;
}

export interface WirePipelineResult {
  observation?: ObservationRef | null;
  envelope: WireEnvelope;
  outputType: OutputType;
  latencyMs: number;
  stages: WireStageResult[];
}

// -- Envelopes ----------------------------------------------------------------

function setIfDefined(target: EnvelopeMetadata, key: string, value: unknown): void {
  if (value !== undefined && value !== null) target[key] = String(value);
}

/**
 * Fold an envelope's convenience fields into metadata. Typed fields win over
 * raw `metadata` entries for the same key; audio input defaults to 16 kHz
 * mono, like the Swift and Kotlin `Envelope.audio` factories. Audio and image
 * bytes go into the byte store under `tickets`; the caller discards them once
 * the native call settles (see `withTickets`).
 */
export function toWireEnvelope(envelope: Envelope, tickets: Tickets): WireEnvelope {
  if (envelope == null || typeof envelope !== 'object') {
    throw new TypeError('An envelope must be an object with a `kind` field');
  }
  const metadata: EnvelopeMetadata = { ...(envelope.metadata ?? {}) };
  setIfDefined(metadata, KEY_ROLE, envelope.role);

  switch (envelope.kind) {
    case 'decisionRequest':
      if (typeof envelope.requestJson === 'string' && envelope.request === undefined) {
        return { kind: 'decisionRequest', requestJson: envelope.requestJson, metadata };
      }
      if (envelope.request !== undefined && envelope.requestJson === undefined) {
        return { kind: 'decisionRequest', request: envelope.request, metadata };
      }
      throw new TypeError('decision request requires exactly one typed request or JSON string');
    case 'decisions':
      throw new TypeError('decision results cannot be used as model input');
    case 'text':
      requireType(envelope.text, 'string', 'text envelope: `text`');
      setIfDefined(metadata, KEY_VOICE_ID, envelope.voiceId);
      setIfDefined(metadata, KEY_SPEED, envelope.speed);
      return { kind: 'text', text: envelope.text, metadata };
    case 'audio':
      requireBytes(envelope.bytes, 'audio envelope: `bytes`');
      setIfDefined(metadata, KEY_SAMPLE_RATE, envelope.sampleRate ?? metadata[KEY_SAMPLE_RATE] ?? 16000);
      setIfDefined(metadata, KEY_CHANNELS, envelope.channels ?? metadata[KEY_CHANNELS] ?? 1);
      return { kind: 'audio', bytesTicket: tickets.put(envelope.bytes), metadata };
    case 'embedding':
      if (!Array.isArray(envelope.data)) {
        throw new TypeError('embedding envelope: `data` must be a number array');
      }
      return { kind: 'embedding', data: envelope.data, metadata };
    case 'image':
      requireBytes(envelope.bytes, 'image envelope: `bytes`');
      return {
        kind: 'image',
        format: normalizeImageFormat(envelope.format),
        bytesTicket: tickets.put(envelope.bytes),
        metadata,
      };
    case 'multipart':
      if (!Array.isArray(envelope.parts)) {
        throw new TypeError('multipart envelope: `parts` must be an array');
      }
      return {
        kind: 'multipart',
        parts: envelope.parts.map((part) => toWireEnvelope(part, tickets)),
        metadata,
      };
    default:
      throw new TypeError(
        `Unknown envelope kind: ${String((envelope as { kind?: unknown }).kind)}`,
      );
  }
}

/**
 * Lift well-known metadata keys back into typed fields. Lossless. Audio and
 * image bytes are taken out of the byte store, so decode a native envelope
 * once.
 */
export function fromWireEnvelope(wire: WireEnvelope): Envelope {
  const metadata = { ...(wire.metadata ?? {}) };
  const role = metadata[KEY_ROLE] as MessageRole | undefined;
  const base = {
    ...(role && ROLES.includes(role) ? { role } : {}),
    metadata,
  };
  switch (wire.kind) {
    case 'decisionRequest':
      if (wire.request !== undefined) return { kind: 'decisionRequest', request: wire.request, ...base };
      if (typeof wire.requestJson === 'string') return { kind: 'decisionRequest', requestJson: wire.requestJson, ...base };
      throw new Error('invalid decision request from native');
    case 'decisions':
      return { kind: 'decisions', decisions: wire.decisions, ...base };
    case 'text': {
      const speed = parseNumber(metadata[KEY_SPEED]);
      return {
        kind: 'text',
        text: wire.text,
        ...(metadata[KEY_VOICE_ID] !== undefined ? { voiceId: metadata[KEY_VOICE_ID] } : {}),
        ...(speed !== undefined ? { speed } : {}),
        ...base,
      };
    }
    case 'audio': {
      const sampleRate = parseNumber(metadata[KEY_SAMPLE_RATE]);
      const channels = parseNumber(metadata[KEY_CHANNELS]);
      return {
        kind: 'audio',
        bytes: takeBytes(wire.bytesTicket),
        ...(sampleRate !== undefined ? { sampleRate } : {}),
        ...(channels !== undefined ? { channels } : {}),
        ...base,
      };
    }
    case 'embedding':
      return { kind: 'embedding', data: wire.data, ...base };
    case 'image':
      return {
        kind: 'image',
        bytes: takeBytes(wire.bytesTicket),
        format: normalizeImageFormat(wire.format),
        ...base,
      };
    case 'multipart':
      return { kind: 'multipart', parts: wire.parts.map(fromWireEnvelope), ...base };
    default:
      throw new Error(
        `Unexpected envelope kind from native: ${String((wire as { kind?: unknown }).kind)}`,
      );
  }
}

/** Accept `jpg` as an alias and reject anything the core cannot decode. */
export function normalizeImageFormat(format: string): 'png' | 'jpeg' | 'webp' {
  const normalized = String(format ?? '').trim().toLowerCase();
  if (normalized === 'jpg' || normalized === 'jpeg') return 'jpeg';
  if (normalized === 'png' || normalized === 'webp') return normalized;
  throw new TypeError(`Unsupported image format '${format}'. Supported: png, jpeg, jpg, webp`);
}

// -- Options ------------------------------------------------------------------

const GENERATION_KEYS = [
  'maxTokens',
  'temperature',
  'topP',
  'minP',
  'topK',
  'repetitionPenalty',
  'stopSequences',
  'grammar',
  'tools',
] as const;

export function toWireToolDefinition(tool: ToolDefinition): WireToolDefinition {
  const parameters = tool.parameters;
  return {
    name: tool.name,
    description: tool.description,
    parametersJson: typeof parameters === 'string' ? parameters : JSON.stringify(parameters),
  };
}

export function toWireGenerationConfig(config: GenerationConfig): WireGenerationConfig {
  const { tools, ...rest } = config;
  return {
    ...rest,
    ...(tools ? { tools: tools.map(toWireToolDefinition) } : {}),
  };
}

export function fromWireGenerationConfig(wire: WireGenerationConfig): GenerationConfig {
  const { tools, ...rest } = wire;
  return {
    ...rest,
    tools: (tools ?? []).map((tool) => ({
      name: tool.name,
      description: tool.description,
      parameters: tool.parametersJson,
    })),
  };
}

/** Inputs to {@link toWireRunOptions}: the serializable `RunOptions` fields. */
export interface RunOptionsInput {
  generationConfig?: GenerationConfig;
  abortOn?: string[];
  fallbackToCloud?: boolean;
  maxGraceTokens?: number;
  correlationId?: string;
  traceparent?: string;
  tracestate?: string;
  conversationId?: string;
  suppressTrace?: boolean;
  frameSessionId?: string;
}

/** The per-call trace fields, which pipelines accept too. */
const TRACE_KEYS = ['correlationId', 'traceparent', 'tracestate', 'conversationId', 'suppressTrace'] as const;

/**
 * Build the wire options. Sampling parameters must sit under
 * `generationConfig`; passing them at the top level is a mistake that would
 * otherwise be silently ignored, so it throws.
 */
export function toWireRunOptions(
  options: RunOptionsInput | undefined,
  handles: { context?: string | null; cancel?: string | null } = {},
): WireRunOptions | null {
  if (options != null && typeof options !== 'object') {
    throw new TypeError('Run options must be an object');
  }
  const misplaced = GENERATION_KEYS.filter((key) => options != null && key in options);
  if (misplaced.length > 0) {
    throw new TypeError(
      `Sampling parameters belong under \`generationConfig\` (got ${misplaced.join(', ')} ` +
        'at the top level of the run options)',
    );
  }
  const wire: WireRunOptions = {};
  if (options?.generationConfig) {
    wire.generationConfig = toWireGenerationConfig(options.generationConfig);
  }
  if (options?.abortOn) wire.abortOn = [...options.abortOn];
  if (options?.fallbackToCloud !== undefined) wire.fallbackToCloud = options.fallbackToCloud;
  if (options?.maxGraceTokens !== undefined) wire.maxGraceTokens = options.maxGraceTokens;
  if (options) Object.assign(wire, toWireTraceOptions(options));
  // A model-run field: pipelines take the trace fields only.
  if (options?.frameSessionId !== undefined) wire.frameSessionId = options.frameSessionId;
  if (handles.context) wire.context = handles.context;
  if (handles.cancel) wire.cancel = handles.cancel;
  return Object.keys(wire).length > 0 ? wire : null;
}

/** Only the trace fields of `options` that are set. */
export function toWireTraceOptions(options: RunOptionsInput): WireRunOptions {
  const wire: WireRunOptions = {};
  for (const key of TRACE_KEYS) {
    if (options[key] !== undefined) (wire as Record<string, unknown>)[key] = options[key];
  }
  return wire;
}

export function toWireToolResult(result: ToolResult): {
  callId: string;
  name: string;
  contentJson: string;
} {
  const { content } = result;
  return {
    callId: result.callId,
    name: result.name,
    contentJson: typeof content === 'string' ? content : JSON.stringify(content ?? null),
  };
}

// -- Results ------------------------------------------------------------------

/** Convenience payload fields derived from an envelope (no copies). */
function payloadFields(envelope: Envelope): {
  text?: string;
  audioBytes?: Uint8Array;
  embedding?: number[];
  decisions?: Decisions;
} {
  switch (envelope.kind) {
    case 'decisions':
      return { decisions: envelope.decisions };
    case 'text':
      return { text: envelope.text };
    case 'audio':
      return { audioBytes: envelope.bytes };
    case 'embedding':
      return { embedding: envelope.data };
    default:
      return {};
  }
}

export function fromWireResult(wire: WireResult): InferenceResult {
  const tokensIn = parseNumber(wire.envelope.metadata?.tokens_in);
  const tokensOut = parseNumber(wire.envelope.metadata?.tokens_out);
  const envelope = fromWireEnvelope(wire.envelope);
  return {
    ...(tokensIn !== undefined ? { tokensIn } : {}),
    ...(tokensOut !== undefined ? { tokensOut } : {}),
    envelope,
    outputType: wire.outputType,
    modelId: wire.modelId,
    ...payloadFields(envelope),
    ...(wire.reasoningContent !== undefined ? { reasoningContent: wire.reasoningContent } : {}),
    toolCalls: wire.toolCalls ?? [],
    latencyMs: wire.latencyMs,
    metrics: wire.metrics,
    executionTarget: wire.executionTarget,
    ...(wire.observation ? { observation: wire.observation } : {}),
  };
}

export function fromWireStreamToken(wire: WireStreamToken): StreamToken {
  return { ...wire, toolCalls: wire.toolCalls ?? [] };
}

function fromWireStage(wire: WireStageResult): StageResult {
  const envelope = fromWireEnvelope(wire.envelope);
  const payload = payloadFields(envelope);
  return {
    stageId: wire.stageId,
    envelope,
    outputType: wire.outputType,
    ...(payload.text !== undefined ? { text: payload.text } : {}),
    ...(payload.audioBytes !== undefined
      ? { audioBytes: payload.audioBytes }
      : {}),
    latencyMs: wire.latencyMs,
    executionTarget: wire.executionTarget,
    metrics: wire.metrics,
    ...(wire.observation ? { observation: wire.observation } : {}),
  };
}

export function fromWirePipelineResult(wire: WirePipelineResult): PipelineResult {
  const envelope = fromWireEnvelope(wire.envelope);
  const payload = payloadFields(envelope);
  return {
    envelope,
    outputType: wire.outputType,
    ...(payload.text !== undefined ? { text: payload.text } : {}),
    ...(payload.audioBytes !== undefined
      ? { audioBytes: payload.audioBytes }
      : {}),
    latencyMs: wire.latencyMs,
    stages: wire.stages.map(fromWireStage),
    ...(wire.observation ? { observation: wire.observation } : {}),
  };
}

export function fromWireDownloadStatus(wire: DownloadStatus): DownloadStatus {
  // Both shims omit `totalBytes` when unknown; drop an explicit null too so
  // callers can rely on `status.totalBytes === undefined`.
  const { totalBytes, ...rest } = wire;
  return totalBytes == null ? rest : { ...rest, totalBytes };
}

// -- Helpers ------------------------------------------------------------------

function requireType(value: unknown, type: 'string', what: string): void {
  if (typeof value !== type) throw new TypeError(`${what} must be a ${type}`);
}

function requireBytes(value: unknown, what: string): void {
  if (!(value instanceof Uint8Array)) {
    throw new TypeError(`${what} must be a Uint8Array`);
  }
}

function parseNumber(raw: string | undefined): number | undefined {
  if (raw === undefined) return undefined;
  const value = Number(raw);
  return Number.isFinite(value) ? value : undefined;
}
