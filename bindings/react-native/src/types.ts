// Public types. They mirror the bolt `#[data]` records in
// crates/xybrid-bolt/src/lib.rs field for field (camelCase), so a value means
// the same thing here as in the Swift and Kotlin SDKs. tests/parity.test.mjs
// fails when bolt gains a field or export that is neither mapped here nor
// listed as intentionally excluded in parity.json.
//
// Binary payloads (audio, images) are `Uint8Array`s. TurboModules have no
// ArrayBuffer type, so they cross as tickets into a native byte store
// (src/bytes.ts). See README "Binary payloads".

/** Thermal band pushed to the routing engine. */
export type ThermalState = 'normal' | 'warm' | 'hot' | 'critical';

/** LLM message role, stored as `xybrid.role` envelope metadata. */
export type MessageRole = 'system' | 'user' | 'assistant';

/** Image encodings accepted by vision-language models. */
export type ImageFormat = 'png' | 'jpeg' | 'webp';

/** Free-form envelope metadata. Well-known keys have typed fields instead. */
export type EnvelopeMetadata = Record<string, string>;

interface EnvelopeBase {
  /** LLM message role (`xybrid.role` metadata). */
  role?: MessageRole;
  /** Raw metadata entries; typed fields win when both are set. */
  metadata?: EnvelopeMetadata;
}

/** Text input: an LLM prompt, or text to speak for TTS models. */
export interface TextEnvelope extends EnvelopeBase {
  kind: 'text';
  text: string;
  /** TTS voice (`voice_id` metadata). */
  voiceId?: string;
  /** TTS speed multiplier (`speed` metadata). */
  speed?: number;
}

/** Audio input or output: PCM/WAV bytes. */
export interface AudioEnvelope extends EnvelopeBase {
  kind: 'audio';
  /** Raw PCM/WAV bytes. */
  bytes: Uint8Array;
  /** Sample rate in Hz (`sample_rate` metadata). Defaults to 16000 on input. */
  sampleRate?: number;
  /** Channel count (`channels` metadata). Defaults to 1 on input. */
  channels?: number;
}

/** An embedding vector. */
export interface EmbeddingEnvelope extends EnvelopeBase {
  kind: 'embedding';
  data: number[];
}

/** An encoded image for vision-language models. */
export interface ImageEnvelope extends EnvelopeBase {
  kind: 'image';
  /** Raw PNG, JPEG or WebP bytes. */
  bytes: Uint8Array;
  format: ImageFormat;
}

/** A multi-part message, e.g. a prompt plus image attachments. */
export interface MultiPartEnvelope extends EnvelopeBase {
  kind: 'multipart';
  parts: Envelope[];
}

/** Content is text or raw ordered JSON; never decode JSON through a JS object. */
export type DecisionContent = { kind: 'text'; text: string } | { kind: 'json'; jsonText: string };
export interface DecisionOption { key: string; description?: DecisionContent }
export interface DecisionLevel { description?: DecisionContent }
export type DecisionQuestionKind =
  | { kind: 'choice'; options: DecisionOption[] }
  | { kind: 'yesNo'; yes?: DecisionContent; no?: DecisionContent }
  | { kind: 'score'; levels: DecisionLevel[] };
export interface DecisionQuestion { id: string; instructions?: DecisionContent; kind: DecisionQuestionKind }
export interface DecisionRequest { state?: DecisionContent; questions: DecisionQuestion[] }
export type DecisionOrigin = 'caller' | 'fixed';
export type ScoreStatistic = 'median' | 'expected';
export interface DecisionScore {
  key: string;
  /** Negative infinity is a string because JSON has no infinity number. */
  rawScore: number | '-Infinity';
  probability: number;
  origin: DecisionOrigin;
}
export type DecisionValue =
  | { kind: 'choice'; key: string }
  | { kind: 'yesNo'; pYes: number }
  | { kind: 'score'; value: number; statistic: ScoreStatistic };
export interface DecisionAnswer {
  questionId: string;
  distribution: DecisionScore[];
  value: DecisionValue;
  confidence?: number;
}
export interface Decisions { answers: DecisionAnswer[]; passes: number; inputTokens: number }
/** Exactly one typed request or raw Liquid SystemOne JSON string. */
export type DecisionRequestEnvelope = EnvelopeBase & ({
  kind: 'decisionRequest'; request: DecisionRequest; requestJson?: never;
} | {
  kind: 'decisionRequest'; requestJson: string; request?: never;
});
export interface DecisionsEnvelope extends EnvelopeBase { kind: 'decisions'; decisions: Decisions }

/** Input to (and output of) a model. Narrow on `kind`. */
export type Envelope =
  | TextEnvelope
  | AudioEnvelope
  | EmbeddingEnvelope
  | ImageEnvelope
  | MultiPartEnvelope
  | DecisionRequestEnvelope
  | DecisionsEnvelope;

/** The payload kinds an {@link Envelope} can carry. */
export type EnvelopeKind = Envelope['kind'];

/** A tool (function) the model may ask to call. */
export interface ToolDefinition {
  name: string;
  description: string;
  /**
   * JSON Schema of the arguments, as an object or a JSON string. Crosses the
   * boundary as a string (`parametersJson` in the other SDKs).
   */
  parameters: object | string;
}

/** A tool call the model emitted. */
export interface ToolCall {
  /** Echo this back as {@link ToolResult.callId}. */
  id: string;
  name: string;
  /** Arguments as a JSON string, exactly as the model produced them. */
  argumentsJson: string;
}

/** The outcome of running one tool, fed back with `Envelope.toolResults`. */
export interface ToolResult {
  /** The {@link ToolCall.id} this answers. */
  callId: string;
  name: string;
  /**
   * The tool's output: any JSON-serializable value, or an already-encoded
   * JSON string.
   */
  content: unknown;
}

/** Sampling parameters for LLM inference. Unset fields use model defaults. */
export interface GenerationConfig {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  minP?: number;
  topK?: number;
  repetitionPenalty?: number;
  stopSequences?: string[];
  /**
   * GBNF grammar constraining output (local llama backend only). Build one
   * from a JSON Schema with `jsonSchemaToGbnf`, or pass raw GBNF.
   */
  grammar?: string;
  /** Tools the model may call this turn. Empty means no tool calling. */
  tools?: ToolDefinition[];
}

/** Device-stress signals that abort a run early (bolt `XybridAbortSignal`). */
export type AbortSignalKind =
  | 'memoryPressureWarn'
  | 'memoryPressureCritical'
  | 'thermalHot'
  | 'thermalCritical';

/** Where a result was produced — observed fact, not a routing preference. */
export type ExecutionTarget = 'local' | 'cloud';

/** What kind of payload a model produces. */
export type OutputType = 'text' | 'audio' | 'embedding' | 'unknown' | 'decisions';

/** A PCM16 little-endian speech packet. Offsets count samples per channel. */
export interface TtsAudioChunk {
  pcmBase64: string;
  sampleRate: number;
  channels: number;
  firstSample: number;
}

/** Latency of one pipeline stage. */
export interface StageLatency {
  stageId: string;
  latencyMs: number;
}

/**
 * Measurements from the native runtime. LLM-only values are absent when the
 * model or backend does not report them.
 */
export interface InferenceMetrics {
  /** Total wall-clock inference time in milliseconds. */
  totalMs: number;
  /** Time to first generated token in milliseconds. */
  ttftMs?: number;
  /** Overall generated-token throughput. */
  tokensPerSecond?: number;
  /** Prompt-processing throughput. */
  prefillTps?: number;
  /** Generated-token decode throughput. */
  decodeTps?: number;
  /** Number of generated tokens. */
  tokensOut?: number;
  /** Per-stage measurements in native execution order. */
  stageLatenciesMs: StageLatency[];
}

/**
 * Trace and span ids (lowercase hex, 32 and 16 characters) of a traced run.
 * Pass it to `Observability.recordFeedback` / `recordEvaluation`.
 *
 * The member names are the portable reference shape every JavaScript package
 * shares (`{ trace_id, span_id }`), so a reference from this SDK can be handed
 * to `@xybrid/observability` or a server unchanged.
 */
export interface ObservationRef {
  trace_id: string;
  span_id: string;
}

/**
 * Delivery counters of one signal: live while export runs, the final ones after
 * shutdown until the next init, all zero before any.
 */
export interface SignalStats {
  accepted: number;
  exported: number;
  dropped: number;
  failed: number;
  pending: number;
}

export interface ObservabilityStats {
  enabled: boolean;
  traces: SignalStats;
  logs: SignalStats;
  metrics: SignalStats;
}

/** The result of one inference. */
export interface InferenceResult {
  /** The output, losslessly (payload plus metadata). */
  envelope: Envelope;
  outputType: OutputType;
  /** The model that answered — identical on the local and cloud legs. */
  modelId: string;
  /** Ordered typed decisions; probabilities retain double precision. */
  decisions?: Decisions;
  /** Total evaluated input tokens across passes. */
  tokensIn?: number;
  /** Generated tokens; zero for decisions. */
  tokensOut?: number;
  /** Text output, when the model produced text. */
  text?: string;
  /** Audio output (raw bytes), when the model produced audio. */
  audioBytes?: Uint8Array;
  /** Embedding output, when the model produced one. */
  embedding?: number[];
  /**
   * Chain-of-thought (`<think>` blocks) surfaced separately from `text`,
   * which never includes it. Absent when the model emitted none.
   */
  reasoningContent?: string;
  /** Tool calls the model emitted this turn. Empty unless tools were offered. */
  toolCalls: ToolCall[];
  latencyMs: number;
  metrics: InferenceMetrics;
  /** Where this answer actually came from. */
  executionTarget: ExecutionTarget;
  /** The run's trace reference; absent when observability is off or the run was not traced. */
  observation?: ObservationRef;
}

/** One token from a streaming run. */
export interface StreamToken {
  /** The decoded text of this step. */
  token: string;
  /** Raw token id, when the backend exposes one. */
  tokenId?: number;
  /** Zero-based position in the generated sequence. */
  index: number;
  /** Every emitted token so far, concatenated (tool-call blocks suppressed). */
  cumulativeText: string;
  /**
   * Set on the final token only: `'stop'`, `'length'`, or `'tool_calls'`
   * when the turn ended on a tool-call block.
   */
  finishReason?: string;
  /** Tool calls parsed from the turn — terminal token only. */
  toolCalls: ToolCall[];
  /**
   * The turn's raw output, tool-call block included — pass it to
   * `Envelope.toolResults` as `priorAssistantText`. Present only alongside
   * `toolCalls`.
   */
  rawText?: string;
}

/** Lifecycle of a model download. */
export type DownloadState = 'downloading' | 'ready' | 'failed' | 'cancelled';

/**
 * Download progress, bytes and state in one consistent read. `progress` is
 * aggregated across every artifact, never moves backwards, and reaches 1.0
 * only alongside `ready`.
 */
export interface DownloadStatus {
  state: DownloadState;
  /** 0.0 to 1.0. */
  progress: number;
  /** Bytes written so far, across every artifact. */
  downloadedBytes: number;
  /**
   * Declared total across every artifact; absent when the source publishes
   * no size (a Hugging Face repo, or a registry entry without one).
   */
  totalBytes?: number;
}

/** A TTS voice. */
export interface VoiceInfo {
  id: string;
  name: string;
  gender?: string;
  language?: string;
  style?: string;
}

/** Identity and capabilities of a loaded model. */
export interface ModelInfo {
  /** Immutable reference for the load that created this model. */
  loadObservationRef: ObservationRef | null;
  /** Registry / metadata id — not the native handle. */
  modelId: string;
  version: string;
  outputType: OutputType;
  isLlm: boolean;
  supportsStreaming: boolean;
  /** Whether the model emits true token-by-token output. */
  supportsTokenStreaming: boolean;
  /**
   * Whether the bundle declares tool-calling support; `null` when it says
   * nothing. Advisory — enforcement happens at run time.
   */
  supportsToolCalling: boolean | null;
  hasVoices: boolean;
  /** The model's resolved generation defaults. */
  defaultGenerationConfig: GenerationConfig;
}

/** Where a physical cache entry lives. */
export type CacheEntryLocation = 'registry' | 'extracted' | 'huggingFace' | 'huggingFaceHub';

/** One physical model entry in managed cache storage. */
export interface CacheEntry {
  modelId: string;
  location: CacheEntryLocation;
  path: string;
  sizeBytes: number;
}

/** Aggregate storage usage across every managed cache location. */
export interface CacheStatus {
  totalSizeBytes: number;
  entryCount: number;
  modelCount: number;
  extractedModelCount: number;
  cacheRoot: string;
}

/** Snapshot of a conversation context. */
export interface ConversationInfo {
  id: string;
  /** History turns, excluding the system envelope. */
  historyLength: number;
  hasSystem: boolean;
}

/** What one pipeline stage produced. */
export interface StageResult {
  /** The YAML `id:` (or the model id when the stage declares none). */
  stageId: string;
  /** This stage's output — also the next stage's input. */
  envelope: Envelope;
  outputType: OutputType;
  text?: string;
  audioBytes?: Uint8Array;
  latencyMs: number;
  /** Stages of one pipeline can run in different places. */
  executionTarget: ExecutionTarget;
  metrics: InferenceMetrics;
  observation?: ObservationRef;
}

/** Result of a pipeline run: the final output plus every stage's own. */
export interface PipelineResult {
  /** The final stage's output. */
  envelope: Envelope;
  outputType: OutputType;
  text?: string;
  audioBytes?: Uint8Array;
  /** Wall-clock time of the whole run. */
  latencyMs: number;
  /** Every executed stage, in order. */
  stages: StageResult[];
  observation?: ObservationRef;
}

/** Static description of a loaded pipeline. */
export interface PipelineInfo {
  name: string | null;
  stageNames: string[];
  stageCount: number;
}

/** Chunking options for a live ASR session. */
export interface StreamingConfig {
  observation?: ObservationOptions;
  /** Must be 16000 — the ASR backends are fixed there. Default 16000. */
  sampleRate?: number;
  /**
   * Chunk on speech boundaries with a Silero VAD model in `modelDir`
   * (containing `model.onnx`). Omit for fixed time windows.
   */
  vad?: { modelDir: string } | null;
  /** VAD sensitivity, 0.0–1.0. Default 0.5. Ignored without `vad`. */
  vadThreshold?: number;
  /** Language hint such as `'en'`; omit for the model default. */
  language?: string;
  /** Whisper encoder context in mel frames; omit for the model default. */
  audioCtx?: number;
}

/** A partial transcript from a live ASR session. */
export interface PartialResult {
  /** Most recent actual decoder execution; cached reads retain this reference. */
  decoderObservation: ObservationRef | null;
  /** Transcript so far. Cumulative — replace the previous partial. */
  text: string;
  /** `true` once this span is committed and will not change. */
  isStable: boolean;
  /** Monotonic chunk sequence number. */
  chunkSequence: number;
  /** Audio covered so far, in milliseconds. */
  audioDurationMs: number;
}

/** Discriminators used by the generated native decision enums. */
export type DecisionContentKind = DecisionContent['kind'];
export type DecisionQuestionType = DecisionQuestionKind['kind'];
export type DecisionValueKind = DecisionValue['kind'];

/** W3C parent, suppression and correlation shared by load and ASR APIs. */
export interface ObservationOptions {
  traceparent?: string;
  tracestate?: string;
  conversationId?: string;
  suppressTrace?: boolean;
}

/** Final transcript and the workflow covering the utterance. */
export interface TranscriptionResult {
  text: string;
  durationMs: number;
  chunksProcessed: number;
  observation: ObservationRef | null;
}
