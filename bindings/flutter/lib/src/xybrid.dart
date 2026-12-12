/// SDK initialization for Xybrid.
///
/// This provides the main entry point for initializing the Xybrid runtime.
library;

import 'dart:async';
import 'dart:io' show Platform;

import 'package:battery_plus/battery_plus.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';
import 'package:xybrid_flutter/src/rust/api/device.dart';
import 'package:xybrid_flutter/src/rust/api/sdk_client.dart';
import 'package:path_provider/path_provider.dart';
import 'rust/frb_generated.dart';

import 'device_snapshot.dart';
import 'model_loader.dart';
import 'pipeline.dart';
import 'runtime_config.dart';
import 'observability.dart';

/// A physical model entry occupying managed cache storage.
typedef CacheEntry = FfiCacheEntry;

/// The managed storage area containing a [CacheEntry].
typedef CacheEntryLocation = FfiCacheEntryLocation;

/// Aggregate storage usage across all managed model-cache areas.
typedef CacheStatus = FfiCacheStatus;

/// Main entry point for the Xybrid SDK.
///
/// Call [Xybrid.init] once before using any other Xybrid functionality.
/// Inference runs locally without an account. An API key configures cloud
/// authentication; observability export requires an explicit configuration.
///
/// ```dart
/// void main() async {
///   // Anonymous — local inference, telemetry disabled
///   await Xybrid.init();
///
///   // Now you can use Xybrid
///   final loader = XybridModelLoader.fromRegistry('kokoro-82m');
///   final model = await loader.load();
///   // ...
/// }
/// ```
class Xybrid {
  static bool _initialized = false;
  static Future<void>? _runtimeInitialization;

  /// Battery state subscription retained for the process lifetime so
  /// the underlying platform stream isn't garbage-collected. `null`
  /// outside iOS / Android — desktop platforms use xybrid-core's
  /// in-process pollers and don't subscribe here.
  ///
  /// The two lints below are intentional: the field exists solely
  /// to anchor the subscription against GC, and the SDK is a
  /// process-lifetime singleton (matches the Kotlin
  /// `Xybrid.init(context)` and Swift `Xybrid.initialize()` shapes —
  /// neither of which exposes a teardown either).
  // ignore: cancel_subscriptions, unused_field
  static StreamSubscription<BatteryState>? _batterySubscription;

  /// Private constructor to prevent instantiation.
  Xybrid._();

  /// Initialize the Xybrid runtime.
  ///
  /// This must be called once before using any Xybrid functionality.
  /// Runtime initialization is shared across concurrent callers. Supplied
  /// configuration is applied on every call; observability may be replaced.
  ///
  /// All parameters are optional. `apiKey` configures cloud authentication
  /// without enabling export. Pass `observability` to export traces/metrics/logs
  /// explicitly; content capture is on unless metadata-only is configured.
  /// `resourceTelemetry` controls device sampling independently of export.
  /// Legacy `ingestUrl` plus `apiKey` explicitly enables OTLP trace export;
  /// base URLs gain `/v1/traces`. Prefer `observability` for new integrations.
  ///
  /// `appLabel` is for Xybrid's own apps only: it names the app in registry
  /// analytics so its traffic is reported apart from third-party adoption.
  /// Pass a string literal, never a build-time value such as
  /// `String.fromEnvironment`, which would ship inside every build. A label
  /// must match `[a-z][a-z0-9_-]{0,31}`; any other value is dropped with a
  /// warning, and the first label set in a process wins. It grants nothing.
  ///
  /// ```dart
  /// await Xybrid.init(observability: ObservabilityConfig.xybrid(
  ///   apiKey: const String.fromEnvironment('XYBRID_API_KEY'),
  ///   metadataOnly: true,
  /// ));
  /// ```
  ///
  /// Throws an exception if initialization fails (e.g., native library not found).
  static Future<void> init({
    String? apiKey,
    String? gatewayUrl,
    String? ingestUrl,
    String? resourceTelemetry,
    ObservabilityConfig? observability,
    String? appLabel,
  }) async {
    await (_runtimeInitialization ??= _initializeRuntime());
    _applyRuntimeConfig(
      apiKey: apiKey,
      gatewayUrl: gatewayUrl,
      ingestUrl: ingestUrl,
      resourceTelemetry: resourceTelemetry,
      observability: observability,
      appLabel: appLabel,
    );
  }

  static Future<void> _initializeRuntime() async {
    try {
      // On iOS and macOS, we use static linking with -force_load.
      // The Rust symbols are linked directly into the main executable,
      // so we must use DynamicLibrary.process() to look them up.
      ExternalLibrary? externalLibrary;
      if (Platform.isIOS || Platform.isMacOS) {
        externalLibrary = ExternalLibrary.process(iKnowHowToUseIt: true);
      }

      if (!XybridRustLib.instance.initialized) {
        await XybridRustLib.init(externalLibrary: externalLibrary);
      }

      if (Platform.isAndroid) {
        final appDir = await getApplicationSupportDirectory();
        final cacheDir = '${appDir.path}/xybrid/models';
        XybridSdkClient.initSdkCacheDir(cacheDir: cacheDir);
      }

      await _registerPlatformObservers();

      _initialized = true;
    } catch (_) {
      _runtimeInitialization = null;
      rethrow;
    }
  }

  /// Check if the SDK has been initialized.
  ///
  /// Reports native runtime readiness. Exporter configuration can fail
  /// separately and be corrected by another [init] call.
  static bool get isInitialized => _initialized;

  static void setApiKey(String apiKey) {
    XybridSdkClient.setApiKey(apiKey: apiKey);
  }

  static void setGatewayUrl(String gatewayUrl) {
    XybridRuntimeConfig.gatewayUrl = gatewayUrl;
    XybridSdkClient.setGatewayUrl(gatewayUrl: gatewayUrl);
  }

  /// Point the cloud gateway at a platform base URL (staging, self-hosted).
  ///
  /// Pass a bare base URL — the `/v1` suffix is applied internally.
  static void setPlatformUrl(String url) {
    XybridSdkClient.setPlatformUrl(url: url);
  }

  /// Try the registry chat model's id at the gateway while its weights
  /// download. Only ids also listed in the gateway catalog can be served
  /// remotely.
  ///
  /// Only takes effect when an API key resolves. An uncached load asks the
  /// registry first, so other models (ASR, TTS, `.xyb` bundles) download and
  /// load as usual. [XybridModelLoader.fromRegistrySpeculative] opts a single
  /// load in instead.
  static void setSpeculativeCloud(bool enabled) {
    XybridSdkClient.setSpeculativeCloud(enabled: enabled);
  }

  /// Whether the global speculative-cloud default is on.
  static bool get isSpeculativeCloudEnabled =>
      XybridSdkClient.isSpeculativeCloudEnabled();

  /// Release every idle loaded model's memory; returns how many were released.
  ///
  /// Wire this to the app's low-memory signal, e.g. from a
  /// [WidgetsBindingObserver]:
  ///
  /// ```dart
  /// @override
  /// void didHaveMemoryPressure() => Xybrid.releaseMemory();
  /// ```
  ///
  /// Models with a run in flight are skipped, and a released model reloads
  /// itself the next time it is used — there is no new error to handle and
  /// nothing to reload by hand.
  static int releaseMemory() => XybridSdkClient.releaseMemory();

  /// Enable or disable automatic model release for subsequent loads.
  ///
  /// When enabled, loading a model while the device reports memory pressure
  /// first releases least-recently-used idle models. Off by default;
  /// [releaseMemory] works either way.
  static void setAutoRelease(bool enabled) {
    XybridSdkClient.setAutoRelease(enabled: enabled);
  }

  /// Whether automatic model release is enabled process-wide.
  static bool get isAutoReleaseEnabled =>
      XybridSdkClient.isAutoReleaseEnabled();

  static void applyDebugMemoryPressure() {
    XybridDevice.applyDebugMemoryPressure();
  }

  /// Check if a model is cached locally (extracted and ready to use).
  ///
  /// This is a pure filesystem check — no network access required.
  /// Returns `true` if the model has been previously downloaded and extracted.
  ///
  /// Use this to check model availability without triggering a download:
  /// ```dart
  /// if (Xybrid.isModelCached('kokoro-82m')) {
  ///   // Model is ready, can load instantly
  ///   final model = await Xybrid.model('kokoro-82m').load();
  /// } else {
  ///   // Model needs to be downloaded first
  /// }
  /// ```
  static bool isModelCached(String modelId) {
    return XybridSdkClient.isModelCached(modelId: modelId);
  }

  /// Returns aggregate storage usage across every managed model-cache area.
  static Future<CacheStatus> modelCacheStatus() =>
      XybridSdkClient.cacheStatus();

  /// Lists physical entries across registry, extraction, and Hugging Face caches.
  ///
  /// A model can appear more than once when its downloaded archive and extracted
  /// runtime directory are both present.
  static Future<List<CacheEntry>> modelCacheEntries() =>
      XybridSdkClient.cacheEntries();

  /// Returns whether [modelId] occupies any managed model-cache entry.
  ///
  /// This includes archives and shared downloads that may still need extraction.
  /// Use [isModelCached] to ask whether a registry model is ready to load.
  static Future<bool> hasCachedModelData(String modelId) =>
      XybridSdkClient.hasCachedModelData(modelId: modelId);

  /// Returns a preferred local path for [modelId], or `null` when absent.
  ///
  /// Presence does not necessarily mean the model is extracted and ready. Use
  /// [isModelCached] when a ready-to-load check is required.
  static Future<String?> cachedModelPath(String modelId) =>
      XybridSdkClient.cachedModelPath(modelId: modelId);

  /// Lists model IDs that are extracted, validated, and ready to run offline.
  static Future<List<String>> extractedModelIds() =>
      XybridSdkClient.listExtractedModelIds();

  /// Removes all managed cache entries for [modelId].
  ///
  /// Returns how many physical entries were deleted. Do not call this while the
  /// same model is loading.
  static Future<int> removeCachedModel(String modelId) =>
      XybridSdkClient.removeCachedModel(modelId: modelId);

  /// Clears all managed model-cache storage.
  ///
  /// Returns how many physical entries were deleted. Do not call this while any
  /// model is loading.
  static Future<int> clearModelCache() => XybridSdkClient.clearModelCache();

  /// Compatibility entry point for OTLP trace export. Prefer
  /// [XybridObservability.init]. A bare endpoint gains `/v1/traces`; full
  /// endpoint paths are preserved. Replaces previous export configuration.
  /// Legacy export remains metadata-only (no prompts, outputs or tool payloads).
  /// The export key does not change cloud authentication.
  @Deprecated('Use XybridObservability.init with ObservabilityConfig.xybrid')
  static void initTelemetry(
      {required String endpoint, required String apiKey}) {
    if (!_initialized) {
      throw StateError('Xybrid.init() must complete before initTelemetry()');
    }
    XybridSdkClient.initTelemetry(endpoint: endpoint, apiKey: apiKey);
  }

  /// Native exporter state, including shutdown and reconfiguration.
  @Deprecated('Use XybridObservability.stats.enabled')
  static bool get isTelemetryInitialized =>
      XybridSdkClient.isTelemetryInitialized();

  /// Runtime features compiled into the native xybrid library.
  static List<String> runtimeFeatures() => XybridSdkClient.runtimeFeatures();

  /// Whether a named runtime feature was compiled into the native library.
  static bool supportsRuntimeFeature(String feature) =>
      runtimeFeatures().contains(feature);

  /// Read the routing-engine's current view of device state.
  ///
  /// Returns the same [DeviceSnapshot] the engine reads internally on
  /// each routing decision — battery + thermal from the platform
  /// pollers / host pushes, CPU + memory from sysinfo. Force-refreshes
  /// on every call so a diagnostics surface that polls at ~1 Hz sees
  /// fresh data each tick. The refresh cost is bounded at `< 1 ms` on
  /// a warm monitor.
  ///
  /// Intended for app-side diagnostics views ("what does the routing
  /// engine see on this device right now?"). Production code should
  /// not poll this — the engine reads it internally.
  static DeviceSnapshot currentDeviceSnapshot() {
    return DeviceSnapshot.fromFfi(XybridDevice.currentSnapshot());
  }

  static void _applyRuntimeConfig({
    String? apiKey,
    String? gatewayUrl,
    String? ingestUrl,
    String? resourceTelemetry,
    ObservabilityConfig? observability,
    String? appLabel,
  }) {
    final key = _nonEmpty(apiKey);
    final gateway = _nonEmpty(gatewayUrl);
    final ingest = _nonEmpty(ingestUrl);
    final resourceMode = _nonEmpty(resourceTelemetry);
    // Not trimmed: the native SDK validates the label exactly as given.
    final label = appLabel == null || appLabel.isEmpty ? null : appLabel;

    // Before anything that can reach the registry, so every call carries it.
    if (label != null) {
      XybridSdkClient.setAppLabel(label: label);
    }

    // Validate all resource settings before starting/replacing an exporter.
    if (resourceMode != null) {
      XybridSdkClient.validateResourceTelemetry(mode: resourceMode);
    }
    if (key != null) {
      setApiKey(key);
    }
    if (gateway != null) {
      setGatewayUrl(gateway);
    }
    if (observability != null) {
      XybridObservability.init(observability);
    } else if (ingest != null) {
      if (key == null) {
        throw ArgumentError('ingestUrl requires an apiKey');
      }
      // Legacy explicit export opt-in; a bare key configures auth only.
      XybridSdkClient.configurePlatformTelemetry(
        apiKey: key,
        ingestUrl: ingest,
        resourceTelemetry: resourceMode,
      );
    }
    if (resourceMode != null) {
      XybridSdkClient.configureResourceTelemetry(mode: resourceMode);
    }
  }

  static String? _nonEmpty(String? value) {
    final trimmed = value?.trim();
    return trimmed == null || trimmed.isEmpty ? null : trimmed;
  }

  /// Create a ModelLoader for the specified model.
  ///
  /// This is the entry point for the **Loader → Model → Run** pattern.
  ///
  /// ## From Registry (recommended for production)
  /// ```dart
  /// final loader = Xybrid.model(modelId: 'whisper-tiny');
  /// final model = await loader.load();
  /// ```
  static XybridModelLoader model(String modelId) =>
      XybridModelLoader.fromRegistry(modelId);

  /// Create a PipelineRef for multi-stage inference pipelines.
  ///
  /// Pipelines orchestrate multiple models in sequence (e.g., ASR → LLM → TTS).
  ///
  /// ## From YAML Content
  /// ```dart
  /// final yaml = '''
  /// name: "Voice Assistant"
  /// stages:
  ///   - whisper-tiny
  ///   - llm-stage
  ///   - kokoro-tts
  /// ''';
  /// final ref = Xybrid.pipeline(yaml: yaml);
  /// final pipeline = await ref.load();
  /// ```
  ///
  /// ## From File
  /// ```dart
  /// final ref = Xybrid.pipeline(filePath: 'pipelines/voice-assistant.yaml');
  /// ```
  static XybridPipeline pipeline({String? yaml, String? filePath}) {
    final hasYaml = yaml != null;
    final hasFile = filePath != null;

    if (!hasYaml && !hasFile) {
      throw ArgumentError('Must provide either yaml or filePath');
    }

    if (hasYaml && hasFile) {
      throw ArgumentError('Only one source can be specified: yaml or filePath');
    }

    if (hasYaml) {
      return XybridPipeline.fromYaml(yaml);
    }

    return XybridPipeline.fromFile(filePath!);
  }

  /// Subscribe to OS-level battery state on mobile platforms and
  /// forward each reading into the routing engine via the FRB
  /// push-state surface. Desktop platforms (macOS / Linux / Windows)
  /// use xybrid-core's in-process pollers, and Flutter on iOS gets
  /// thermal in-Rust via NSProcessInfo, so this only runs on iOS and
  /// Android.
  ///
  /// `battery_plus` exposes a snapshot getter (`batteryLevel`) and a
  /// stream of high-level state changes (`onBatteryStateChanged`) but
  /// no continuous level stream. The level is therefore re-read on
  /// each state-change event (plug/unplug, charge full, etc.) plus
  /// once at init so the first cache miss isn't blind. Routing
  /// decisions are bucket-based (low / mid / high), so the resulting
  /// granularity is sufficient — the cache TTL inside `ResourceMonitor`
  /// is the limiting factor on freshness regardless.
  ///
  /// Thermal on Flutter Android is currently a gap: Dart has no
  /// cross-platform package wrapping `PowerManager.OnThermalStatusChangedListener`,
  /// and adding a Kotlin plugin layer is out of scope here. Consumer
  /// apps that need it can call `XybridDevice.setThermalState(...)`
  /// directly from their own platform channel.
  static Future<void> _registerPlatformObservers() async {
    if (!(Platform.isAndroid || Platform.isIOS)) {
      return;
    }
    final battery = Battery();
    await _pushBatteryLevel(battery);
    _batterySubscription = battery.onBatteryStateChanged.listen((_) {
      // Re-read the level on each state transition; battery_plus
      // doesn't expose a level stream so this is the canonical
      // refresh point.
      unawaited(_pushBatteryLevel(battery));
    });
  }

  static Future<void> _pushBatteryLevel(Battery battery) async {
    try {
      final level = await battery.batteryLevel;
      // battery_plus returns 0..=100 already; clamp defensively in case
      // a future platform impl reports out-of-range values rather than
      // throwing.
      final pct = level.clamp(0, 100);
      XybridDevice.setBatteryLevel(percent: pct);
    } catch (_) {
      // Sensor unavailable (emulator, sandboxed context, etc.) —
      // surface as "unknown" rather than a fake reading. The routing
      // engine treats `None` as "no signal" and falls back to other
      // evidence.
      XybridDevice.clearBatteryLevel();
    }
  }
}
