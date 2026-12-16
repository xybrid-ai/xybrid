import Foundation
import XCTest
import Xybrid

/// Real speech synthesis through the installed Swift package, linked against
/// an XCFramework built with the zzz speech engine
/// (`//bindings/apple:XybridFFI_zzz`, `--//:tts_zzz=true`).
///
/// Phonon (`phonon-31m-en`, downloaded from the registry) runs a batch, a
/// stream and a cancelled stream; Kitten TTS 2 runs a batch from a local
/// bundle. Only the public API is used (`import Xybrid`, not `@testable`).
///
/// Every test skips unless `XYBRID_SPEECH` is `1`: the default XCFramework
/// (`//bindings/apple:XybridFFI`, which pull requests build) ships without the
/// speech engine, and `.github/workflows/build-apple.yml` runs this target
/// against it on every pull request. `xcodebuild` forwards a
/// variable to the test runner on a simulator only under the `TEST_RUNNER_`
/// prefix (prefix stripped), so `.github/workflows/test-zzz-apple.yml` passes
/// `TEST_RUNNER_XYBRID_SPEECH=1`. Optional variables, under the same prefix:
///
/// - `XYBRID_KITTEN_DIR`: a Kitten TTS 2 bundle directory, `model_metadata.json`
///   with `"type": "ZzzEmbed"` plus its four files (see
///   `bindings/unity/Samples~/KittenTts/model_metadata.json`). Its weights are
///   private model-store assets, so the Kitten test skips without it.
/// - `XYBRID_SPEECH_RESULTS`: a directory (a simulator reads and writes host
///   paths) where each test that reaches its end writes `<name>.wav` for
///   listening and then `<name>.txt` with its counters. The CI lane fails
///   unless every Phonon marker is there, so a skipped Phonon test cannot pass
///   for proof.
///
/// Phonon needs network for the registry download. Every native call runs off
/// the main thread under a time limit, so a hang fails the test, not the job.
final class SpeechRuntimeTests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
        guard environmentValue("XYBRID_SPEECH") == "1" else {
            throw XCTSkip(
                "Set XYBRID_SPEECH=1 (TEST_RUNNER_XYBRID_SPEECH=1 through xcodebuild) and link a speech "
                    + "XCFramework (//bindings/apple:XybridFFI_zzz) to run the speech runtime tests; the "
                    + "default XCFramework (//bindings/apple:XybridFFI) ships without the speech engine"
            )
        }
    }

    /// One batch run: completed PCM16 LE mono speech, at least half a second
    /// of it, and not silent.
    func testPhononBatchSynthesis() throws {
        let model = try loadPhonon()
        let result = try bounded("Phonon batch synthesis", seconds: runTimeout) {
            try model.run(envelope: XybridEnvelope.text(phononSentence))
        }
        let speech = try checkBatchSpeech(result, label: "Phonon batch")
        try saveResult("phonon-batch", speech.summary, pcm: speech.pcm, sampleRate: speech.sampleRate)
    }

    /// The pull stream: `.audio` chunks with one format, each starting where
    /// the previous one ended, then `.complete` and a result whose
    /// `tts_status` is `completed`. The terminal result repeats no audio.
    func testPhononStreamingDeliversContinuousAudio() throws {
        let model = try loadPhonon()
        let capture = try bounded("Phonon streaming synthesis", seconds: runTimeout) {
            () throws -> StreamCapture in
            let cancel = XybridCancellationToken()
            let streamId = try model.runStream(
                envelope: XybridEnvelope.text(phononSentence), options: nil, cancel: cancel)
            // stream_result already forgets the session; closing again is a no-op.
            defer { model.streamClose(streamId: streamId) }
            var capture = StreamCapture()
            drain: for _ in 0..<maxStreamEvents {
                let event = try model.streamNext(streamId: streamId)
                switch event.kind {
                case .audio:
                    if let chunk = event.audio {
                        capture.chunks.append(chunk)
                    } else {
                        capture.emptyAudioEvents += 1
                    }
                case .token:
                    capture.tokenEvents += 1
                case .complete:
                    capture.completed = true
                    break drain
                }
            }
            if capture.completed {
                capture.result = try model.streamResult(streamId: streamId)
            }
            return capture
        }

        XCTAssertTrue(capture.completed, "no .complete event within \(maxStreamEvents) events")
        XCTAssertEqual(capture.tokenEvents, 0, "a speech stream delivered text tokens")
        XCTAssertEqual(capture.emptyAudioEvents, 0, "an .audio event carried no chunk")
        let first = try XCTUnwrap(capture.chunks.first, "the stream delivered no audio chunk")
        XCTAssertEqual(first.channels, 1, "Phonon streams mono audio")
        XCTAssertGreaterThan(first.sampleRate, 0)
        let frameBytes = 2 * Int(first.channels)  // PCM16 LE
        var nextSample: UInt64 = 0
        var pcm = Data()
        for (index, chunk) in capture.chunks.enumerated() {
            XCTAssertEqual(chunk.sampleRate, first.sampleRate, "chunk \(index) changed the sample rate")
            XCTAssertEqual(chunk.channels, first.channels, "chunk \(index) changed the channel count")
            XCTAssertEqual(chunk.pcm.count % frameBytes, 0, "chunk \(index) is not whole PCM16 frames")
            XCTAssertEqual(
                chunk.firstSample, nextSample,
                "chunk \(index) does not start where the previous chunk ended")
            nextSample = chunk.firstSample + UInt64(chunk.pcm.count / frameBytes)
            pcm.append(chunk.pcm)
        }
        XCTAssertGreaterThanOrEqual(
            nextSample, UInt64(first.sampleRate) / 2, "the stream holds less than half a second of audio")
        let peak = peakAmplitude(pcm)
        XCTAssertGreaterThan(peak, silencePeak, "the streamed audio is silent")

        let result = try XCTUnwrap(capture.result)
        XCTAssertEqual(metadataValue(result, "tts_status"), "completed")
        XCTAssertEqual(metadataValue(result, "sample_rate"), String(first.sampleRate))
        XCTAssertEqual(metadataValue(result, "channels"), String(first.channels))
        XCTAssertEqual(metadataValue(result, "samples"), String(nextSample), "samples counts what the chunks carried")
        XCTAssertEqual(
            result.audioBytes?.count ?? 0, 0,
            "the terminal result repeats audio; streamed speech arrives only as .audio events")

        let summary = "model=\(result.modelId) chunks=\(capture.chunks.count) samples=\(nextSample) "
            + "sample_rate=\(first.sampleRate) peak=\(peak)"
        try saveResult("phonon-stream", summary, pcm: pcm, sampleRate: first.sampleRate)
    }

    /// Cancelling the token after the first chunk ends the stream with
    /// `.complete` and `tts_status` `cancelled`; the model then still speaks.
    ///
    /// That is the contract today: `XybridModel.run_tts_streaming` returns a
    /// cancelled summary, not an error, when the caller's token stopped the
    /// run, and the facade's `run_stream` turns it into the terminal
    /// `Complete` result. The facade's session also drops every `.audio`
    /// event once the token is cancelled, so nothing but `.complete` follows
    /// the cancel. `XybridError.cancelled` is not raised here (it covers
    /// model downloads), so any thrown error fails this test.
    func testPhononCancellationEndsTheStreamAndKeepsTheModelUsable() throws {
        let model = try loadPhonon()
        let capture = try bounded("Phonon cancelled stream", seconds: runTimeout) {
            () throws -> CancelCapture in
            let cancel = XybridCancellationToken()
            let streamId = try model.runStream(
                envelope: XybridEnvelope.text(phononLongText), options: nil, cancel: cancel)
            defer { model.streamClose(streamId: streamId) }
            var capture = CancelCapture()
            waiting: for _ in 0..<maxStreamEvents {
                let event = try model.streamNext(streamId: streamId)
                switch event.kind {
                case .audio:
                    capture.sawAudio = true
                    break waiting
                case .token:
                    capture.tokenEvents += 1
                case .complete:
                    capture.completedBeforeCancel = true
                    capture.result = try model.streamResult(streamId: streamId)
                    return capture
                }
            }
            guard capture.sawAudio else { return capture }
            cancel.cancel()
            drain: for _ in 0..<maxEventsAfterCancel {
                let event = try model.streamNext(streamId: streamId)
                switch event.kind {
                case .audio:
                    capture.audioAfterCancel += 1
                case .token:
                    capture.tokenEvents += 1
                case .complete:
                    capture.completed = true
                    break drain
                }
            }
            if capture.completed {
                capture.result = try model.streamResult(streamId: streamId)
            }
            return capture
        }

        let earlyStatus = capture.result.flatMap { metadataValue($0, "tts_status") } ?? "none"
        XCTAssertFalse(
            capture.completedBeforeCancel,
            "the long text completed before its first audio chunk (tts_status \(earlyStatus))")
        XCTAssertTrue(capture.sawAudio, "no audio chunk within \(maxStreamEvents) events")
        XCTAssertEqual(capture.tokenEvents, 0, "a speech stream delivered text tokens")
        XCTAssertTrue(capture.completed, "no .complete within \(maxEventsAfterCancel) events after the cancel")
        XCTAssertEqual(capture.audioAfterCancel, 0, "audio was delivered after the token was cancelled")
        let cancelled = try XCTUnwrap(capture.result)
        XCTAssertEqual(
            metadataValue(cancelled, "tts_status"), "cancelled",
            "a stream cancelled after its first chunk must end cancelled, not completed or limited")

        // The cancelled run released the model: a fresh batch run still speaks.
        let result = try bounded("Phonon batch synthesis after a cancelled stream", seconds: runTimeout) {
            try model.run(envelope: XybridEnvelope.text(phononSentence))
        }
        let speech = try checkBatchSpeech(result, label: "Phonon batch after cancellation")
        let cancelledSamples = metadataValue(cancelled, "samples") ?? "?"
        try saveResult(
            "phonon-cancel", "cancelled_samples=\(cancelledSamples) then " + speech.summary,
            pcm: speech.pcm, sampleRate: speech.sampleRate)
    }

    /// Kitten TTS 2 from a local bundle: the same batch checks as Phonon.
    func testKittenBatchSynthesisFromLocalBundle() throws {
        guard let directory = environmentValue("XYBRID_KITTEN_DIR") else {
            throw XCTSkip(
                "Set XYBRID_KITTEN_DIR (TEST_RUNNER_XYBRID_KITTEN_DIR through xcodebuild) to a Kitten TTS 2 "
                    + "bundle directory to run this test; its weights are private model-store assets, so "
                    + "no public run has them"
            )
        }
        let metadataURL = URL(fileURLWithPath: directory, isDirectory: true)
            .appendingPathComponent("model_metadata.json")
        guard FileManager.default.fileExists(atPath: metadataURL.path) else {
            throw SpeechTestFailure("XYBRID_KITTEN_DIR has no model_metadata.json: \(directory)")
        }
        let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: metadataURL)) as? [String: Any]
        let template = metadata?["execution_template"] as? [String: Any]
        XCTAssertEqual(
            template?["type"] as? String, "ZzzEmbed",
            "XYBRID_KITTEN_DIR must hold a Kitten TTS 2 bundle (execution_template.type ZzzEmbed)")

        let model = try bounded("load the Kitten TTS 2 bundle", seconds: loadTimeout) {
            try XybridModel(fromDirectory: directory)
        }
        XCTAssertEqual(model.outputType(), .audio, "the Kitten bundle is not a speech model")
        let result = try bounded("Kitten TTS 2 batch synthesis", seconds: runTimeout) {
            try model.run(envelope: XybridEnvelope.text(kittenSentence))
        }
        let speech = try checkBatchSpeech(result, label: "Kitten TTS 2 batch")
        try saveResult("kitten-batch", speech.summary, pcm: speech.pcm, sampleRate: speech.sampleRate)
    }
}

// MARK: - Inputs and limits

private let phononModelId = "phonon-31m-en"
private let phononSentence = "Hello from Xybrid. Phonon is speaking in the iOS Simulator."
private let kittenSentence = "Hello from Xybrid. Kitten is speaking in the iOS Simulator."
/// Long enough that synthesis is still running when the first chunk arrives:
/// the facade's channel holds 32 events, so the worker stops at a full channel
/// until the test reads or cancels.
private let phononLongText = """
    Hello there. Please tell me your name and explain what brought you to the village today, \
    before the gate closes for the night. The road from the river is long, and the lanterns \
    along it were never lit this season. Travellers who arrive after dark must wait in the \
    meadow until the watch changes at dawn. If you carry letters for the council, show them to \
    the keeper at the second arch, and she will send a runner ahead. Otherwise, rest by the \
    fire, eat what you can, and tell us everything you saw on the way here.
    """

/// Registry resolution plus the first download of the weights.
private let loadTimeout: TimeInterval = 600
private let runTimeout: TimeInterval = 180
private let maxStreamEvents = 100_000
private let maxEventsAfterCancel = 1_000
/// About -40 dBFS on a PCM16 scale: speech peaks far above it, silence and
/// dither stay below.
private let silencePeak = 327

// MARK: - Helpers

private struct StreamCapture {
    var chunks: [XybridTtsAudioChunk] = []
    var emptyAudioEvents = 0
    var tokenEvents = 0
    var completed = false
    var result: XybridResult?
}

private struct CancelCapture {
    var sawAudio = false
    var completedBeforeCancel = false
    var audioAfterCancel = 0
    var tokenEvents = 0
    var completed = false
    var result: XybridResult?
}

private struct Speech {
    let pcm: Data
    let sampleRate: UInt32
    let summary: String
}

private struct SpeechTestFailure: Error, CustomStringConvertible, LocalizedError {
    let description: String
    init(_ description: String) { self.description = description }
    var errorDescription: String? { description }
}

/// The result slot shared with the worker thread. `Swift.Result`: the Xybrid
/// module's `Result` is its inference result (`XybridResult`).
private final class Outcome<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Swift.Result<T, Error>?

    func set(_ value: Swift.Result<T, Error>) {
        lock.lock()
        result = value
        lock.unlock()
    }

    var value: Swift.Result<T, Error>? {
        lock.lock()
        defer { lock.unlock() }
        return result
    }
}

/// Runs `body` on a background thread and throws unless it returns within
/// `seconds`. A native call that hangs keeps its thread; the test fails.
private func bounded<T>(_ what: String, seconds: TimeInterval, _ body: @escaping () throws -> T) throws -> T {
    let outcome = Outcome<T>()
    let finished = DispatchSemaphore(value: 0)
    DispatchQueue.global(qos: .userInitiated).async {
        outcome.set(Swift.Result(catching: body))
        finished.signal()
    }
    guard finished.wait(timeout: .now() + seconds) == .success, let result = outcome.value else {
        throw SpeechTestFailure("\(what) did not finish within \(Int(seconds)) s")
    }
    return try result.get()
}

private func environmentValue(_ name: String) -> String? {
    guard let value = ProcessInfo.processInfo.environment[name], !value.isEmpty else { return nil }
    return value
}

private func metadataValue(_ result: XybridResult, _ key: String) -> String? {
    result.envelope.metadata.first { $0.key == key }?.value
}

private func loadPhonon() throws -> XybridModel {
    let model = try bounded("load \(phononModelId) from the registry", seconds: loadTimeout) {
        try Xybrid.model(phononModelId).loadSync()
    }
    XCTAssertEqual(model.outputType(), .audio, "\(phononModelId) did not load as a speech model")
    return model
}

/// The batch contract: `.audio` output carrying PCM16 LE mono at the
/// reported `sample_rate`, `samples` matching the bytes, `tts_status`
/// `completed`, at least half a second, and not silent.
private func checkBatchSpeech(_ result: XybridResult, label: String) throws -> Speech {
    XCTAssertEqual(result.outputType, .audio, "\(label): not an audio result")
    let pcm = try XCTUnwrap(result.audioBytes, "\(label): no audio output")
    XCTAssertEqual(metadataValue(result, "tts_status"), "completed", "\(label): tts_status")
    let sampleRate = try XCTUnwrap(
        metadataValue(result, "sample_rate").flatMap { UInt32($0) }, "\(label): no sample_rate")
    let channels = try XCTUnwrap(
        metadataValue(result, "channels").flatMap { UInt32($0) }, "\(label): no channels")
    let samples = try XCTUnwrap(
        metadataValue(result, "samples").flatMap { UInt64($0) }, "\(label): no samples")
    XCTAssertEqual(channels, 1, "\(label): speech is mono")
    XCTAssertGreaterThan(sampleRate, 0, "\(label): sample_rate")
    XCTAssertEqual(UInt64(pcm.count), samples * 2, "\(label): PCM16 LE mono is two bytes per sample")
    XCTAssertGreaterThanOrEqual(
        samples, UInt64(sampleRate) / 2, "\(label): less than half a second of audio")
    let peak = peakAmplitude(pcm)
    XCTAssertGreaterThan(peak, silencePeak, "\(label): the audio is silent")
    let summary = "model=\(result.modelId) samples=\(samples) sample_rate=\(sampleRate) peak=\(peak) "
        + "latency_ms=\(result.latencyMs)"
    return Speech(pcm: pcm, sampleRate: sampleRate, summary: summary)
}

/// The largest absolute PCM16 LE sample.
private func peakAmplitude(_ pcm: Data) -> Int {
    var peak = 0
    pcm.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
        var index = 0
        while index + 1 < raw.count {
            let sample = Int16(bitPattern: UInt16(raw[index]) | (UInt16(raw[index + 1]) << 8))
            peak = max(peak, abs(Int(sample)))
            index += 2
        }
    }
    return peak
}

/// Writes `<name>.wav`, then the `<name>.txt` marker, into
/// `XYBRID_SPEECH_RESULTS` when it is set.
private func saveResult(_ name: String, _ summary: String, pcm: Data, sampleRate: UInt32) throws {
    guard let directory = environmentValue("XYBRID_SPEECH_RESULTS") else { return }
    let base = URL(fileURLWithPath: directory, isDirectory: true)
    try wav(pcm, sampleRate: sampleRate).write(to: base.appendingPathComponent(name + ".wav"))
    try Data((summary + "\n").utf8).write(to: base.appendingPathComponent(name + ".txt"))
}

/// A mono PCM16 WAV file around `pcm`.
private func wav(_ pcm: Data, sampleRate: UInt32) -> Data {
    func littleEndian(_ value: UInt32, bytes: Int) -> [UInt8] {
        (0..<bytes).map { UInt8(truncatingIfNeeded: value >> (8 * $0)) }
    }
    let size = UInt32(pcm.count)
    var file = Data()
    file.append(contentsOf: Array("RIFF".utf8))
    file.append(contentsOf: littleEndian(36 + size, bytes: 4))
    file.append(contentsOf: Array("WAVEfmt ".utf8))
    file.append(contentsOf: littleEndian(16, bytes: 4))  // fmt chunk size
    file.append(contentsOf: littleEndian(1, bytes: 2))  // integer PCM
    file.append(contentsOf: littleEndian(1, bytes: 2))  // mono
    file.append(contentsOf: littleEndian(sampleRate, bytes: 4))
    file.append(contentsOf: littleEndian(sampleRate * 2, bytes: 4))  // byte rate
    file.append(contentsOf: littleEndian(2, bytes: 2))  // block align
    file.append(contentsOf: littleEndian(16, bytes: 2))  // bits per sample
    file.append(contentsOf: Array("data".utf8))
    file.append(contentsOf: littleEndian(size, bytes: 4))
    file.append(pcm)
    return file
}
