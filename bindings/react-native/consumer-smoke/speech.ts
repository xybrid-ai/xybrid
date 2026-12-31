import { Envelope, type InferenceResult, type ModelLoader } from '@xybrid/react-native';
import { toByteArray } from 'base64-js';

function peak(pcm: Uint8Array): number {
  if (!pcm.length || pcm.length % 2 !== 0) throw new Error('Invalid PCM16 packet');
  const view = new DataView(pcm.buffer, pcm.byteOffset, pcm.length);
  let max = 0;
  for (let i = 0; i < pcm.length; i += 2) {
    max = Math.max(max, Math.abs(view.getInt16(i, true)));
  }
  return max;
}

function checkAudio(result: InferenceResult | undefined, samples: number, amplitude: number) {
  const metadata = result?.envelope.metadata;
  if (metadata?.tts_status !== 'completed' || metadata.channels !== '1' ||
      metadata.sample_rate !== '24000' || metadata.samples !== String(samples)) {
    throw new Error('Incomplete synthesis or inconsistent PCM metadata');
  }
  if (samples < 2400 || amplitude <= 327) throw new Error('Speech is too short or silent');
}

// Exercise the installed pod and JS bridge. Drain the terminal result so a
// truncated or limited utterance cannot pass just because one packet arrived.
export async function checkSpeech(loader: ModelLoader): Promise<string> {
  const model = await loader.load();
  try {
    const text = 'Hello from the installed Xybrid package.';
    const stream = model.runTtsStreaming(Envelope.text(text));
    let samples = 0;
    let amplitude = 0;
    for (;;) {
      const next = await stream.next();
      if (next.done) {
        checkAudio(next.value, samples, amplitude);
        break;
      }
      const packet = next.value;
      if (packet.sampleRate !== 24000 || packet.channels !== 1 || packet.firstSample !== samples) {
        throw new Error('Unexpected speech format or discontinuous audio');
      }
      const pcm = toByteArray(packet.pcmBase64);
      amplitude = Math.max(amplitude, peak(pcm));
      samples += pcm.length / 2;
    }

    // The worker can buffer 32 packets. Keep it busy until the abort arrives.
    const controller = new AbortController();
    const interrupted = model.runTtsStreaming(Envelope.text((text + ' ').repeat(10)), {
      signal: controller.signal,
    });
    if ((await interrupted.next()).done) throw new Error('No speech to interrupt');
    controller.abort();
    let terminal = await interrupted.next();
    while (!terminal.done) terminal = await interrupted.next();
    if (terminal.value?.envelope.metadata?.tts_status !== 'cancelled') {
      throw new Error('Speech did not cancel');
    }
    const batch = await model.run(Envelope.text(text));
    const pcm = toByteArray(batch.audioBytesBase64 ?? '');
    checkAudio(batch, pcm.length / 2, peak(pcm));
    return `${samples} streamed samples, ${pcm.length / 2} batch samples after cancellation`;
  } finally {
    await model.release();
  }
}
