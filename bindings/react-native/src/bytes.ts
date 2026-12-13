// Binary payloads (audio, images, live-ASR PCM) cross the TurboModule
// boundary as one-use string tickets into a C++ byte store, because Codegen
// (React Native 0.76+) cannot carry ArrayBuffers or typed arrays. The native
// module installs the store on the JS runtime as `global.__xybridBytes`
// (cpp/XybridBytesJSI.cpp) when it is created, on the first import of this
// package.
//
//   JS -> native: `put` copies exactly the view's bytes into the store (one
//   copy, on the JS thread, so the caller may reuse its buffer at once), the
//   ticket rides the call, and the native codec takes the bytes out at the
//   start of the call.
//   native -> JS: the codec puts result bytes in, and `take` returns a
//   Uint8Array over the stored buffer without copying; the JS garbage
//   collector owns it from then on, so it outlives the model that made it.
//
// A call that sends tickets discards them once it settles (`withTickets`), so
// a ticket native never reached (a stale handle, a rejected argument) is freed
// at once instead of at the next reload.

/** The host object `cpp/XybridBytesJSI.cpp` installs. */
interface ByteStore {
  put(bytes: Uint8Array): string;
  take(ticket: string): Uint8Array;
  discard(ticket: string): void;
}

function installedStore(): ByteStore | undefined {
  return (globalThis as { __xybridBytes?: ByteStore }).__xybridBytes;
}

function store(): ByteStore {
  const bytes = installedStore();
  if (bytes == null) {
    throw new Error(
      '@xybrid/react-native: the native byte store (global.__xybridBytes) is not installed. ' +
        'The package requires the New Architecture; if it is enabled, rebuild the app so ' +
        'the native module matches this version.',
    );
  }
  return bytes;
}

/** The tickets one native call carries. */
export class Tickets {
  private readonly held: string[] = [];

  /** Copies `bytes` into the store and returns the ticket to send. */
  put(bytes: Uint8Array): string {
    const ticket = store().put(bytes);
    this.held.push(ticket);
    return ticket;
  }

  /** Frees every ticket native did not take. Idempotent; never throws. */
  discard(): void {
    const bytes = installedStore();
    for (const ticket of this.held.splice(0)) bytes?.discard(ticket);
  }
}

/**
 * Runs one native call with a fresh {@link Tickets} batch and discards it
 * once the call settles. A synchronous throw (say, a malformed envelope)
 * stays synchronous.
 */
export function withTickets<T>(call: (tickets: Tickets) => Promise<T>): Promise<T> {
  const tickets = new Tickets();
  let pending: Promise<T>;
  try {
    pending = call(tickets);
  } catch (error) {
    tickets.discard();
    throw error;
  }
  return pending.finally(() => tickets.discard());
}

/** The bytes native put under `ticket`. A ticket can be taken once. */
export function takeBytes(ticket: string): Uint8Array {
  return store().take(ticket);
}

/**
 * Float32 samples as little-endian bytes, without copying a Float32Array.
 * Every platform React Native runs on is little-endian, which is the byte
 * order the native codecs read.
 */
export function float32Bytes(samples: Float32Array | ArrayLike<number>): Uint8Array {
  const floats = samples instanceof Float32Array ? samples : Float32Array.from(samples);
  return new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
}
