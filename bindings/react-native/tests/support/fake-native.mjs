// A recording fake of the TurboModule. Tests override the methods they care
// about; every call is logged as [name, ...args] for ordering assertions.

import { createRequire } from 'node:module';
import { join } from 'node:path';

const require = createRequire(import.meta.url);

/** The compiled public API (see tests/run.mjs). */
export function loadLibrary() {
  const lib = process.env.XYBRID_RN_LIB;
  if (!lib) throw new Error('run through tests/run.mjs (XYBRID_RN_LIB is unset)');
  return require(join(lib, 'index.js'));
}

/** Pure wire helpers, for the codec tests. */
export function loadWire() {
  return require(join(process.env.XYBRID_RN_LIB, 'wire.js'));
}

/** The byte-store helpers (src/bytes.ts), which are internal. */
export function loadBytes() {
  return require(join(process.env.XYBRID_RN_LIB, 'bytes.js'));
}

/** The stubbed `react-native` module the build resolves. */
export function loadReactNativeStub() {
  return require(join(process.env.XYBRID_RN_LIB, '..', 'node_modules', 'react-native'));
}

let counter = 0;

export function installFakeNative(overrides = {}) {
  const calls = [];
  const fake = new Proxy(
    {},
    {
      get(_target, name) {
        if (name === 'calls') return calls;
        return (...args) => {
          calls.push([name, ...args]);
          if (name in overrides) return Promise.resolve().then(() => overrides[name](...args));
          if (name === 'createCancelToken') return Promise.resolve(`cancel:${++counter}`);
          return Promise.resolve(null);
        };
      },
    },
  );
  globalThis.__xybridNative = fake;
  return calls;
}

/**
 * The C++ byte store's contract (cpp/XybridByteStore.h, cpp/XybridBytesJSI.cpp)
 * in memory, installed as `global.__xybridBytes` like the native module does:
 * `put` copies exactly the view's bytes, `take` is one-use and throws like the
 * host function, `discard` never throws. `size` counts what is still stored,
 * so tests can prove nothing leaks.
 */
function createFakeByteStore() {
  const entries = new Map();
  let next = 0;
  return {
    put(view) {
      const ticket = `bytes:${++next}`;
      entries.set(ticket, new Uint8Array(view.buffer, view.byteOffset, view.byteLength).slice());
      return ticket;
    },
    take(ticket) {
      const bytes = entries.get(ticket);
      if (bytes === undefined) {
        throw new Error(`xybrid_handle: unknown or already-taken ticket ${ticket}`);
      }
      entries.delete(ticket);
      return bytes;
    },
    discard(ticket) {
      entries.delete(ticket);
    },
    get size() {
      return entries.size;
    },
  };
}

export const byteStore = createFakeByteStore();
globalThis.__xybridBytes = byteStore;
