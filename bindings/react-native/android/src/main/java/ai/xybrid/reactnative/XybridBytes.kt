package ai.xybrid.reactnative

import com.facebook.react.turbomodule.core.interfaces.BindingsInstallerHolder
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

// The module's side of the C++ byte store (cpp/XybridByteStore.h) behind
// `global.__xybridBytes`. Codegen cannot carry binary data, so payloads cross
// as one-use string tickets: JS puts a payload's bytes in and passes the
// ticket through the TurboModule call, the codec takes them back out here, and
// results travel the other way.
//
// The store is reference-counted. This object owns one reference (the handle:
// a heap-allocated shared_ptr, see android/src/main/cpp/XybridBytesAndroid.cpp)
// and the JS host functions own the others, so closing it never frees bytes
// JS can still reach. Background calls may still take or put while the module
// is torn down, so every use holds the read lock and `close` the write lock:
// the handle is never freed under a call that is using it.

internal class XybridBytes : XybridByteTickets {
  private val lock = ReentrantReadWriteLock()
  private var handle: Long = nativeCreate()

  /** Installs `global.__xybridBytes` on a runtime; see XybridModule.getBindingsInstaller. */
  fun bindingsInstaller(): BindingsInstallerHolder = lock.read { nativeBindingsInstaller(open()) }

  override fun take(ticket: String): ByteArray? = lock.read { nativeTake(open(), ticket) }

  override fun put(bytes: ByteArray): String = lock.read { nativePut(open(), bytes) }

  /** Drops this module's reference to the store. Idempotent. */
  fun close() {
    lock.write {
      if (handle != 0L) {
        nativeDestroy(handle)
        handle = 0L
      }
    }
  }

  private fun open(): Long {
    if (handle == 0L) throw BridgeException.Handle("The Xybrid module was torn down")
    return handle
  }

  // Implemented in android/src/main/cpp/XybridBytesAndroid.cpp.
  private external fun nativeCreate(): Long
  private external fun nativeDestroy(handle: Long)
  private external fun nativeBindingsInstaller(handle: Long): BindingsInstallerHolder
  private external fun nativeTake(handle: Long, ticket: String): ByteArray?
  private external fun nativePut(handle: Long, bytes: ByteArray): String

  companion object {
    init {
      System.loadLibrary("xybridreactnative")
    }
  }
}
