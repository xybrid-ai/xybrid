// JNI glue between XybridBytes.kt and the shared C++ byte store (../cpp).
// Kotlin holds the store as an opaque jlong: the address of a heap-allocated
// shared_ptr, so Kotlin owns one reference and the JS host functions own
// others. Destroying the handle drops only Kotlin's reference.

#include <jni.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ReactCommon/BindingsInstallerHolder.h>
#include <fbjni/fbjni.h>
#include <jsi/jsi.h>

#include "XybridByteStore.h"
#include "XybridBytesJSI.h"

namespace {

using StoreRef = std::shared_ptr<xybrid::XybridByteStore>;

StoreRef* fromHandle(jlong handle) {
  return reinterpret_cast<StoreRef*>(handle);
}

void throwOutOfMemory(JNIEnv* env, const char* message) {
  jclass error = env->FindClass("java/lang/OutOfMemoryError");
  if (error != nullptr) env->ThrowNew(error, message);
}

} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, [] {});
}

extern "C" JNIEXPORT jlong JNICALL
Java_ai_xybrid_reactnative_XybridBytes_nativeCreate(JNIEnv*, jobject) {
  auto* ref = new StoreRef(std::make_shared<xybrid::XybridByteStore>());
  return reinterpret_cast<jlong>(ref);
}

extern "C" JNIEXPORT void JNICALL
Java_ai_xybrid_reactnative_XybridBytes_nativeDestroy(JNIEnv*, jobject, jlong handle) {
  delete fromHandle(handle);
}

// Called by React Native (through XybridModule.getBindingsInstaller) when the
// module is created for a runtime. The lambda runs later, so it captures its
// own copy of the shared_ptr rather than the handle.
extern "C" JNIEXPORT jobject JNICALL
Java_ai_xybrid_reactnative_XybridBytes_nativeBindingsInstaller(
    JNIEnv*,
    jobject,
    jlong handle) {
  StoreRef store = *fromHandle(handle);
  return facebook::react::BindingsInstallerHolder::newObjectCxxArgs(
             [store](facebook::jsi::Runtime& rt) {
               xybrid::installXybridBytes(rt, store);
             })
      .release();
}

// The bytes JS put under `ticket`, removed from the store, or null when the
// ticket is unknown or already taken (the codec turns that into
// `xybrid_handle`). One copy: store vector -> Java byte[].
extern "C" JNIEXPORT jbyteArray JNICALL
Java_ai_xybrid_reactnative_XybridBytes_nativeTake(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring ticket) {
  const char* chars = env->GetStringUTFChars(ticket, nullptr);
  if (chars == nullptr) return nullptr; // OutOfMemoryError is pending.
  const std::string key(chars);
  env->ReleaseStringUTFChars(ticket, chars);

  std::vector<uint8_t> bytes;
  try {
    bytes = (*fromHandle(handle))->take(key);
  } catch (const std::out_of_range&) {
    return nullptr;
  }
  if (bytes.size() > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
    throwOutOfMemory(env, "byte payload too large for a Java array");
    return nullptr;
  }
  const auto length = static_cast<jsize>(bytes.size());
  jbyteArray out = env->NewByteArray(length);
  if (out == nullptr) return nullptr; // OutOfMemoryError is pending.
  if (length > 0) {
    env->SetByteArrayRegion(out, 0, length, reinterpret_cast<const jbyte*>(bytes.data()));
  }
  return out;
}

// Stores a copy of `bytes` (a native result on its way to JS) and returns its
// ticket. One copy: Java byte[] -> store vector.
extern "C" JNIEXPORT jstring JNICALL
Java_ai_xybrid_reactnative_XybridBytes_nativePut(
    JNIEnv* env,
    jobject,
    jlong handle,
    jbyteArray bytes) {
  const jsize length = env->GetArrayLength(bytes);
  std::string ticket;
  try {
    std::vector<uint8_t> buffer(static_cast<size_t>(length));
    if (length > 0) {
      env->GetByteArrayRegion(bytes, 0, length, reinterpret_cast<jbyte*>(buffer.data()));
    }
    ticket = (*fromHandle(handle))->put(std::move(buffer));
  } catch (const std::bad_alloc&) {
    throwOutOfMemory(env, "could not copy the byte payload");
    return nullptr;
  }
  return env->NewStringUTF(ticket.c_str());
}
