// JNI glue between XybridModule.kt and the shared C++ byte store (../cpp).
// Kotlin holds the store as an opaque jlong: the address of a heap-allocated
// shared_ptr, so Kotlin owns one reference and the JS host functions own
// others. Destroying the handle drops only Kotlin's reference.

#include <jni.h>
#include <memory>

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

} // namespace

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, [] {});
}

extern "C" JNIEXPORT jlong JNICALL
Java_ai_xybrid_reactnative_XybridModule_nativeCreateByteStore(JNIEnv*, jobject) {
  auto* ref = new StoreRef(std::make_shared<xybrid::XybridByteStore>());
  return reinterpret_cast<jlong>(ref);
}

extern "C" JNIEXPORT void JNICALL
Java_ai_xybrid_reactnative_XybridModule_nativeDestroyByteStore(
    JNIEnv*,
    jobject,
    jlong handle) {
  delete fromHandle(handle);
}

// Called by React Native (through XybridModule.getBindingsInstaller) when the
// module is created for a runtime. The lambda runs later, so it captures its
// own copy of the shared_ptr rather than the handle.
extern "C" JNIEXPORT jobject JNICALL
Java_ai_xybrid_reactnative_XybridModule_nativeBindingsInstaller(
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
