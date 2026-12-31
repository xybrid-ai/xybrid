# ORT Android Shared Libraries

This directory contains the ONNX Runtime Android shared libraries used for on-device inference.

## Current Version

- **Version**: 1.23.2
- **Source**: Both libraries match the JNI binaries in Microsoft's
  [Android AAR](https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.23.2/).

## Contents

```
ort-android/
├── arm64-v8a/
│   └── libonnxruntime.so    # 18 MB — ORT shared library (ARM aarch64)
└── x86_64/
    └── libonnxruntime.so    # 22 MB — ORT shared library (x86-64)
```

No C++ runtime is vendored here. Where an Android artifact needs
`libc++_shared.so`, it comes from the NDK that linked it: the Kotlin AAR takes
it from `@androidndk`'s sysroot, and the Flutter plugin's Gradle build copies it
from the NDK. The Unity Android library links libc++ statically and ships none.

## Usage

These libraries are referenced by:
- symlinks in `bindings/flutter/android/src/main/jniLibs/{abi}/` — Flutter SDK
- the `//:ort_android_*` filegroups — the Bazel AAR
  (`bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar`) bundles them into
  its `jni/<abi>/` payload
- `tools/scripts/stage_unity_native.py` and `cargo xtask deploy-unity-native`,
  which stage them beside the Unity Android library

## Updating the Libraries

1. Download the new `com.microsoft.onnxruntime:onnxruntime-android` AAR from Maven Central
2. Extract `libonnxruntime.so` for each ABI (`arm64-v8a`, `x86_64`)
3. Replace the files in this directory
4. Update the symlinks in `bindings/flutter/` if paths change
5. Update this README with the new version number
6. On a version change, replace the [shared license and third-party notices](../../bindings/kotlin/src/main/assets/xybrid/onnxruntime/) and update the [upstream hashes](../../tools/scripts/tests/test_verify_zzz_android.py).
7. Test with `bazel build -c opt //bindings/kotlin:xybrid_kotlin_aar`
