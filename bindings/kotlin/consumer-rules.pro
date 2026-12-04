# Keep rules for apps that shrink with R8 or ProGuard. The AAR ships this file
# as proguard.txt (consumerProguardFiles in build.gradle.kts, and the
# :aar_proguard entry of //bindings/kotlin:xybrid_kotlin_aar), so it applies to
# every consumer, React Native and Expo apps included.
#
# libxybrid_bolt.so reaches back into Java by name from its generated JNI glue
# (bazel/jni/jni_glue.c). Nothing in Java calls these members, so without the
# rules below R8 removes or renames them, JNI_OnLoad fails to resolve them and
# the library refuses to load (JNI_ERR, then NoSuchMethodError in
# ai.xybrid.Native.<clinit>). tools/scripts/verify_android_r8.py checks a
# minified consumer APK against the glue; it fails when a regenerated glue
# looks up a name these rules do not keep.

# The class JNI_OnLoad resolves, its JNI entry points (bound by symbol name,
# Java_ai_xybrid_Native_*) and the async continuation it calls back.
-keep class ai.xybrid.Native {
    native <methods>;
    static void boltffiFutureContinuationCallback(long, byte);
}

# Thrown from native code: FindClass plus its (byte[]) constructor.
-keep class ai.xybrid.BoltFfiErrorBufferException {
    <init>(byte[]);
}
