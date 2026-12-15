package ai.xybrid.smoke

import ai.xybrid.Envelope
import ai.xybrid.ModelLoader
import ai.xybrid.run
import ai.xybrid.runAsync
import ai.xybrid.text
import ai.xybrid.version

/**
 * Compile-time proof the AAR's classes resolve from a consumer: references to
 * the public surface force kotlinc + d8 to load them from classes.jar.
 */
object Smoke {
    val entrypoints = listOf(
        ai.xybrid.Xybrid::class,
        ai.xybrid.Envelope::class,
        ai.xybrid.XybridEnvelope::class,
    )

    /**
     * What an app calls, so the minified release build shrinks the SDK the way
     * R8 does in a real app (proguard-rules.pro keeps this as the app's entry
     * point). Nothing runs it: tools/scripts/verify_android_r8.py checks that
     * the APK still holds every name libxybrid_bolt.so resolves through JNI.
     */
    fun generate(modelPath: String, prompt: String): String =
        ModelLoader.fromModelFile(modelPath).loadBlocking().use { model ->
            "${version()}: ${model.run(Envelope.text(prompt)).text}"
        }

    /** The coroutine path, which reaches the SDK's async plumbing. */
    suspend fun generateAsync(modelPath: String, prompt: String): String =
        ModelLoader.fromModelFile(modelPath).load().use { model ->
            model.runAsync(Envelope.text(prompt)).text.orEmpty()
        }
}
