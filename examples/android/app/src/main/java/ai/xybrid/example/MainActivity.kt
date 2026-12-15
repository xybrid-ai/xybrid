package ai.xybrid.example

import ai.xybrid.Xybrid
import ai.xybrid.XybridError
import ai.xybrid.displayMessage
import ai.xybrid.service
import ai.xybrid.start
import ai.xybrid.tracesEndpoint
import android.content.ComponentName
import android.content.Intent
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.ui.Modifier
import ai.xybrid.example.settings.XybridSettings
import ai.xybrid.example.ui.theme.XybridExampleTheme
import java.io.IOException

/**
 * Main Activity for the Xybrid SDK Example App.
 *
 * This app demonstrates how to integrate the Xybrid SDK for:
 * - SDK initialization
 * - Model loading from registry
 * - Running TTS (Text-to-Speech) inference
 * - Proper error handling patterns
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // The key and trace endpoint are read at run time from the app's
        // private storage, where the key card (or `adb`, see README) puts
        // them. Nothing is compiled into the APK. No key means anonymous,
        // local-only init.
        val settings = XybridSettings.load(this)
        val apiKey = settings.apiKey
        Xybrid.init(this, apiKey = apiKey)

        // The API key alone exports nothing: opt in to dashboard traces.
        if (apiKey != null) {
            val observability = Xybrid.Observability.xybrid(apiKey)
                .service("XybridExample", version = BuildConfig.VERSION_NAME)
            settings.tracesEndpoint?.let { observability.tracesEndpoint(it) }
            try {
                observability.start()
            } catch (e: XybridError) {
                Log.w("XybridExample", "Observability disabled: ${e.displayMessage}")
            }
        }
        setContent {
            XybridExampleTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    XybridExampleApp(
                        settings = settings,
                        onSaveSettings = { saveAndRestart { it.save(this) } },
                        onClearSettings = { saveAndRestart { XybridSettings.clear(this) } },
                    )
                }
            }
        }
    }

    /**
     * Applies a settings change, then restarts the app: `Xybrid.init` reads
     * its configuration once per process, so a new key needs a new process.
     */
    private fun saveAndRestart(change: () -> Unit) {
        try {
            change()
        } catch (e: IOException) {
            Toast.makeText(this, "Could not save the key: ${e.message}", Toast.LENGTH_LONG).show()
            return
        }
        startActivity(Intent.makeRestartActivityTask(ComponentName(this, MainActivity::class.java)))
        Runtime.getRuntime().exit(0)
    }
}
