package ai.xybrid.example.settings

import android.content.Context
import android.util.AtomicFile
import android.util.Log
import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.util.Properties

/**
 * The Xybrid API key and trace endpoint this app runs with, read at run time.
 *
 * Nothing here is compiled into the APK: a key built into an app ships to
 * everyone who installs it. The values live in `xybrid.properties` in the
 * app's no-backup directory (private to the app, and left out of device
 * backups). The key card in the app writes it; on a debug build you can also
 * push it with `adb` (see the README). Blank values mean "unset": the app then
 * runs anonymously, with on-device inference and no trace export.
 */
data class XybridSettings(
    val apiKey: String? = null,
    val tracesEndpoint: String? = null,
) {
    /** Writes these settings, replacing the file atomically. */
    @Throws(IOException::class)
    fun save(context: Context) {
        val properties = Properties()
        apiKey?.let { properties.setProperty(API_KEY, it) }
        tracesEndpoint?.let { properties.setProperty(TRACES_ENDPOINT, it) }
        val file = AtomicFile(file(context))
        val stream = file.startWrite()
        try {
            properties.store(stream, "Xybrid example settings. Private to the app; never commit.")
            file.finishWrite(stream)
        } catch (e: IOException) {
            file.failWrite(stream)
            throw e
        }
    }

    companion object {
        const val FILE_NAME = "xybrid.properties"
        const val API_KEY = "xybrid.apiKey"
        const val TRACES_ENDPOINT = "xybrid.tracesEndpoint"

        private const val TAG = "XybridExample"

        /**
         * Reads the saved settings. A missing, unreadable or malformed file
         * reads as unset, so a bad hand-edited file never stops the app from
         * starting (the key card can then replace or remove it).
         */
        fun load(context: Context): XybridSettings {
            val properties = Properties()
            try {
                // openRead also recovers a save that was interrupted.
                AtomicFile(file(context)).openRead().use { properties.load(it) }
            } catch (e: FileNotFoundException) {
                return XybridSettings()
            } catch (e: IOException) {
                Log.w(TAG, "Could not read $FILE_NAME; running without a key", e)
                return XybridSettings()
            } catch (e: IllegalArgumentException) {
                // Properties.load rejects a malformed Unicode escape this way.
                Log.w(TAG, "$FILE_NAME is malformed; running without a key")
                return XybridSettings()
            }
            return XybridSettings(
                apiKey = nonBlank(properties.getProperty(API_KEY)),
                tracesEndpoint = nonBlank(properties.getProperty(TRACES_ENDPOINT)),
            )
        }

        /** Deletes the saved settings. */
        fun clear(context: Context) {
            AtomicFile(file(context)).delete()
        }

        /** Trims [value] and treats blank as unset. */
        fun nonBlank(value: String?): String? = value?.trim()?.takeIf { it.isNotEmpty() }

        private fun file(context: Context) = File(context.noBackupFilesDir, FILE_NAME)
    }
}

/** The key as the app shows it: only its last four characters. */
fun maskKey(key: String): String =
    if (key.length <= 8) "••••" else "••••${key.takeLast(4)}"
