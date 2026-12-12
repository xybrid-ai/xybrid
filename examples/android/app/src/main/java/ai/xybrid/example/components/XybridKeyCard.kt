package ai.xybrid.example.components

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.unit.dp
import ai.xybrid.example.settings.XybridSettings
import ai.xybrid.example.settings.maskKey

/**
 * Optional Xybrid API key and trace endpoint, entered at run time.
 *
 * The SDK reads its configuration once per process, so saving or clearing
 * restarts the app ([onSave] / [onClear] do the saving and the restart).
 */
@Composable
fun XybridKeyCard(
    current: XybridSettings,
    onSave: (XybridSettings) -> Unit,
    onClear: () -> Unit,
) {
    var editing by remember { mutableStateOf(false) }
    var apiKey by remember { mutableStateOf("") }
    var tracesEndpoint by remember { mutableStateOf(current.tracesEndpoint ?: "") }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = "Xybrid API key (optional)",
                style = MaterialTheme.typography.titleMedium
            )
            Text(
                text = current.apiKey?.let { "Key ${maskKey(it)} is set. The app starts trace export with it." }
                    ?: "No key: on-device inference only, no trace export.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            current.tracesEndpoint?.let {
                Text(
                    text = "Traces go to $it",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }

            if (editing) {
                // A blank key field keeps the saved key, so the endpoint can
                // change on its own. The endpoint is only used with a key.
                val newKey = XybridSettings.nonBlank(apiKey) ?: current.apiKey
                OutlinedTextField(
                    value = apiKey,
                    onValueChange = { apiKey = it },
                    label = {
                        Text(if (current.apiKey == null) "API key (sk_...)" else "New API key (blank keeps the current one)")
                    },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                    modifier = Modifier.fillMaxWidth()
                )
                OutlinedTextField(
                    value = tracesEndpoint,
                    onValueChange = { tracesEndpoint = it },
                    label = { Text("Trace endpoint (optional, full URL)") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                    modifier = Modifier.fillMaxWidth()
                )
                Text(
                    text = "Stored on this device only. Saving restarts the app.",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = {
                            onSave(
                                XybridSettings(
                                    apiKey = newKey,
                                    tracesEndpoint = XybridSettings.nonBlank(tracesEndpoint),
                                )
                            )
                        },
                        enabled = newKey != null
                    ) {
                        Text("Save & restart")
                    }
                    OutlinedButton(onClick = {
                        // Drop the draft, so a later save can't apply a
                        // key that was canceled here.
                        apiKey = ""
                        tracesEndpoint = current.tracesEndpoint ?: ""
                        editing = false
                    }) {
                        Text("Cancel")
                    }
                }
            } else {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { editing = true }) {
                        Text(if (current.apiKey == null) "Set key" else "Change key")
                    }
                    if (current.apiKey != null) {
                        TextButton(onClick = onClear) {
                            Text("Remove key & restart")
                        }
                    }
                }
            }
        }
    }
}
