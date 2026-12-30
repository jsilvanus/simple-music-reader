package fi.simplemusicreader.app.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import fi.simplemusicreader.app.model.LyricsMode
import fi.simplemusicreader.app.model.ScorePayload

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DiagnosticsSheet(
    score: ScorePayload?,
    pageCount: Int,
    cameraMode: Boolean,
    lyricsMode: LyricsMode,
    onToggleCameraMode: (Boolean) -> Unit,
    onSelectLyricsMode: (LyricsMode) -> Unit,
    onDismiss: () -> Unit,
) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 8.dp),
        ) {
            Text(
                text = "OMR Diagnostics & Options",
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.SemiBold,
            )

            Spacer(Modifier.height(12.dp))

            // Recognition tweaks
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Camera Dewarp / Lighting", style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "Enable perspective/illumination cleanup for photos",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = cameraMode,
                    onCheckedChange = onToggleCameraMode,
                )
            }

            Spacer(Modifier.height(10.dp))
            Text("Lyrics Extraction", style = MaterialTheme.typography.bodyMedium)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                LyricsMode.entries.forEach { mode ->
                    TextButton(
                        onClick = { onSelectLyricsMode(mode) },
                    ) {
                        Text(
                            text = if (lyricsMode == mode) "\u2713 ${mode.label}" else mode.label,
                            fontWeight = if (lyricsMode == mode) FontWeight.Bold else FontWeight.Normal,
                        )
                    }
                }
            }

            HorizontalDivider(modifier = Modifier.padding(vertical = 12.dp))

            if (score == null) {
                Text(
                    text = "No score recognized yet. Scan or import a sheet music page to view diagnostics.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                DiagnosticRow("Title", score.title)
                DiagnosticRow("Detected Notation", score.notation)
                DiagnosticRow("Pages", pageCount.toString())
                DiagnosticRow("Voices", score.voicesCount.toString())
                DiagnosticRow("Mapped Events", score.events.size.toString())

                score.diagnosticsSummary.forEach { (key, value) ->
                    DiagnosticRow(key, value)
                }

                Spacer(Modifier.height(12.dp))
                Text(
                    text = "Raw Diagnostics JSON",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary,
                )
                Spacer(Modifier.height(6.dp))
                Surface(
                    shape = MaterialTheme.shapes.small,
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = score.diagnosticsPretty,
                        style = MaterialTheme.typography.bodySmall.copy(fontFamily = FontFamily.Monospace),
                        modifier = Modifier.padding(12.dp),
                    )
                }
            }

            Spacer(Modifier.height(24.dp))
        }
    }
}

@Composable
private fun DiagnosticRow(label: String, value: String) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(
            text = value,
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.Medium,
        )
    }
}
