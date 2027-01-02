package fi.simplemusicreader.app.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.BugReport
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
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
import fi.simplemusicreader.app.BuildConfig
import fi.simplemusicreader.app.model.LyricsMode
import fi.simplemusicreader.app.model.ScorePayload

private data class LicenseEntry(
    val name: String,
    val license: String,
    val role: String,
)

private val OPEN_SOURCE_LICENSES = listOf(
    LicenseEntry("Verovio", "LGPL-3.0", "5-line music engraving"),
    LicenseEntry("Exsurge", "MIT", "Gregorian chant square notation"),
    LicenseEntry("SpessaSynth", "Apache-2.0", "Offline SF3 MIDI synthesizer"),
    LicenseEntry("FluidR3_v3.1", "MIT", "Bundled SoundFont presets"),
    LicenseEntry("Chaquopy", "MIT", "On-device Python runtime"),
    LicenseEntry("OpenCV", "Apache-2.0", "Image & OMR vision pipeline"),
    LicenseEntry("NumPy & Pillow", "BSD / HPND", "Array & image utilities"),
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DiagnosticsSheet(
    score: ScorePayload?,
    pageCount: Int,
    cameraMode: Boolean,
    lyricsMode: LyricsMode,
    shakeToReport: Boolean,
    canRerun: Boolean,
    onToggleCameraMode: (Boolean) -> Unit,
    onSelectLyricsMode: (LyricsMode) -> Unit,
    onToggleShakeToReport: (Boolean) -> Unit,
    onOpenProblemReport: () -> Unit,
    onRerunRecognition: () -> Unit,
    onDismiss: () -> Unit,
) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp, vertical = 8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Diagnostics & Options",
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = "Simur ${BuildConfig.VERSION_NAME}",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }

                if (canRerun) {
                    FilledTonalButton(
                        onClick = {
                            onRerunRecognition()
                            onDismiss()
                        },
                    ) {
                        Icon(Icons.Rounded.Refresh, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = "Rescan",
                            maxLines = 1,
                            softWrap = false,
                        )
                    }
                }
            }

            Spacer(Modifier.height(14.dp))

            // Recognition options
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Camera Dewarp / Lighting", style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "Perspective & illumination cleanup for phone photos",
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

            Spacer(Modifier.height(6.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text("Shake to Report Problem", style = MaterialTheme.typography.bodyMedium)
                    Text(
                        "Shake phone to highlight a problem area and copy a report",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = shakeToReport,
                    onCheckedChange = onToggleShakeToReport,
                )
            }

            Spacer(Modifier.height(8.dp))
            OutlinedButton(
                onClick = {
                    onDismiss()
                    onOpenProblemReport()
                },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Icon(Icons.Rounded.BugReport, contentDescription = null)
                Spacer(Modifier.width(8.dp))
                Text("Report a Problem")
            }

            HorizontalDivider(modifier = Modifier.padding(vertical = 12.dp))

            if (score == null) {
                Text(
                    text = "No score currently open. Scan or import sheet music from Home to inspect OMR diagnostics.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            } else {
                DiagnosticRow("Title", score.title)
                DiagnosticRow("Detected Notation", score.notation)
                DiagnosticRow("Pages", pageCount.toString())
                DiagnosticRow("Voices", score.voicesCount.toString())
                DiagnosticRow("Mapped Events", score.events.size.toString())

                if (score.diagnosticsSummary.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = "OMR Notices (${score.diagnosticsSummary.size})",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.tertiary,
                    )
                    Spacer(Modifier.height(4.dp))
                    score.diagnosticsSummary.forEach { (key, value) ->
                        DiagnosticNoticeCard(title = key, message = value)
                    }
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

            HorizontalDivider(modifier = Modifier.padding(vertical = 16.dp))

            Text(
                text = "About & Open-Source Licenses",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = "Simur runs 100% offline using these open-source libraries:",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(8.dp))

            OPEN_SOURCE_LICENSES.forEach { entry ->
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(vertical = 3.dp),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = entry.name,
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = entry.role,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = MaterialTheme.colorScheme.primaryContainer,
                    ) {
                        Text(
                            text = entry.license,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                        )
                    }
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

@Composable
private fun DiagnosticNoticeCard(title: String, message: String) {
    Surface(
        shape = RoundedCornerShape(8.dp),
        color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.65f),
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 3.dp),
    ) {
        Column(modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp)) {
            Text(
                text = title,
                style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.SemiBold,
                color = MaterialTheme.colorScheme.tertiary,
            )
            if (message.isNotBlank()) {
                Spacer(Modifier.height(2.dp))
                Text(
                    text = message,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }
        }
    }
}
