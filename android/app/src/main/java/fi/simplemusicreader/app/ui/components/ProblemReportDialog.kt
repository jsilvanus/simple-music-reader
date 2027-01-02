package fi.simplemusicreader.app.ui.components

import android.graphics.Bitmap
import android.os.Build
import android.util.Base64
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.rounded.BugReport
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.Crop
import androidx.compose.material.icons.rounded.SelectAll
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import fi.simplemusicreader.app.BuildConfig
import fi.simplemusicreader.app.model.LyricsMode
import fi.simplemusicreader.app.model.RecognitionPreset
import fi.simplemusicreader.app.model.ScorePayload
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

private enum class ReportStep {
    SELECT_REGION,
    COMPOSE_REPORT,
}

private data class NormalizedCrop(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val isFullPage: Boolean = false,
)

private val ISSUE_CATEGORIES = listOf(
    "Wrong pitch",
    "Wrong rhythm",
    "Missing slur",
    "Lyrics",
    "Chords",
    "Repeats",
    "UI",
)

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ProblemReportDialog(
    sourceBitmap: Bitmap?,
    overlayBitmap: Bitmap?,
    pageIndex: Int,
    score: ScorePayload?,
    preset: RecognitionPreset,
    cameraMode: Boolean,
    lyricsMode: LyricsMode,
    onCopyReport: (reportJson: String, summaryLabel: String) -> Unit,
    onDismiss: () -> Unit,
) {
    var step by remember(sourceBitmap) {
        mutableStateOf(if (sourceBitmap != null) ReportStep.SELECT_REGION else ReportStep.COMPOSE_REPORT)
    }
    var showOverlayInPicker by remember { mutableStateOf(false) }
    var selectedCrop by remember { mutableStateOf<NormalizedCrop?>(null) }
    var croppedPreview by remember { mutableStateOf<Bitmap?>(null) }

    var selectedCategories by remember { mutableStateOf(setOf<String>()) }
    var noteText by remember { mutableStateOf("") }
    var includeImage by remember { mutableStateOf(true) }

    DisposableEffect(Unit) {
        onDispose {
            croppedPreview?.let { bmp ->
                if (bmp !== sourceBitmap && !bmp.isRecycled) bmp.recycle()
            }
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false),
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth(0.95f)
                .heightIn(max = 720.dp),
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.surface,
            tonalElevation = 6.dp,
        ) {
            when (step) {
                ReportStep.SELECT_REGION -> {
                    val activeBitmap = if (showOverlayInPicker && overlayBitmap != null) {
                        overlayBitmap
                    } else {
                        sourceBitmap
                    }
                    RegionSelectionContent(
                        displayBitmap = activeBitmap,
                        hasOverlay = overlayBitmap != null,
                        showOverlay = showOverlayInPicker,
                        onToggleOverlay = { showOverlayInPicker = it },
                        crop = selectedCrop,
                        onCropChanged = { selectedCrop = it },
                        onSelectAll = {
                            selectedCrop = NormalizedCrop(0f, 0f, 1f, 1f, isFullPage = true)
                        },
                        onClear = { selectedCrop = null },
                        onCancel = onDismiss,
                        onNext = {
                            val crop = selectedCrop ?: NormalizedCrop(0f, 0f, 1f, 1f, isFullPage = true)
                            selectedCrop = crop
                            croppedPreview?.let { prev ->
                                if (prev !== sourceBitmap && !prev.isRecycled) prev.recycle()
                            }
                            croppedPreview = sourceBitmap?.let { cropBitmap(it, crop) }
                            step = ReportStep.COMPOSE_REPORT
                        },
                    )
                }

                ReportStep.COMPOSE_REPORT -> {
                    ComposeReportContent(
                        previewBitmap = croppedPreview,
                        crop = selectedCrop,
                        sourceBitmap = sourceBitmap,
                        pageIndex = pageIndex,
                        selectedCategories = selectedCategories,
                        onToggleCategory = { cat ->
                            selectedCategories = if (cat in selectedCategories) {
                                selectedCategories - cat
                            } else {
                                selectedCategories + cat
                            }
                        },
                        noteText = noteText,
                        onNoteChange = { noteText = it },
                        includeImage = includeImage,
                        onToggleIncludeImage = { includeImage = it },
                        canChangeRegion = sourceBitmap != null,
                        onBackToRegion = { step = ReportStep.SELECT_REGION },
                        onCopy = {
                            val reportJson = buildProblemReportJson(
                                score = score,
                                preset = preset,
                                cameraMode = cameraMode,
                                lyricsMode = lyricsMode,
                                pageIndex = pageIndex,
                                sourceBitmap = sourceBitmap,
                                croppedBitmap = croppedPreview,
                                crop = selectedCrop,
                                categories = selectedCategories.toList(),
                                note = noteText.trim(),
                                includeImage = includeImage,
                            )
                            val kb = (reportJson.toByteArray(Charsets.UTF_8).size / 1024).coerceAtLeast(1)
                            onCopyReport(reportJson, "Problem report copied (${kb} KB)")
                            onDismiss()
                        },
                        onDismiss = onDismiss,
                    )
                }
            }
        }
    }
}

@Composable
private fun RegionSelectionContent(
    displayBitmap: Bitmap?,
    hasOverlay: Boolean,
    showOverlay: Boolean,
    onToggleOverlay: (Boolean) -> Unit,
    crop: NormalizedCrop?,
    onCropChanged: (NormalizedCrop) -> Unit,
    onSelectAll: () -> Unit,
    onClear: () -> Unit,
    onCancel: () -> Unit,
    onNext: () -> Unit,
) {
    var boxSize by remember { mutableStateOf(IntSize.Zero) }
    var dragStart by remember { mutableStateOf<Offset?>(null) }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(16.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f),
            ) {
                Icon(
                    imageVector = Icons.Rounded.Crop,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                )
                Spacer(Modifier.width(8.dp))
                Column {
                    Text(
                        text = "Highlight Problem Area",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = "Drag a rectangle over the notes, or tap Select All",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            if (hasOverlay) {
                TextButton(onClick = { onToggleOverlay(!showOverlay) }) {
                    Text(if (showOverlay) "Orig" else "OMR")
                }
            }
            IconButton(onClick = onCancel) {
                Icon(Icons.Rounded.Close, contentDescription = "Close")
            }
        }

        Spacer(Modifier.height(10.dp))

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(380.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.6f))
                .clipToBounds()
                .onSizeChanged { boxSize = it }
                .pointerInput(displayBitmap, boxSize) {
                    if (displayBitmap == null || boxSize.width <= 0 || boxSize.height <= 0) return@pointerInput
                    detectDragGestures(
                        onDragStart = { startOffset ->
                            dragStart = startOffset
                            toNormalizedCrop(startOffset, startOffset, displayBitmap, boxSize)?.let {
                                onCropChanged(it)
                            }
                        },
                        onDrag = { change, _ ->
                            change.consume()
                            val start = dragStart ?: return@detectDragGestures
                            toNormalizedCrop(start, change.position, displayBitmap, boxSize)?.let {
                                onCropChanged(it)
                            }
                        },
                        onDragEnd = { dragStart = null },
                        onDragCancel = { dragStart = null },
                    )
                },
            contentAlignment = Alignment.Center,
        ) {
            if (displayBitmap != null) {
                val imgBmp = remember(displayBitmap) { displayBitmap.asImageBitmap() }
                Image(
                    bitmap = imgBmp,
                    contentDescription = "Score page for problem selection",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize(),
                )

                if (crop != null) {
                    Canvas(modifier = Modifier.fillMaxSize()) {
                        val fit = computeFitBounds(
                            imgW = displayBitmap.width.toFloat(),
                            imgH = displayBitmap.height.toFloat(),
                            boxW = size.width,
                            boxH = size.height,
                        )
                        val left = fit.originX + crop.left * fit.drawnW
                        val top = fit.originY + crop.top * fit.drawnH
                        val rectW = ((crop.right - crop.left) * fit.drawnW).coerceAtLeast(8f)
                        val rectH = ((crop.bottom - crop.top) * fit.drawnH).coerceAtLeast(8f)

                        drawRoundRect(
                            color = Color(0x3810B981),
                            topLeft = Offset(left, top),
                            size = Size(rectW, rectH),
                            cornerRadius = CornerRadius(6.dp.toPx(), 6.dp.toPx()),
                        )
                        drawRoundRect(
                            color = Color(0xFF059669),
                            topLeft = Offset(left, top),
                            size = Size(rectW, rectH),
                            cornerRadius = CornerRadius(6.dp.toPx(), 6.dp.toPx()),
                            style = Stroke(width = 2.5.dp.toPx()),
                        )
                    }
                }
            }
        }

        Spacer(Modifier.height(12.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                FilledTonalButton(onClick = onSelectAll) {
                    Icon(
                        imageVector = Icons.Rounded.SelectAll,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp),
                    )
                    Spacer(Modifier.width(4.dp))
                    Text("Select All", maxLines = 1, softWrap = false)
                }
                if (crop != null) {
                    TextButton(onClick = onClear) {
                        Text("Clear")
                    }
                }
            }

            Button(
                onClick = onNext,
                enabled = crop != null,
            ) {
                Text("Next")
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ComposeReportContent(
    previewBitmap: Bitmap?,
    crop: NormalizedCrop?,
    sourceBitmap: Bitmap?,
    pageIndex: Int,
    selectedCategories: Set<String>,
    onToggleCategory: (String) -> Unit,
    noteText: String,
    onNoteChange: (String) -> Unit,
    includeImage: Boolean,
    onToggleIncludeImage: (Boolean) -> Unit,
    canChangeRegion: Boolean,
    onBackToRegion: () -> Unit,
    onCopy: () -> Unit,
    onDismiss: () -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f),
            ) {
                Icon(
                    imageVector = Icons.Rounded.BugReport,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                )
                Spacer(Modifier.width(8.dp))
                Column {
                    Text(
                        text = "Report a Problem",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = "Simur ${BuildConfig.VERSION_NAME}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
            }
            IconButton(onClick = onDismiss) {
                Icon(Icons.Rounded.Close, contentDescription = "Close")
            }
        }

        if (previewBitmap != null && crop != null && sourceBitmap != null) {
            Spacer(Modifier.height(10.dp))
            Surface(
                shape = RoundedCornerShape(12.dp),
                color = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
                border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.35f)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(modifier = Modifier.padding(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        val areaLabel = if (crop.isFullPage) {
                            "Page ${pageIndex + 1} \u2022 Full page"
                        } else {
                            val px = cropToPixels(crop, sourceBitmap.width, sourceBitmap.height)
                            "Page ${pageIndex + 1} \u2022 ${px[2] - px[0]}\u00D7${px[3] - px[1]} px"
                        }
                        Text(
                            text = areaLabel,
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (canChangeRegion) {
                            TextButton(onClick = onBackToRegion) {
                                Text("Change Area")
                            }
                        }
                    }
                    val imgBmp = remember(previewBitmap) { previewBitmap.asImageBitmap() }
                    Image(
                        bitmap = imgBmp,
                        contentDescription = "Selected problem area",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier
                            .fillMaxWidth()
                            .heightIn(min = 72.dp, max = 140.dp)
                            .clip(RoundedCornerShape(8.dp))
                            .background(Color.White),
                    )
                }
            }
        }

        Spacer(Modifier.height(12.dp))
        Text(
            text = "What went wrong?",
            style = MaterialTheme.typography.labelLarge,
        )
        Spacer(Modifier.height(6.dp))
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            ISSUE_CATEGORIES.forEach { cat ->
                FilterChip(
                    selected = cat in selectedCategories,
                    onClick = { onToggleCategory(cat) },
                    label = { Text(cat, style = MaterialTheme.typography.labelSmall) },
                )
            }
        }

        Spacer(Modifier.height(8.dp))
        OutlinedTextField(
            value = noteText,
            onValueChange = onNoteChange,
            label = { Text("Details (optional)") },
            placeholder = { Text("e.g. Slur missing on bar 4, wrong pitch on A4...") },
            minLines = 2,
            maxLines = 4,
            modifier = Modifier.fillMaxWidth(),
        )

        if (previewBitmap != null) {
            Spacer(Modifier.height(8.dp))
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Include cropped image (Base64)",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Text(
                        text = "Embeds a compact JPEG data URI in the report",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Switch(
                    checked = includeImage,
                    onCheckedChange = onToggleIncludeImage,
                )
            }
        }

        HorizontalDivider(modifier = Modifier.padding(vertical = 12.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Button(
                onClick = onCopy,
                modifier = Modifier.weight(1f),
            ) {
                Icon(
                    imageVector = Icons.Rounded.ContentCopy,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp),
                )
                Spacer(Modifier.width(6.dp))
                Text("Copy Report", maxLines = 1, softWrap = false)
            }

            OutlinedButton(
                onClick = {},
                enabled = false,
                modifier = Modifier.weight(1f),
            ) {
                Icon(
                    imageVector = Icons.AutoMirrored.Rounded.Send,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp),
                )
                Spacer(Modifier.width(6.dp))
                Text("Send Report", maxLines = 1, softWrap = false)
            }
        }
        Spacer(Modifier.height(4.dp))
        Text(
            text = "Direct report sending (webhook / email) will be enabled in a later update.",
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

private data class FitBounds(
    val originX: Float,
    val originY: Float,
    val drawnW: Float,
    val drawnH: Float,
)

private fun computeFitBounds(imgW: Float, imgH: Float, boxW: Float, boxH: Float): FitBounds {
    val safeImgW = imgW.coerceAtLeast(1f)
    val safeImgH = imgH.coerceAtLeast(1f)
    val scale = min(boxW / safeImgW, boxH / safeImgH)
    val drawnW = safeImgW * scale
    val drawnH = safeImgH * scale
    return FitBounds(
        originX = (boxW - drawnW) / 2f,
        originY = (boxH - drawnH) / 2f,
        drawnW = drawnW,
        drawnH = drawnH,
    )
}

private fun toNormalizedCrop(
    a: Offset,
    b: Offset,
    bitmap: Bitmap,
    boxSize: IntSize,
): NormalizedCrop? {
    val fit = computeFitBounds(
        imgW = bitmap.width.toFloat(),
        imgH = bitmap.height.toFloat(),
        boxW = boxSize.width.toFloat(),
        boxH = boxSize.height.toFloat(),
    )
    if (fit.drawnW <= 1f || fit.drawnH <= 1f) return null
    val nx0 = ((min(a.x, b.x) - fit.originX) / fit.drawnW).coerceIn(0f, 1f)
    val ny0 = ((min(a.y, b.y) - fit.originY) / fit.drawnH).coerceIn(0f, 1f)
    val nx1 = ((max(a.x, b.x) - fit.originX) / fit.drawnW).coerceIn(0f, 1f)
    val ny1 = ((max(a.y, b.y) - fit.originY) / fit.drawnH).coerceIn(0f, 1f)
    return NormalizedCrop(
        left = nx0,
        top = ny0,
        right = max(nx1, (nx0 + 0.02f).coerceAtMost(1f)),
        bottom = max(ny1, (ny0 + 0.02f).coerceAtMost(1f)),
        isFullPage = false,
    )
}

private fun cropToPixels(crop: NormalizedCrop, width: Int, height: Int): IntArray {
    val x0 = (crop.left * width).roundToInt().coerceIn(0, max(0, width - 1))
    val y0 = (crop.top * height).roundToInt().coerceIn(0, max(0, height - 1))
    val x1 = (crop.right * width).roundToInt().coerceIn(x0 + 1, max(x0 + 1, width))
    val y1 = (crop.bottom * height).roundToInt().coerceIn(y0 + 1, max(y0 + 1, height))
    return intArrayOf(x0, y0, x1, y1)
}

private fun cropBitmap(source: Bitmap, crop: NormalizedCrop): Bitmap {
    if (crop.isFullPage) return source
    val px = cropToPixels(crop, source.width, source.height)
    val w = (px[2] - px[0]).coerceAtLeast(1)
    val h = (px[3] - px[1]).coerceAtLeast(1)
    return Bitmap.createBitmap(source, px[0], px[1], w, h)
}

private fun encodeCompactJpegBase64(bitmap: Bitmap, maxEdgePx: Int = 1024, maxBytes: Int = 140_000): String {
    var working = bitmap
    var ownsWorking = false
    val longEdge = max(bitmap.width, bitmap.height)
    if (longEdge > maxEdgePx) {
        val ratio = maxEdgePx.toFloat() / longEdge.toFloat()
        val w = (bitmap.width * ratio).roundToInt().coerceAtLeast(1)
        val h = (bitmap.height * ratio).roundToInt().coerceAtLeast(1)
        working = Bitmap.createScaledBitmap(bitmap, w, h, true)
        ownsWorking = true
    }
    try {
        var quality = 82
        var bytes = ByteArray(0)
        while (quality >= 40) {
            val out = ByteArrayOutputStream()
            working.compress(Bitmap.CompressFormat.JPEG, quality, out)
            bytes = out.toByteArray()
            if (bytes.size <= maxBytes) break
            quality -= 14
        }
        return Base64.encodeToString(bytes, Base64.NO_WRAP)
    } finally {
        if (ownsWorking && !working.isRecycled) {
            working.recycle()
        }
    }
}

private fun buildProblemReportJson(
    score: ScorePayload?,
    preset: RecognitionPreset,
    cameraMode: Boolean,
    lyricsMode: LyricsMode,
    pageIndex: Int,
    sourceBitmap: Bitmap?,
    croppedBitmap: Bitmap?,
    crop: NormalizedCrop?,
    categories: List<String>,
    note: String,
    includeImage: Boolean,
): String {
    val isoFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
        timeZone = TimeZone.getTimeZone("UTC")
    }
    val root = JSONObject().apply {
        put("schema", "simur.problem_report.v1")
        put("app_version", BuildConfig.VERSION_NAME)
        put("app_version_code", BuildConfig.VERSION_CODE)
        put("device", "${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE})")
        put("created_at", isoFmt.format(Date()))
        put("categories", JSONArray(categories))
        put("note", note)
    }

    val scoreObj = JSONObject().apply {
        put("preset", preset.name)
        put("camera_mode", cameraMode)
        put("lyrics_mode", lyricsMode.wireValue)
        put("page_index", pageIndex)
        if (sourceBitmap != null && crop != null) {
            put("page_size_px", JSONArray(listOf(sourceBitmap.width, sourceBitmap.height)))
            put("select_all", crop.isFullPage)
            val px = cropToPixels(crop, sourceBitmap.width, sourceBitmap.height)
            put("crop_px", JSONArray(px.toList()))
        }
        if (score != null) {
            put("title", score.title)
            put("notation", score.notation)
            put("voices", score.voicesCount)
            put("events_count", score.events.size)
            put("abc", score.abc.take(4000))
            if (score.notation.equals("chant", ignoreCase = true) && score.gabc.isNotBlank()) {
                put("gabc", score.gabc.take(4000))
            }
            val diagArr = JSONArray()
            for ((k, v) in score.diagnosticsSummary) {
                diagArr.put("$k: $v")
            }
            put("diagnostics", diagArr)
        }
    }
    root.put("score", scoreObj)

    if (includeImage && croppedBitmap != null) {
        val b64 = encodeCompactJpegBase64(croppedBitmap)
        root.put("image_mime", "image/jpeg")
        root.put("image_data_uri", "data:image/jpeg;base64,$b64")
    }

    return root.toString(2)
}
