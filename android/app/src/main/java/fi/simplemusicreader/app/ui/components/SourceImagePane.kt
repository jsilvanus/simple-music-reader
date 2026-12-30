package fi.simplemusicreader.app.ui.components

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ChevronLeft
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.ZoomOutMap
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.unit.dp
import fi.simplemusicreader.app.model.NoteBbox
import fi.simplemusicreader.app.model.PageDimensions
import kotlin.math.min

@Composable
fun SourceImagePane(
    sourceBitmaps: List<Bitmap>,
    overlayBitmaps: List<Bitmap?>,
    pageDimensions: List<PageDimensions>,
    currentPageIndex: Int,
    showOverlay: Boolean,
    highlightedBbox: NoteBbox?,
    onSelectPage: (Int) -> Unit,
    onToggleOverlay: (Boolean) -> Unit,
    modifier: Modifier = Modifier,
) {
    val pageCount = sourceBitmaps.size
    val safeIndex = currentPageIndex.coerceIn(0, maxOf(0, pageCount - 1))
    val originalBitmap = sourceBitmaps.getOrNull(safeIndex)
    val overlayBitmap = overlayBitmaps.getOrNull(safeIndex)
    val displayBitmap = if (showOverlay && overlayBitmap != null) overlayBitmap else originalBitmap

    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }

    LaunchedEffect(safeIndex, pageCount) {
        scale = 1f
        offset = Offset.Zero
    }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f)),
    ) {
        // Controls strip
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 8.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            SingleChoiceSegmentedButtonRow {
                SegmentedButton(
                    selected = !showOverlay,
                    onClick = { onToggleOverlay(false) },
                    shape = SegmentedButtonDefaults.itemShape(index = 0, count = 2),
                ) {
                    Text("Original", style = MaterialTheme.typography.labelMedium)
                }
                SegmentedButton(
                    selected = showOverlay,
                    onClick = { onToggleOverlay(true) },
                    enabled = overlayBitmap != null,
                    shape = SegmentedButtonDefaults.itemShape(index = 1, count = 2),
                ) {
                    Text("OMR Overlay", style = MaterialTheme.typography.labelMedium)
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically) {
                if (scale > 1.05f) {
                    FilledTonalButton(
                        onClick = {
                            scale = 1f
                            offset = Offset.Zero
                        },
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                        modifier = Modifier.height(30.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.ZoomOutMap,
                            contentDescription = "Reset zoom",
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(Modifier.width(4.dp))
                        Text("1x", style = MaterialTheme.typography.labelSmall)
                    }
                    Spacer(Modifier.width(4.dp))
                }

                if (pageCount > 1) {
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.surface,
                        tonalElevation = 1.dp,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.padding(horizontal = 2.dp),
                        ) {
                            IconButton(
                                onClick = { onSelectPage(safeIndex - 1) },
                                enabled = safeIndex > 0,
                                modifier = Modifier.size(30.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.ChevronLeft,
                                    contentDescription = "Previous page",
                                )
                            }
                            Text(
                                text = "${safeIndex + 1} / $pageCount",
                                style = MaterialTheme.typography.labelMedium,
                            )
                            IconButton(
                                onClick = { onSelectPage(safeIndex + 1) },
                                enabled = safeIndex < pageCount - 1,
                                modifier = Modifier.size(30.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.ChevronRight,
                                    contentDescription = "Next page",
                                )
                            }
                        }
                    }
                }
            }
        }

        // Zoomable / pannable page + bbox highlight overlay
        Box(
            modifier = Modifier
                .fillMaxSize()
                .clipToBounds()
                .pointerInput(safeIndex) {
                    detectTapGestures(
                        onDoubleTap = {
                            if (scale > 1.1f) {
                                scale = 1f
                                offset = Offset.Zero
                            } else {
                                scale = 2.25f
                            }
                        },
                    )
                }
                .pointerInput(safeIndex) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        val nextScale = (scale * zoom).coerceIn(1f, 5f)
                        scale = nextScale
                        offset = if (nextScale <= 1.01f) {
                            Offset.Zero
                        } else {
                            val maxPanX = (size.width * (nextScale - 1f)) / 2f
                            val maxPanY = (size.height * (nextScale - 1f)) / 2f
                            Offset(
                                x = (offset.x + pan.x).coerceIn(-maxPanX, maxPanX),
                                y = (offset.y + pan.y).coerceIn(-maxPanY, maxPanY),
                            )
                        }
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            if (displayBitmap != null) {
                val imageBitmap = remember(displayBitmap) { displayBitmap.asImageBitmap() }
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .graphicsLayer {
                            scaleX = scale
                            scaleY = scale
                            translationX = offset.x
                            translationY = offset.y
                        },
                ) {
                    Image(
                        bitmap = imageBitmap,
                        contentDescription = if (showOverlay) "OMR Overlay Page ${safeIndex + 1}" else "Original Page ${safeIndex + 1}",
                        contentScale = ContentScale.Fit,
                        modifier = Modifier.fillMaxSize(),
                    )

                    if (highlightedBbox != null && highlightedBbox.page == safeIndex) {
                        val refDims = pageDimensions.getOrNull(safeIndex)
                        val coordW = refDims?.widthPx?.toFloat()
                            ?: overlayBitmap?.width?.toFloat()
                            ?: displayBitmap.width.toFloat()
                        val coordH = refDims?.heightPx?.toFloat()
                            ?: overlayBitmap?.height?.toFloat()
                            ?: displayBitmap.height.toFloat()
                        val imgW = displayBitmap.width.toFloat()
                        val imgH = displayBitmap.height.toFloat()
                        Canvas(modifier = Modifier.fillMaxSize()) {
                            if (imgW > 0f && imgH > 0f && coordW > 0f && coordH > 0f && size.width > 0f && size.height > 0f) {
                                val fitScale = min(size.width / imgW, size.height / imgH)
                                val drawnW = imgW * fitScale
                                val drawnH = imgH * fitScale
                                val originX = (size.width - drawnW) / 2f
                                val originY = (size.height - drawnH) / 2f
                                val scaleX = drawnW / coordW
                                val scaleY = drawnH / coordH

                                val pad = 5.dp.toPx()
                                val left = originX + highlightedBbox.x0 * scaleX - pad
                                val top = originY + highlightedBbox.y0 * scaleY - pad
                                val rectW = ((highlightedBbox.x1 - highlightedBbox.x0) * scaleX + pad * 2f)
                                    .coerceAtLeast(12.dp.toPx())
                                val rectH = ((highlightedBbox.y1 - highlightedBbox.y0) * scaleY + pad * 2f)
                                    .coerceAtLeast(12.dp.toPx())

                                drawRoundRect(
                                    color = Color(0x4DF59E0B),
                                    topLeft = Offset(left, top),
                                    size = Size(rectW, rectH),
                                    cornerRadius = CornerRadius(4.dp.toPx(), 4.dp.toPx()),
                                )
                                drawRoundRect(
                                    color = Color(0xFFF59E0B),
                                    topLeft = Offset(left, top),
                                    size = Size(rectW, rectH),
                                    cornerRadius = CornerRadius(4.dp.toPx(), 4.dp.toPx()),
                                    style = Stroke(width = 2.5.dp.toPx()),
                                )
                            }
                        }
                    }
                }
            } else {
                Text(
                    text = "No page loaded",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}
