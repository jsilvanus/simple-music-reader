package fi.simplemusicreader.app.input

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.provider.OpenableColumns
import android.util.Base64
import androidx.exifinterface.media.ExifInterface
import java.io.ByteArrayOutputStream
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Renders PDF pages via Android's built-in [PdfRenderer] (~240 DPI, white background)
 * and normalizes image URIs / bitmaps into upright PNG bytes for OMR and display.
 */
object PdfPageRenderer {
    private const val TARGET_DPI = 240f
    private const val PDF_POINTS_PER_INCH = 72f
    private const val MAX_LONG_EDGE_PX = 3200
    private const val MAX_PDF_PAGES = 30

    fun isPdfUri(context: Context, uri: Uri): Boolean {
        val mime = context.contentResolver.getType(uri)?.lowercase().orEmpty()
        if (mime == "application/pdf" || mime.endsWith("/pdf")) return true
        val path = uri.lastPathSegment?.lowercase().orEmpty()
        if (path.endsWith(".pdf")) return true
        val displayName = queryDisplayName(context, uri)?.lowercase().orEmpty()
        return displayName.endsWith(".pdf")
    }

    fun queryDisplayName(context: Context, uri: Uri): String? {
        return try {
            context.contentResolver.query(
                uri,
                arrayOf(OpenableColumns.DISPLAY_NAME),
                null,
                null,
                null,
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) cursor.getString(idx) else null
                } else {
                    null
                }
            }
        } catch (_: Exception) {
            null
        }
    }

    fun renderPdfUriToPngBytes(context: Context, uri: Uri): List<ByteArray> {
        var tempFile: File? = null
        val pfd: ParcelFileDescriptor = try {
            context.contentResolver.openFileDescriptor(uri, "r")
                ?: copyUriToTempFile(context, uri).also { tempFile = it }
                    .let { ParcelFileDescriptor.open(it, ParcelFileDescriptor.MODE_READ_ONLY) }
        } catch (_: Exception) {
            copyUriToTempFile(context, uri).also { tempFile = it }
                .let { ParcelFileDescriptor.open(it, ParcelFileDescriptor.MODE_READ_ONLY) }
        }

        return try {
            pfd.use { descriptor ->
                PdfRenderer(descriptor).use { renderer ->
                    val count = minOf(renderer.pageCount, MAX_PDF_PAGES)
                    val out = ArrayList<ByteArray>(count)
                    for (pageIndex in 0 until count) {
                        renderer.openPage(pageIndex).use { page ->
                            val rawScale = TARGET_DPI / PDF_POINTS_PER_INCH
                            val longEdgePt = max(page.width, page.height).coerceAtLeast(1)
                            val clampedScale = minOf(rawScale, MAX_LONG_EDGE_PX.toFloat() / longEdgePt)
                            val widthPx = (page.width * clampedScale).roundToInt().coerceAtLeast(1)
                            val heightPx = (page.height * clampedScale).roundToInt().coerceAtLeast(1)

                            val bitmap = Bitmap.createBitmap(widthPx, heightPx, Bitmap.Config.ARGB_8888)
                            try {
                                Canvas(bitmap).drawColor(Color.WHITE)
                                page.render(
                                    bitmap,
                                    null,
                                    null,
                                    PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY,
                                )
                                out.add(bitmapToPngBytes(bitmap))
                            } finally {
                                bitmap.recycle()
                            }
                        }
                    }
                    out
                }
            }
        } finally {
            tempFile?.delete()
        }
    }

    fun loadImageUriAsPngBytes(context: Context, uri: Uri): ByteArray? {
        val rawBytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: return null
        if (rawBytes.isEmpty()) return null

        val orientation = rawBytes.inputStream().use { stream ->
            try {
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION,
                    ExifInterface.ORIENTATION_NORMAL,
                )
            } catch (_: Exception) {
                ExifInterface.ORIENTATION_NORMAL
            }
        }

        val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, boundsOpts)
        val longEdge = max(boundsOpts.outWidth, boundsOpts.outHeight)
        var sampleSize = 1
        while (longEdge / sampleSize > MAX_LONG_EDGE_PX * 2) {
            sampleSize *= 2
        }

        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
            ?: return null

        val oriented = applyExifAndCapSize(decoded, orientation)
        return try {
            bitmapToPngBytes(oriented)
        } finally {
            if (oriented !== decoded) decoded.recycle()
            oriented.recycle()
        }
    }

    fun bitmapToPngBytes(bitmap: Bitmap): ByteArray {
        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
        return out.toByteArray()
    }

    fun decodePngBytesList(pages: List<ByteArray>): List<Bitmap> {
        return pages.mapNotNull { bytes ->
            BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        }
    }

    fun decodeBase64Bitmaps(base64List: List<String>): List<Bitmap?> {
        return base64List.map { b64 ->
            try {
                val bytes = Base64.decode(b64, Base64.DEFAULT)
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            } catch (_: Exception) {
                null
            }
        }
    }

    private fun applyExifAndCapSize(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
        }

        val rotatedWidth = if (
            orientation == ExifInterface.ORIENTATION_ROTATE_90 ||
            orientation == ExifInterface.ORIENTATION_ROTATE_270 ||
            orientation == ExifInterface.ORIENTATION_TRANSPOSE ||
            orientation == ExifInterface.ORIENTATION_TRANSVERSE
        ) {
            bitmap.height
        } else {
            bitmap.width
        }
        val rotatedHeight = if (rotatedWidth == bitmap.height) bitmap.width else bitmap.height
        val maxDim = max(rotatedWidth, rotatedHeight)
        if (maxDim > MAX_LONG_EDGE_PX) {
            val downscale = MAX_LONG_EDGE_PX.toFloat() / maxDim.toFloat()
            matrix.postScale(downscale, downscale)
        }

        return if (matrix.isIdentity) {
            bitmap
        } else {
            Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }
    }

    private fun copyUriToTempFile(context: Context, uri: Uri): File {
        val scansDir = File(context.cacheDir, "scans").apply { mkdirs() }
        val file = File.createTempFile("input_", ".pdf", scansDir)
        context.contentResolver.openInputStream(uri)?.use { input ->
            file.outputStream().use { output -> input.copyTo(output) }
        } ?: error("Unable to open PDF stream for $uri")
        return file
    }
}
