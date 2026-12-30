package fi.simplemusicreader.app.ocr

import android.graphics.BitmapFactory
import android.graphics.Point
import androidx.annotation.Keep
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import org.json.JSONArray
import org.json.JSONObject

/**
 * Synchronous on-device Google ML Kit OCR bridge invoked from Python's background OMR thread.
 *
 * Returns a JSON array of word/element detections:
 * [{"text": "...", "box": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], "conf": 0.95}, ...]
 */
@Keep
class MlKitOcrBridge {
    private val recognizer by lazy {
        TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)
    }

    @Keep
    fun recognize(pngBytes: ByteArray): String {
        if (pngBytes.isEmpty()) return "[]"
        val bitmap = BitmapFactory.decodeByteArray(pngBytes, 0, pngBytes.size) ?: return "[]"
        return try {
            val image = InputImage.fromBitmap(bitmap, 0)
            val visionText = Tasks.await(recognizer.process(image))
            val out = JSONArray()
            for (block in visionText.textBlocks) {
                for (line in block.lines) {
                    for (element in line.elements) {
                        val word = element.text.trim()
                        if (word.isEmpty()) continue
                        val corners = resolveCornerPoints(element.cornerPoints, element.boundingBox)
                            ?: continue
                        val boxJson = JSONArray()
                        for (pt in corners) {
                            boxJson.put(JSONArray().apply {
                                put(pt.x)
                                put(pt.y)
                            })
                        }
                        val conf = element.confidence.let { c ->
                            if (c.isNaN() || c <= 0f) 0.90 else c.toDouble().coerceIn(0.0, 1.0)
                        }
                        out.put(JSONObject().apply {
                            put("text", word)
                            put("box", boxJson)
                            put("conf", conf)
                        })
                    }
                }
            }
            out.toString()
        } catch (_: Throwable) {
            "[]"
        } finally {
            bitmap.recycle()
        }
    }

    private fun resolveCornerPoints(
        corners: Array<Point>?,
        bounds: android.graphics.Rect?,
    ): List<Point>? {
        if (corners != null && corners.size >= 4) {
            return corners.take(4)
        }
        if (bounds != null) {
            return listOf(
                Point(bounds.left, bounds.top),
                Point(bounds.right, bounds.top),
                Point(bounds.right, bounds.bottom),
                Point(bounds.left, bounds.bottom),
            )
        }
        return null
    }
}
