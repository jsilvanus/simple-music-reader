package fi.simplemusicreader.app.model

import org.json.JSONArray
import org.json.JSONObject

enum class RecognitionPreset(
    val label: String,
    val notation: String,
    val voice: String,
) {
    AUTO(label = "Auto", notation = "auto", voice = "satb"),
    SATB(label = "SATB", notation = "modern", voice = "satb"),
    CHANT(label = "Chant", notation = "chant", voice = "top"),
}

enum class LyricsMode(val wireValue: String, val label: String) {
    AUTO("auto", "Auto"),
    OCR("ocr", "On-Device OCR"),
    OFF("off", "Off"),
}

enum class ExportFormat(
    val wireFormat: String,
    val label: String,
    val extension: String,
    val mimeType: String,
) {
    ABC("abc", "ABC", "abc", "text/plain"),
    MUSICXML("musicxml", "MusicXML", "musicxml", "application/vnd.recordare.musicxml+xml"),
    GABC("gabc", "GABC", "gabc", "text/plain"),
    MIDI("midi", "MIDI", "mid", "audio/midi"),
}

data class RecognitionOptions(
    val voice: String,
    val notation: String,
    val lyricsMode: String,
    val camera: Boolean,
    val title: String,
) {
    fun toJson(): String {
        return JSONObject().apply {
            put("voice", voice)
            put("notation", notation)
            put("lyrics_mode", lyricsMode)
            put("camera", camera)
            put("title", title)
        }.toString()
    }
}

data class NoteBbox(
    val page: Int,
    val x0: Float,
    val y0: Float,
    val x1: Float,
    val y1: Float,
)

data class PageDimensions(
    val number: Int,
    val widthPx: Int,
    val heightPx: Int,
)

data class EventSourceInfo(
    val eventId: String,
    val page: Int,
    val bbox: NoteBbox?,
    val kind: String?,
    val pitch: String?,
)

data class ScorePayload(
    val rawJson: String,
    val notation: String,
    val title: String,
    val voicesCount: Int,
    val abc: String,
    val musicxml: String,
    val gabc: String,
    val midiB64: String,
    val overlayPngsB64: List<String>,
    val pages: List<PageDimensions>,
    val events: Map<String, EventSourceInfo>,
    val diagnosticsSummary: List<Pair<String, String>>,
    val diagnosticsPretty: String,
)

object ScorePayloadParser {
    fun parse(rawJson: String, previous: ScorePayload? = null): ScorePayload {
        val obj = JSONObject(rawJson)

        val notation = obj.optString("notation", "").ifBlank {
            previous?.notation ?: "auto"
        }
        val title = obj.optString("title", "").ifBlank {
            previous?.title ?: "Untitled Score"
        }

        val voicesCount = when (val voicesVal = obj.opt("voices")) {
            is JSONArray -> voicesVal.length()
            is Number -> voicesVal.toInt()
            else -> previous?.voicesCount ?: 0
        }

        val abc = if (obj.has("abc")) obj.optString("abc", "") else previous?.abc.orEmpty()
        val musicxml = if (obj.has("musicxml")) obj.optString("musicxml", "") else previous?.musicxml.orEmpty()
        val gabc = if (obj.has("gabc")) obj.optString("gabc", "") else previous?.gabc.orEmpty()
        val midiB64 = if (obj.has("midi_b64")) obj.optString("midi_b64", "") else previous?.midiB64.orEmpty()

        val overlays = if (obj.has("overlay_pngs_b64")) {
            val arr = obj.optJSONArray("overlay_pngs_b64")
            buildList {
                if (arr != null) {
                    for (i in 0 until arr.length()) {
                        val item = arr.optString(i, "")
                        if (item.isNotBlank()) add(item)
                    }
                }
            }
        } else {
            previous?.overlayPngsB64.orEmpty()
        }

        val pageDims = if (obj.has("pages")) {
            val arr = obj.optJSONArray("pages")
            buildList {
                if (arr != null) {
                    for (i in 0 until arr.length()) {
                        val pObj = arr.optJSONObject(i) ?: continue
                        val num = pObj.optInt("number", i + 1)
                        val w = pObj.optInt("width_px", 0)
                        val h = pObj.optInt("height_px", 0)
                        if (w > 0 && h > 0) {
                            add(PageDimensions(number = num, widthPx = w, heightPx = h))
                        }
                    }
                }
            }
        } else {
            previous?.pages.orEmpty()
        }

        val eventsMap = if (obj.has("events")) {
            parseEvents(obj.optJSONObject("events"))
        } else {
            previous?.events.orEmpty()
        }

        val (diagSummary, diagPretty) = parseDiagnostics(obj, previous)

        return ScorePayload(
            rawJson = rawJson,
            notation = notation,
            title = title,
            voicesCount = voicesCount,
            abc = abc,
            musicxml = musicxml,
            gabc = gabc,
            midiB64 = midiB64,
            overlayPngsB64 = overlays,
            pages = pageDims,
            events = eventsMap,
            diagnosticsSummary = diagSummary,
            diagnosticsPretty = diagPretty,
        )
    }

    private fun parseDiagnostics(
        obj: JSONObject,
        previous: ScorePayload?,
    ): Pair<List<Pair<String, String>>, String> {
        val rawDiag = obj.opt("diagnostics")
        return when (rawDiag) {
            is JSONArray -> {
                val summary = buildList {
                    for (i in 0 until rawDiag.length()) {
                        val item = rawDiag.optJSONObject(i) ?: continue
                        val sev = item.optString("severity", "info").uppercase()
                        val code = item.optString("code", "DIAG")
                        val msg = item.optString("message", "")
                        val measureIdx = if (item.isNull("measure")) null else item.optInt("measure", -1)
                        val key = if (measureIdx != null && measureIdx >= 0) {
                            "$sev \u2022 $code (m.${measureIdx + 1})"
                        } else {
                            "$sev \u2022 $code"
                        }
                        add(key to msg)
                    }
                }
                summary to rawDiag.toString(2)
            }
            is JSONObject -> {
                val summary = buildList {
                    val keys = rawDiag.keys()
                    while (keys.hasNext()) {
                        val key = keys.next()
                        val value = rawDiag.opt(key)
                        val formatted = when (value) {
                            is JSONArray -> "${value.length()} item(s)"
                            is JSONObject -> "${value.length()} field(s)"
                            null, JSONObject.NULL -> "\u2014"
                            else -> value.toString()
                        }
                        add(key to formatted)
                    }
                }
                summary to rawDiag.toString(2)
            }
            else -> (previous?.diagnosticsSummary ?: emptyList()) to (previous?.diagnosticsPretty ?: "[]")
        }
    }

    private fun parseEvents(eventsObj: JSONObject?): Map<String, EventSourceInfo> {
        if (eventsObj == null) return emptyMap()
        val result = LinkedHashMap<String, EventSourceInfo>(eventsObj.length())
        val keys = eventsObj.keys()
        while (keys.hasNext()) {
            val eventId = keys.next()
            val evObj = eventsObj.optJSONObject(eventId) ?: continue
            val srcObj = evObj.optJSONObject("source")
            // Python Source.page is 1-based; convert to 0-based Android page index.
            val pageIndex = if (srcObj != null && !srcObj.isNull("page")) {
                (srcObj.optInt("page", 1) - 1).coerceAtLeast(0)
            } else {
                0
            }
            val bboxArr = srcObj?.optJSONArray("bbox")
            val bbox = parseBboxArray(bboxArr, pageIndex)
            val kind = evObj.optString("kind", "").ifBlank { null }
            val pitch = evObj.optString("pitch", "").ifBlank { null }
            result[eventId] = EventSourceInfo(
                eventId = eventId,
                page = pageIndex,
                bbox = bbox,
                kind = kind,
                pitch = pitch,
            )
        }
        return result
    }

    fun parseBboxFromWeb(
        eventId: String,
        bboxJson: String,
        events: Map<String, EventSourceInfo>,
    ): NoteBbox? {
        val fallback = events[eventId]?.bbox
        val fallbackPage = events[eventId]?.page ?: fallback?.page ?: 0
        val trimmed = bboxJson.trim()
        if (trimmed.isEmpty() || trimmed == "null" || trimmed == "undefined") {
            return fallback
        }
        return try {
            when {
                trimmed.startsWith("[") -> {
                    val arr = JSONArray(trimmed)
                    parseBboxArray(arr, fallbackPage) ?: fallback
                }
                trimmed.startsWith("{") -> {
                    val obj = JSONObject(trimmed)
                    val page = if (obj.has("page") && !obj.isNull("page")) {
                        (obj.optInt("page", 1) - 1).coerceAtLeast(0)
                    } else {
                        fallbackPage
                    }
                    val arr = obj.optJSONArray("bbox")
                    parseBboxArray(arr, page) ?: fallback
                }
                else -> fallback
            }
        } catch (_: Exception) {
            fallback
        }
    }

    private fun parseBboxArray(arr: JSONArray?, page: Int): NoteBbox? {
        if (arr == null || arr.length() < 4) return null
        val x0 = arr.optDouble(0, Double.NaN).toFloat()
        val y0 = arr.optDouble(1, Double.NaN).toFloat()
        val x1 = arr.optDouble(2, Double.NaN).toFloat()
        val y1 = arr.optDouble(3, Double.NaN).toFloat()
        if (x0.isNaN() || y0.isNaN() || x1.isNaN() || y1.isNaN()) return null
        return NoteBbox(
            page = page,
            x0 = minOf(x0, x1),
            y0 = minOf(y0, y1),
            x1 = maxOf(x0, x1),
            y1 = maxOf(y0, y1),
        )
    }
}
