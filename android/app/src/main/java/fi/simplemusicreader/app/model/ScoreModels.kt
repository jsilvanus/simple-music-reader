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

        val eventsMap = if (obj.has("events")) {
            parseEvents(obj.optJSONObject("events"))
        } else {
            previous?.events.orEmpty()
        }

        val diagObj = obj.optJSONObject("diagnostics")
        val (diagSummary, diagPretty) = if (diagObj != null) {
            val summary = buildList {
                val keys = diagObj.keys()
                while (keys.hasNext()) {
                    val key = keys.next()
                    val value = diagObj.opt(key)
                    val formatted = when (value) {
                        is JSONArray -> "${value.length()} item(s)"
                        is JSONObject -> "${value.length()} field(s)"
                        null, JSONObject.NULL -> "—"
                        else -> value.toString()
                    }
                    add(key to formatted)
                }
            }
            summary to diagObj.toString(2)
        } else {
            (previous?.diagnosticsSummary ?: emptyList()) to (previous?.diagnosticsPretty ?: "{}")
        }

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
            events = eventsMap,
            diagnosticsSummary = diagSummary,
            diagnosticsPretty = diagPretty,
        )
    }

    private fun parseEvents(eventsObj: JSONObject?): Map<String, EventSourceInfo> {
        if (eventsObj == null) return emptyMap()
        val result = LinkedHashMap<String, EventSourceInfo>(eventsObj.length())
        val keys = eventsObj.keys()
        while (keys.hasNext()) {
            val eventId = keys.next()
            val evObj = eventsObj.optJSONObject(eventId) ?: continue
            val srcObj = evObj.optJSONObject("source")
            val page = srcObj?.optInt("page", 0) ?: 0
            val bboxArr = srcObj?.optJSONArray("bbox")
            val bbox = parseBboxArray(bboxArr, page)
            val kind = evObj.optString("kind", "").ifBlank { null }
            val pitch = evObj.optString("pitch", "").ifBlank { null }
            result[eventId] = EventSourceInfo(
                eventId = eventId,
                page = page,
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
        val trimmed = bboxJson.trim()
        if (trimmed.isEmpty() || trimmed == "null" || trimmed == "undefined") {
            return fallback
        }
        return try {
            when {
                trimmed.startsWith("[") -> {
                    val arr = JSONArray(trimmed)
                    parseBboxArray(arr, fallback?.page ?: 0) ?: fallback
                }
                trimmed.startsWith("{") -> {
                    val obj = JSONObject(trimmed)
                    val page = obj.optInt("page", fallback?.page ?: 0)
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
