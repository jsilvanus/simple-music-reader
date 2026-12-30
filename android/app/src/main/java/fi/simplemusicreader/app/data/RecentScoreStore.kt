package fi.simplemusicreader.app.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import fi.simplemusicreader.app.model.LyricsMode
import fi.simplemusicreader.app.model.RecognitionPreset
import fi.simplemusicreader.app.model.ScorePayload
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.UUID
import kotlin.math.max
import kotlin.math.roundToInt

data class RecentScoreMeta(
    val id: String,
    val title: String,
    val notation: String,
    val voicesCount: Int,
    val pageCount: Int,
    val preset: RecognitionPreset,
    val lyricsMode: LyricsMode,
    val cameraMode: Boolean,
    val createdAtMs: Long,
    val updatedAtMs: Long,
) {
    fun notationBadge(): String {
        return when {
            notation.equals("chant", ignoreCase = true) -> "Chant"
            voicesCount >= 4 -> "SATB ${voicesCount}v"
            voicesCount > 1 -> "Hymn ${voicesCount}v"
            else -> "Melody"
        }
    }
}

data class LoadedRecentScore(
    val meta: RecentScoreMeta,
    val pagesPng: List<ByteArray>,
    val overlayPngsB64: List<String>,
    val payloadJson: String,
    val irJson: String,
)

class RecentScoreStore(context: Context) {
    private val recentsRoot = File(context.applicationContext.filesDir, "recents").apply { mkdirs() }
    private val ioLock = Any()

    fun listRecents(): List<RecentScoreMeta> = synchronized(ioLock) {
        val dirs = recentsRoot.listFiles { f -> f.isDirectory } ?: return emptyList()
        dirs.mapNotNull { dir ->
            val metaFile = File(dir, "meta.json")
            if (!metaFile.exists()) return@mapNotNull null
            runCatching { parseMeta(JSONObject(metaFile.readText(Charsets.UTF_8))) }.getOrNull()
        }.sortedByDescending { it.updatedAtMs }
    }

    fun loadThumbnail(id: String): Bitmap? {
        val thumbFile = File(File(recentsRoot, id), "thumb.jpg")
        if (!thumbFile.exists()) return null
        return runCatching { BitmapFactory.decodeFile(thumbFile.absolutePath) }.getOrNull()
    }

    fun saveNew(
        title: String,
        preset: RecognitionPreset,
        lyricsMode: LyricsMode,
        cameraMode: Boolean,
        pagesPng: List<ByteArray>,
        payload: ScorePayload,
        irJson: String,
    ): RecentScoreMeta = synchronized(ioLock) {
        val now = System.currentTimeMillis()
        val id = "${now}_${UUID.randomUUID().toString().take(8)}"
        val dir = File(recentsRoot, id).apply { mkdirs() }
        val meta = RecentScoreMeta(
            id = id,
            title = title.ifBlank { payload.title },
            notation = payload.notation,
            voicesCount = payload.voicesCount,
            pageCount = pagesPng.size,
            preset = preset,
            lyricsMode = lyricsMode,
            cameraMode = cameraMode,
            createdAtMs = now,
            updatedAtMs = now,
        )
        writeAllAssets(dir, meta, pagesPng, payload, irJson)
        meta
    }

    fun updateRecognized(
        id: String,
        title: String,
        preset: RecognitionPreset,
        lyricsMode: LyricsMode,
        cameraMode: Boolean,
        pagesPng: List<ByteArray>,
        payload: ScorePayload,
        irJson: String,
    ): RecentScoreMeta = synchronized(ioLock) {
        val dir = File(recentsRoot, id)
        if (!dir.exists()) {
            return saveNew(title, preset, lyricsMode, cameraMode, pagesPng, payload, irJson)
        }
        val existing = runCatching {
            parseMeta(JSONObject(File(dir, "meta.json").readText(Charsets.UTF_8)))
        }.getOrNull()
        val now = System.currentTimeMillis()
        val meta = RecentScoreMeta(
            id = id,
            title = title.ifBlank { payload.title },
            notation = payload.notation,
            voicesCount = payload.voicesCount,
            pageCount = pagesPng.size,
            preset = preset,
            lyricsMode = lyricsMode,
            cameraMode = cameraMode,
            createdAtMs = existing?.createdAtMs ?: now,
            updatedAtMs = now,
        )
        writeAllAssets(dir, meta, pagesPng, payload, irJson)
        meta
    }

    fun updateAfterEdit(
        id: String,
        payload: ScorePayload,
        irJson: String,
    ): RecentScoreMeta? = synchronized(ioLock) {
        val dir = File(recentsRoot, id)
        val metaFile = File(dir, "meta.json")
        if (!dir.exists() || !metaFile.exists()) return null
        val existing = runCatching { parseMeta(JSONObject(metaFile.readText(Charsets.UTF_8))) }
            .getOrNull() ?: return null
        val updated = existing.copy(
            title = payload.title.ifBlank { existing.title },
            notation = payload.notation.ifBlank { existing.notation },
            voicesCount = payload.voicesCount,
            updatedAtMs = System.currentTimeMillis(),
        )
        writeTextAtomic(metaFile, metaToJson(updated).toString(2))
        writeTextAtomic(File(dir, "payload.json"), payload.rawJson)
        writeTextAtomic(File(dir, "ir.json"), irJson)
        updated
    }

    fun rename(id: String, newTitle: String): RecentScoreMeta? = synchronized(ioLock) {
        val trimmed = newTitle.trim()
        if (trimmed.isEmpty()) return null
        val dir = File(recentsRoot, id)
        val metaFile = File(dir, "meta.json")
        if (!dir.exists() || !metaFile.exists()) return null
        val existing = runCatching { parseMeta(JSONObject(metaFile.readText(Charsets.UTF_8))) }
            .getOrNull() ?: return null
        val updated = existing.copy(
            title = trimmed,
            updatedAtMs = System.currentTimeMillis(),
        )
        writeTextAtomic(metaFile, metaToJson(updated).toString(2))

        val payloadFile = File(dir, "payload.json")
        if (payloadFile.exists()) {
            runCatching {
                val pObj = JSONObject(payloadFile.readText(Charsets.UTF_8))
                pObj.put("title", trimmed)
                writeTextAtomic(payloadFile, pObj.toString())
            }
        }
        val irFile = File(dir, "ir.json")
        if (irFile.exists()) {
            runCatching {
                val irObj = JSONObject(irFile.readText(Charsets.UTF_8))
                irObj.put("title", trimmed)
                writeTextAtomic(irFile, irObj.toString())
            }
        }
        updated
    }

    fun delete(id: String): Boolean = synchronized(ioLock) {
        val dir = File(recentsRoot, id)
        if (!dir.exists()) return false
        dir.deleteRecursively()
    }

    fun loadFull(id: String): LoadedRecentScore? = synchronized(ioLock) {
        val dir = File(recentsRoot, id)
        val metaFile = File(dir, "meta.json")
        val payloadFile = File(dir, "payload.json")
        val irFile = File(dir, "ir.json")
        if (!dir.exists() || !metaFile.exists() || !payloadFile.exists()) return null

        val meta = runCatching { parseMeta(JSONObject(metaFile.readText(Charsets.UTF_8))) }
            .getOrNull() ?: return null

        val pagesDir = File(dir, "pages")
        val pageFiles = (pagesDir.listFiles { f -> f.isFile && f.name.endsWith(".png") } ?: emptyArray())
            .sortedBy { extractTrailingIndex(it.name) }
        val pagesPng = pageFiles.mapNotNull { f -> runCatching { f.readBytes() }.getOrNull() }
        if (pagesPng.isEmpty()) return null

        val overlaysDir = File(dir, "overlays")
        val overlayFiles = (overlaysDir.listFiles { f -> f.isFile && f.name.endsWith(".png") } ?: emptyArray())
            .sortedBy { extractTrailingIndex(it.name) }
        val overlayB64 = overlayFiles.mapNotNull { f ->
            runCatching { Base64.encodeToString(f.readBytes(), Base64.NO_WRAP) }.getOrNull()
        }

        val payloadJson = payloadFile.readText(Charsets.UTF_8)
        val irJson = if (irFile.exists()) irFile.readText(Charsets.UTF_8) else ""
        LoadedRecentScore(
            meta = meta,
            pagesPng = pagesPng,
            overlayPngsB64 = overlayB64,
            payloadJson = payloadJson,
            irJson = irJson,
        )
    }

    private fun writeAllAssets(
        dir: File,
        meta: RecentScoreMeta,
        pagesPng: List<ByteArray>,
        payload: ScorePayload,
        irJson: String,
    ) {
        dir.mkdirs()
        writeTextAtomic(File(dir, "meta.json"), metaToJson(meta).toString(2))
        writeTextAtomic(File(dir, "payload.json"), payload.rawJson)
        if (irJson.isNotBlank()) {
            writeTextAtomic(File(dir, "ir.json"), irJson)
        }

        val pagesDir = File(dir, "pages").apply {
            if (exists()) deleteRecursively()
            mkdirs()
        }
        pagesPng.forEachIndexed { idx, bytes ->
            File(pagesDir, "page_$idx.png").writeBytes(bytes)
        }

        val overlaysDir = File(dir, "overlays").apply {
            if (exists()) deleteRecursively()
            mkdirs()
        }
        payload.overlayPngsB64.forEachIndexed { idx, b64 ->
            runCatching {
                val decoded = Base64.decode(b64, Base64.DEFAULT)
                File(overlaysDir, "overlay_$idx.png").writeBytes(decoded)
            }
        }

        pagesPng.firstOrNull()?.let { firstPage ->
            writeThumbnail(File(dir, "thumb.jpg"), firstPage)
        }
    }

    private fun writeThumbnail(destFile: File, pngBytes: ByteArray) {
        runCatching {
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeByteArray(pngBytes, 0, pngBytes.size, bounds)
            val maxDim = max(bounds.outWidth, bounds.outHeight).coerceAtLeast(1)
            var sample = 1
            while (maxDim / sample > 720) sample *= 2
            val decoded = BitmapFactory.decodeByteArray(
                pngBytes,
                0,
                pngBytes.size,
                BitmapFactory.Options().apply { inSampleSize = sample },
            ) ?: return
            try {
                val targetMax = 360f
                val longest = max(decoded.width, decoded.height).coerceAtLeast(1)
                val scaled = if (longest > targetMax) {
                    val ratio = targetMax / longest
                    Bitmap.createScaledBitmap(
                        decoded,
                        (decoded.width * ratio).roundToInt().coerceAtLeast(1),
                        (decoded.height * ratio).roundToInt().coerceAtLeast(1),
                        true,
                    )
                } else {
                    decoded
                }
                try {
                    FileOutputStream(destFile).use { out ->
                        scaled.compress(Bitmap.CompressFormat.JPEG, 85, out)
                    }
                } finally {
                    if (scaled !== decoded) scaled.recycle()
                }
            } finally {
                decoded.recycle()
            }
        }
    }

    private fun writeTextAtomic(dest: File, content: String) {
        val tmp = File(dest.parentFile, "${dest.name}.tmp")
        tmp.writeText(content, Charsets.UTF_8)
        if (!tmp.renameTo(dest)) {
            dest.writeText(content, Charsets.UTF_8)
            tmp.delete()
        }
    }

    private fun extractTrailingIndex(name: String): Int {
        return name.substringAfterLast('_').substringBefore('.').toIntOrNull() ?: 0
    }

    private fun metaToJson(meta: RecentScoreMeta): JSONObject {
        return JSONObject().apply {
            put("id", meta.id)
            put("title", meta.title)
            put("notation", meta.notation)
            put("voicesCount", meta.voicesCount)
            put("pageCount", meta.pageCount)
            put("preset", meta.preset.name)
            put("lyricsMode", meta.lyricsMode.name)
            put("cameraMode", meta.cameraMode)
            put("createdAtMs", meta.createdAtMs)
            put("updatedAtMs", meta.updatedAtMs)
        }
    }

    private fun parseMeta(obj: JSONObject): RecentScoreMeta {
        val presetName = obj.optString("preset", RecognitionPreset.AUTO.name)
        val preset = RecognitionPreset.entries.firstOrNull { it.name == presetName }
            ?: RecognitionPreset.AUTO
        val lyricsName = obj.optString("lyricsMode", LyricsMode.AUTO.name)
        val lyricsMode = LyricsMode.entries.firstOrNull { it.name == lyricsName }
            ?: LyricsMode.AUTO
        return RecentScoreMeta(
            id = obj.getString("id"),
            title = obj.optString("title", "Untitled Score"),
            notation = obj.optString("notation", "auto"),
            voicesCount = obj.optInt("voicesCount", 1),
            pageCount = obj.optInt("pageCount", 1),
            preset = preset,
            lyricsMode = lyricsMode,
            cameraMode = obj.optBoolean("cameraMode", false),
            createdAtMs = obj.optLong("createdAtMs", 0L),
            updatedAtMs = obj.optLong("updatedAtMs", 0L),
        )
    }
}
