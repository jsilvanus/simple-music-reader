package fi.simplemusicreader.app.bridge

import android.content.Context
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import fi.simplemusicreader.app.model.RecognitionOptions
import fi.simplemusicreader.app.ocr.MlKitOcrBridge

/**
 * Thread-safe Kotlin <-> Chaquopy bridge to `music_reader.mobile_bridge`.
 */
class OmrBridge(context: Context) {
    private val appContext = context.applicationContext
    private val ocrBridge = MlKitOcrBridge()
    private val initLock = Any()
    private val sessionLock = Any()

    @Volatile
    private var cachedOcrCallback: PyObject? = null

    private fun ensurePython(): Python {
        if (!Python.isStarted()) {
            synchronized(initLock) {
                if (!Python.isStarted()) {
                    Python.start(AndroidPlatform(appContext))
                }
            }
        }
        return Python.getInstance()
    }

    private fun mobileBridgeModule(): PyObject {
        return ensurePython().getModule("music_reader.mobile_bridge")
    }

    /**
     * Wraps [MlKitOcrBridge] in a lightweight Python adapter supporting both
     * `ocr_callback(png_bytes)` and `ocr_callback.recognize(png_bytes)`.
     */
    private fun ocrCallback(): PyObject {
        cachedOcrCallback?.let { return it }
        synchronized(initLock) {
            cachedOcrCallback?.let { return it }
            val py = ensurePython()
            val globals = py.builtins.callAttr("dict")
            val script = """
                class _MlKitOcrAdapter:
                    def __init__(self, bridge):
                        self._bridge = bridge
                    def recognize(self, data):
                        return self._bridge.recognize(bytes(data))
                    def __call__(self, data):
                        return self._bridge.recognize(bytes(data))
            """.trimIndent()
            py.builtins.callAttr("exec", script, globals)
            val cls = globals.callAttr("__getitem__", "_MlKitOcrAdapter")
            return cls.call(ocrBridge).also { cachedOcrCallback = it }
        }
    }

    fun recognizeImagesJson(
        imageBytesList: List<ByteArray>,
        options: RecognitionOptions,
    ): String = synchronized(sessionLock) {
        val py = ensurePython()
        val pyBytesArray = imageBytesList
            .map { py.builtins.callAttr("bytes", it) }
            .toTypedArray()
        val pyList = py.builtins.callAttr("list", pyBytesArray)
        val result = mobileBridgeModule().callAttr(
            "recognize_images_json",
            pyList,
            options.toJson(),
            ocrCallback(),
        )
        result.toString()
    }

    fun applyEditJson(opJson: String): String = synchronized(sessionLock) {
        val result = mobileBridgeModule().callAttr("apply_edit_json", opJson)
        result.toString()
    }

    fun exportText(fmt: String): String = synchronized(sessionLock) {
        val result = mobileBridgeModule().callAttr("export_text", fmt)
        result.toString()
    }

    fun exportMidiB64(voicesJson: String? = null, tempoBpm: Double = 100.0): String = synchronized(sessionLock) {
        val result = mobileBridgeModule().callAttr("export_midi_b64", voicesJson, tempoBpm)
        result.toString()
    }

    fun exportIrJson(): String = synchronized(sessionLock) {
        val result = mobileBridgeModule().callAttr("export_ir_json")
        result.toString()
    }

    fun loadIrJson(irJson: String, tempoBpm: Double? = null): String = synchronized(sessionLock) {
        val result = if (tempoBpm != null) {
            mobileBridgeModule().callAttr("load_ir_json", irJson, tempoBpm)
        } else {
            mobileBridgeModule().callAttr("load_ir_json", irJson)
        }
        result.toString()
    }
}
