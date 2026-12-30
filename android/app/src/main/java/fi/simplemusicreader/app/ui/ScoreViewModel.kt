package fi.simplemusicreader.app.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import android.util.Base64
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import fi.simplemusicreader.app.bridge.OmrBridge
import fi.simplemusicreader.app.input.PdfPageRenderer
import fi.simplemusicreader.app.model.ExportFormat
import fi.simplemusicreader.app.model.LyricsMode
import fi.simplemusicreader.app.model.NoteBbox
import fi.simplemusicreader.app.model.RecognitionOptions
import fi.simplemusicreader.app.model.RecognitionPreset
import fi.simplemusicreader.app.model.ScorePayload
import fi.simplemusicreader.app.model.ScorePayloadParser
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface WebViewCommand {
    data class LoadScore(val rawJson: String) : WebViewCommand
    data class UpdateScore(val rawJson: String) : WebViewCommand
}

data class ScoreUiState(
    val preset: RecognitionPreset = RecognitionPreset.AUTO,
    val lyricsMode: LyricsMode = LyricsMode.AUTO,
    val cameraMode: Boolean = false,
    val isProcessing: Boolean = false,
    val processingMessage: String = "",
    val errorMessage: String? = null,
    val sourceTitle: String = "Untitled Score",
    val sourcePagesPng: List<ByteArray> = emptyList(),
    val sourceBitmaps: List<Bitmap> = emptyList(),
    val overlayBitmaps: List<Bitmap?> = emptyList(),
    val currentPageIndex: Int = 0,
    val showOverlay: Boolean = false,
    val score: ScorePayload? = null,
    val selectedEventId: String? = null,
    val highlightedBbox: NoteBbox? = null,
    val webViewReady: Boolean = false,
    val webAssetsPresent: Boolean = false,
)

class ScoreViewModel(application: Application) : AndroidViewModel(application) {
    private val omrBridge = OmrBridge(application)

    private val _uiState = MutableStateFlow(
        ScoreUiState(
            webAssetsPresent = checkWebAssetsPresent(application),
        ),
    )
    val uiState: StateFlow<ScoreUiState> = _uiState.asStateFlow()

    private val _webCommands = MutableSharedFlow<WebViewCommand>(extraBufferCapacity = 8)
    val webCommands: SharedFlow<WebViewCommand> = _webCommands.asSharedFlow()

    private fun checkWebAssetsPresent(app: Application): Boolean {
        return try {
            app.assets.list("web")?.contains("index.html") == true
        } catch (_: Exception) {
            false
        }
    }

    fun importUris(
        uris: List<Uri>,
        fromCamera: Boolean = false,
        titleHint: String? = null,
    ) {
        if (uris.isEmpty()) return
        val app = getApplication<Application>()
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isProcessing = true,
                    processingMessage = "Loading pages…",
                    errorMessage = null,
                    cameraMode = fromCamera,
                )
            }
            try {
                val pages = withContext(Dispatchers.IO) {
                    val collected = mutableListOf<ByteArray>()
                    for (uri in uris) {
                        if (PdfPageRenderer.isPdfUri(app, uri)) {
                            collected.addAll(PdfPageRenderer.renderPdfUriToPngBytes(app, uri))
                        } else {
                            PdfPageRenderer.loadImageUriAsPngBytes(app, uri)?.let { collected.add(it) }
                        }
                    }
                    collected
                }
                if (pages.isEmpty()) {
                    _uiState.update {
                        it.copy(
                            isProcessing = false,
                            errorMessage = "Could not decode any pages from the selected file(s).",
                        )
                    }
                    return@launch
                }

                val inferredTitle = titleHint
                    ?: PdfPageRenderer.queryDisplayName(app, uris.first())
                        ?.substringBeforeLast('.')
                        ?.takeIf { it.isNotBlank() }
                    ?: "Imported Score"

                val bitmaps = withContext(Dispatchers.IO) {
                    PdfPageRenderer.decodePngBytesList(pages)
                }

                _uiState.update {
                    it.copy(
                        sourceTitle = inferredTitle,
                        sourcePagesPng = pages,
                        sourceBitmaps = bitmaps,
                        overlayBitmaps = emptyList(),
                        currentPageIndex = 0,
                        showOverlay = false,
                        selectedEventId = null,
                        highlightedBbox = null,
                    )
                }
                runRecognition(pages, fromCamera, inferredTitle)
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        errorMessage = t.message ?: "Failed to load input file.",
                    )
                }
            }
        }
    }

    fun importBitmaps(
        bitmaps: List<Bitmap>,
        fromCamera: Boolean = false,
        titleHint: String = "Clipboard Score",
    ) {
        if (bitmaps.isEmpty()) return
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isProcessing = true,
                    processingMessage = "Preparing clipboard image…",
                    errorMessage = null,
                    cameraMode = fromCamera,
                )
            }
            try {
                val pages = withContext(Dispatchers.IO) {
                    bitmaps.map { PdfPageRenderer.bitmapToPngBytes(it) }
                }
                _uiState.update {
                    it.copy(
                        sourceTitle = titleHint,
                        sourcePagesPng = pages,
                        sourceBitmaps = bitmaps,
                        overlayBitmaps = emptyList(),
                        currentPageIndex = 0,
                        showOverlay = false,
                        selectedEventId = null,
                        highlightedBbox = null,
                    )
                }
                runRecognition(pages, fromCamera, titleHint)
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        isProcessing = false,
                        errorMessage = t.message ?: "Failed to process clipboard image.",
                    )
                }
            }
        }
    }

    fun setPreset(preset: RecognitionPreset) {
        val current = _uiState.value
        if (current.preset == preset) return
        _uiState.update { it.copy(preset = preset) }
        if (current.sourcePagesPng.isNotEmpty() && !current.isProcessing) {
            viewModelScope.launch {
                runRecognition(current.sourcePagesPng, current.cameraMode, current.sourceTitle)
            }
        }
    }

    fun setLyricsMode(mode: LyricsMode) {
        val current = _uiState.value
        if (current.lyricsMode == mode) return
        _uiState.update { it.copy(lyricsMode = mode) }
        if (current.sourcePagesPng.isNotEmpty() && !current.isProcessing) {
            viewModelScope.launch {
                runRecognition(current.sourcePagesPng, current.cameraMode, current.sourceTitle)
            }
        }
    }

    fun setCameraMode(enabled: Boolean) {
        val current = _uiState.value
        if (current.cameraMode == enabled) return
        _uiState.update { it.copy(cameraMode = enabled) }
        if (current.sourcePagesPng.isNotEmpty() && !current.isProcessing) {
            viewModelScope.launch {
                runRecognition(current.sourcePagesPng, enabled, current.sourceTitle)
            }
        }
    }

    fun rerunRecognition() {
        val current = _uiState.value
        if (current.sourcePagesPng.isEmpty() || current.isProcessing) return
        viewModelScope.launch {
            runRecognition(current.sourcePagesPng, current.cameraMode, current.sourceTitle)
        }
    }

    private suspend fun runRecognition(
        pages: List<ByteArray>,
        camera: Boolean,
        title: String,
    ) {
        val snapshot = _uiState.value
        _uiState.update {
            it.copy(
                isProcessing = true,
                processingMessage = "Recognizing ${pages.size} page(s) (${snapshot.preset.label})…",
                errorMessage = null,
            )
        }
        try {
            val options = RecognitionOptions(
                voice = snapshot.preset.voice,
                notation = snapshot.preset.notation,
                lyricsMode = snapshot.lyricsMode.wireValue,
                camera = camera,
                title = title,
            )
            val rawJson = withContext(Dispatchers.IO) {
                omrBridge.recognizeImagesJson(pages, options)
            }
            val parsed = withContext(Dispatchers.Default) {
                ScorePayloadParser.parse(rawJson)
            }
            val overlays = withContext(Dispatchers.IO) {
                PdfPageRenderer.decodeBase64Bitmaps(parsed.overlayPngsB64)
            }

            _uiState.update {
                it.copy(
                    isProcessing = false,
                    processingMessage = "",
                    score = parsed,
                    overlayBitmaps = overlays,
                    selectedEventId = null,
                    highlightedBbox = null,
                )
            }

            if (_uiState.value.webViewReady) {
                _webCommands.tryEmit(WebViewCommand.LoadScore(parsed.rawJson))
            }
        } catch (t: Throwable) {
            _uiState.update {
                it.copy(
                    isProcessing = false,
                    processingMessage = "",
                    errorMessage = t.message ?: "Recognition failed.",
                )
            }
        }
    }

    fun selectPage(index: Int) {
        val maxIdx = maxOf(0, _uiState.value.sourceBitmaps.lastIndex)
        _uiState.update { it.copy(currentPageIndex = index.coerceIn(0, maxIdx)) }
    }

    fun setShowOverlay(show: Boolean) {
        _uiState.update { it.copy(showOverlay = show) }
    }

    fun onWebViewReady() {
        _uiState.update { it.copy(webViewReady = true) }
        val score = _uiState.value.score
        if (score != null) {
            _webCommands.tryEmit(WebViewCommand.LoadScore(score.rawJson))
        }
    }

    fun onNoteSelectedFromWeb(eventId: String, bboxJson: String) {
        val currentScore = _uiState.value.score
        val bbox = ScorePayloadParser.parseBboxFromWeb(
            eventId = eventId,
            bboxJson = bboxJson,
            events = currentScore?.events.orEmpty(),
        )
        _uiState.update { state ->
            val maxPage = maxOf(0, state.sourceBitmaps.lastIndex)
            val nextPage = bbox?.page?.coerceIn(0, maxPage) ?: state.currentPageIndex
            state.copy(
                selectedEventId = eventId,
                highlightedBbox = bbox,
                currentPageIndex = nextPage,
            )
        }
    }

    fun applyEditFromWeb(opJson: String) {
        viewModelScope.launch {
            try {
                val updatedJson = withContext(Dispatchers.IO) {
                    omrBridge.applyEditJson(opJson)
                }
                val parsed = withContext(Dispatchers.Default) {
                    ScorePayloadParser.parse(updatedJson, previous = _uiState.value.score)
                }
                _uiState.update { it.copy(score = parsed) }
                _webCommands.tryEmit(WebViewCommand.UpdateScore(parsed.rawJson))
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(errorMessage = "Edit failed: ${t.message ?: "unknown error"}")
                }
            }
        }
    }

    suspend fun getExportText(format: ExportFormat): Result<String> {
        return withContext(Dispatchers.IO) {
            runCatching {
                val score = _uiState.value.score
                val cached = when (format) {
                    ExportFormat.ABC -> score?.abc
                    ExportFormat.MUSICXML -> score?.musicxml
                    ExportFormat.GABC -> score?.gabc
                    ExportFormat.MIDI -> null
                }
                if (!cached.isNullOrBlank()) {
                    cached
                } else {
                    omrBridge.exportText(format.wireFormat)
                }
            }
        }
    }

    suspend fun getExportMidiBytes(tempoBpm: Double = 100.0): Result<ByteArray> {
        return withContext(Dispatchers.IO) {
            runCatching {
                val cachedB64 = _uiState.value.score?.midiB64
                val b64 = if (!cachedB64.isNullOrBlank()) {
                    cachedB64
                } else {
                    omrBridge.exportMidiB64(null, tempoBpm)
                }
                Base64.decode(b64, Base64.DEFAULT)
            }
        }
    }

    fun clearError() {
        _uiState.update { it.copy(errorMessage = null) }
    }
}
