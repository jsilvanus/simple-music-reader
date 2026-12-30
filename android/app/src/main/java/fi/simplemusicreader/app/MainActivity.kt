package fi.simplemusicreader.app

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContract
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material.icons.rounded.Analytics
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.DocumentScanner
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.FolderOpen
import androidx.compose.material.icons.rounded.MusicNote
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.google.mlkit.vision.documentscanner.GmsDocumentScannerOptions
import com.google.mlkit.vision.documentscanner.GmsDocumentScanning
import com.google.mlkit.vision.documentscanner.GmsDocumentScanningResult
import fi.simplemusicreader.app.model.ExportFormat
import fi.simplemusicreader.app.model.RecognitionPreset
import fi.simplemusicreader.app.ui.ScoreUiState
import fi.simplemusicreader.app.ui.ScoreViewModel
import fi.simplemusicreader.app.ui.WebViewCommand
import fi.simplemusicreader.app.ui.components.DiagnosticsSheet
import fi.simplemusicreader.app.ui.components.FormatActionBar
import fi.simplemusicreader.app.ui.components.ScoreWebView
import fi.simplemusicreader.app.ui.components.SourceImagePane
import fi.simplemusicreader.app.ui.theme.SimpleMusicReaderTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

private class CreateTypedDocumentContract : ActivityResultContract<CreateDocRequest, Uri?>() {
    override fun createIntent(context: Context, input: CreateDocRequest): Intent {
        return Intent(Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = input.mimeType
            putExtra(Intent.EXTRA_TITLE, input.filename)
        }
    }

    override fun parseResult(resultCode: Int, intent: Intent?): Uri? {
        return if (resultCode == Activity.RESULT_OK) intent?.data else null
    }
}

private data class CreateDocRequest(
    val mimeType: String,
    val filename: String,
)

class MainActivity : ComponentActivity() {
    private val viewModel: ScoreViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        handleIncomingIntent(intent)

        setContent {
            SimpleMusicReaderTheme {
                SimpleMusicReaderScreen(
                    viewModel = viewModel,
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    private fun handleIncomingIntent(intent: Intent?) {
        if (intent == null) return
        val uris = extractUrisFromIntent(intent)
        if (uris.isNotEmpty()) {
            viewModel.importUris(uris, fromCamera = false)
        }
    }

    private fun extractUrisFromIntent(intent: Intent): List<Uri> {
        val action = intent.action ?: return emptyList()
        val found = LinkedHashSet<Uri>()
        when (action) {
            Intent.ACTION_SEND -> {
                IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                    ?.let { found.add(it) }
                intent.data?.let { found.add(it) }
            }
            Intent.ACTION_SEND_MULTIPLE -> {
                IntentCompat.getParcelableArrayListExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                    ?.let { found.addAll(it) }
            }
            Intent.ACTION_VIEW -> {
                intent.data?.let { found.add(it) }
            }
        }
        val clip = intent.clipData
        if (found.isEmpty() && clip != null) {
            for (i in 0 until clip.itemCount) {
                clip.getItemAt(i).uri?.let { found.add(it) }
            }
        }
        return found.toList()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SimpleMusicReaderScreen(
    viewModel: ScoreViewModel,
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }

    var showDiagnostics by remember { mutableStateOf(false) }
    var pendingSaveFormat by remember { mutableStateOf<ExportFormat?>(null) }

    LaunchedEffect(uiState.errorMessage) {
        val msg = uiState.errorMessage ?: return@LaunchedEffect
        snackbarHostState.showSnackbar(msg)
        viewModel.clearError()
    }

    // 1. File / Photo picker (OpenMultipleDocuments)
    val openDocsLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenMultipleDocuments(),
    ) { uris ->
        if (uris.isNotEmpty()) {
            uris.forEach { uri ->
                try {
                    context.contentResolver.takePersistableUriPermission(
                        uri,
                        Intent.FLAG_GRANT_READ_URI_PERMISSION,
                    )
                } catch (_: SecurityException) {
                }
            }
            viewModel.importUris(uris, fromCamera = false)
        }
    }

    // 2. ML Kit Document Scanner
    val scannerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.StartIntentSenderForResult(),
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK) {
            val scanResult = GmsDocumentScanningResult.fromActivityResultIntent(result.data)
            val pageUris = scanResult?.pages?.map { it.imageUri }.orEmpty()
            val pdfUri = scanResult?.pdf?.uri
            val chosenUris = when {
                pageUris.isNotEmpty() -> pageUris
                pdfUri != null -> listOf(pdfUri)
                else -> emptyList()
            }
            if (chosenUris.isNotEmpty()) {
                viewModel.importUris(chosenUris, fromCamera = true, titleHint = "Scanned Score")
            }
        }
    }

    val launchCameraScan: () -> Unit = {
        val activity = context as? Activity
        if (activity != null) {
            val options = GmsDocumentScannerOptions.Builder()
                .setGalleryImportAllowed(true)
                .setResultFormats(
                    GmsDocumentScannerOptions.RESULT_FORMAT_JPEG,
                    GmsDocumentScannerOptions.RESULT_FORMAT_PDF,
                )
                .setScannerMode(GmsDocumentScannerOptions.SCANNER_MODE_FULL)
                .build()
            val scanner = GmsDocumentScanning.getClient(options)
            scanner.getStartScanIntent(activity)
                .addOnSuccessListener { intentSender ->
                    scannerLauncher.launch(IntentSenderRequest.Builder(intentSender).build())
                }
                .addOnFailureListener { err ->
                    scope.launch {
                        snackbarHostState.showSnackbar(
                            err.message ?: "Unable to start ML Kit Document Scanner",
                        )
                    }
                }
        }
    }

    // 3. SAF Save (CreateDocument) for long-press on ABC / MusicXML / GABC / MIDI
    val createDocLauncher = rememberLauncherForActivityResult(
        contract = CreateTypedDocumentContract(),
    ) { destUri ->
        val fmt = pendingSaveFormat ?: return@rememberLauncherForActivityResult
        pendingSaveFormat = null
        if (destUri == null) return@rememberLauncherForActivityResult

        scope.launch {
            val writeResult = saveExportToUri(context, viewModel, fmt, destUri)
            writeResult.onSuccess {
                snackbarHostState.showSnackbar("Saved ${fmt.label} file")
            }.onFailure { err ->
                snackbarHostState.showSnackbar("Save failed: ${err.message ?: "unknown error"}")
            }
        }
    }

    // 4. Paste Image from Clipboard
    val pasteFromClipboard: () -> Unit = {
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        val clip = clipboard.primaryClip
        val uris = mutableListOf<Uri>()
        if (clip != null) {
            for (i in 0 until clip.itemCount) {
                val uri = clip.getItemAt(i).uri
                if (uri != null) {
                    val mime = context.contentResolver.getType(uri)?.lowercase().orEmpty()
                    if (mime.startsWith("image/") || mime == "application/pdf" ||
                        clip.description.hasMimeType("image/*")
                    ) {
                        uris.add(uri)
                    }
                }
            }
        }
        if (uris.isNotEmpty()) {
            viewModel.importUris(uris, fromCamera = false, titleHint = "Clipboard Score")
        } else {
            scope.launch {
                snackbarHostState.showSnackbar("No image or PDF found on clipboard")
            }
        }
    }

    // 5. Short tap & Long press format actions
    val onTapFormat: (ExportFormat) -> Unit = { format ->
        scope.launch {
            when (format) {
                ExportFormat.ABC, ExportFormat.MUSICXML, ExportFormat.GABC -> {
                    viewModel.getExportText(format).onSuccess { text ->
                        val clipboard =
                            context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                        clipboard.setPrimaryClip(ClipData.newPlainText(format.label, text))
                        snackbarHostState.showSnackbar("Copied ${format.label} to clipboard")
                    }.onFailure { err ->
                        snackbarHostState.showSnackbar(
                            "Export failed: ${err.message ?: "unknown error"}",
                        )
                    }
                }
                ExportFormat.MIDI -> {
                    viewModel.getExportMidiBytes().onSuccess { bytes ->
                        val shareOk = shareMidiBytes(context, bytes, uiState.sourceTitle)
                        if (!shareOk) {
                            snackbarHostState.showSnackbar("Unable to share MIDI file")
                        }
                    }.onFailure { err ->
                        snackbarHostState.showSnackbar(
                            "MIDI export failed: ${err.message ?: "unknown error"}",
                        )
                    }
                }
            }
        }
    }

    val onHoldFormat: (ExportFormat) -> Unit = { format ->
        pendingSaveFormat = format
        val baseName = sanitizeFilename(uiState.score?.title ?: uiState.sourceTitle)
        createDocLauncher.launch(
            CreateDocRequest(
                mimeType = format.mimeType,
                filename = "$baseName.${format.extension}",
            ),
        )
    }

    Scaffold(
        snackbarHost = { SnackbarHost(snackbarHostState) },
        topBar = {
            Column {
                TopAppBar(
                    title = {
                        Column {
                            Text(
                                text = "Simple Music Reader",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            val subtitle = uiState.score?.let {
                                "${it.title} \u2022 ${it.notation.uppercase()}"
                            } ?: "Offline OMR & Score Player"
                            Text(
                                text = subtitle,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    },
                    actions = {
                        IconButton(onClick = launchCameraScan) {
                            Icon(
                                imageVector = Icons.Rounded.DocumentScanner,
                                contentDescription = "Scan with Camera",
                            )
                        }
                        IconButton(
                            onClick = {
                                openDocsLauncher.launch(arrayOf("image/*", "application/pdf"))
                            },
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.FolderOpen,
                                contentDescription = "Import File or Photo",
                            )
                        }
                        IconButton(onClick = pasteFromClipboard) {
                            Icon(
                                imageVector = Icons.Rounded.ContentPaste,
                                contentDescription = "Paste Image from Clipboard",
                            )
                        }
                        IconButton(onClick = { showDiagnostics = true }) {
                            Icon(
                                imageVector = Icons.Rounded.Analytics,
                                contentDescription = "Diagnostics & Options",
                            )
                        }
                    },
                )

                // Compact Mode Selector bar (Auto / SATB / Chant)
                Surface(
                    tonalElevation = 1.dp,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 12.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        SingleChoiceSegmentedButtonRow {
                            RecognitionPreset.entries.forEachIndexed { idx, preset ->
                                SegmentedButton(
                                    selected = uiState.preset == preset,
                                    onClick = { viewModel.setPreset(preset) },
                                    shape = SegmentedButtonDefaults.itemShape(
                                        index = idx,
                                        count = RecognitionPreset.entries.size,
                                    ),
                                ) {
                                    Text(
                                        text = preset.label,
                                        style = MaterialTheme.typography.labelMedium,
                                    )
                                }
                            }
                        }

                        if (uiState.selectedEventId != null) {
                            Surface(
                                shape = RoundedCornerShape(12.dp),
                                color = MaterialTheme.colorScheme.secondaryContainer,
                            ) {
                                Text(
                                    text = uiState.selectedEventId.orEmpty(),
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                                )
                            }
                        }
                    }
                }

                AnimatedVisibility(visible = uiState.isProcessing) {
                    Column(modifier = Modifier.fillMaxWidth()) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        if (uiState.processingMessage.isNotBlank()) {
                            Text(
                                text = uiState.processingMessage,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .background(MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.4f))
                                    .padding(horizontal = 12.dp, vertical = 4.dp),
                            )
                        }
                    }
                }
            }
        },
        bottomBar = {
            FormatActionBar(
                enabled = uiState.score != null && !uiState.isProcessing,
                onTapFormat = onTapFormat,
                onHoldFormat = onHoldFormat,
            )
        },
    ) { innerPadding ->
        SplitWorkspaceContent(
            uiState = uiState,
            webCommands = viewModel.webCommands,
            onScanClick = launchCameraScan,
            onImportClick = { openDocsLauncher.launch(arrayOf("image/*", "application/pdf")) },
            onPasteClick = pasteFromClipboard,
            onSelectPage = viewModel::selectPage,
            onToggleOverlay = viewModel::setShowOverlay,
            onWebReady = viewModel::onWebViewReady,
            onNoteSelected = viewModel::onNoteSelectedFromWeb,
            onApplyEdit = viewModel::applyEditFromWeb,
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        )
    }

    if (showDiagnostics) {
        DiagnosticsSheet(
            score = uiState.score,
            pageCount = uiState.sourceBitmaps.size,
            cameraMode = uiState.cameraMode,
            lyricsMode = uiState.lyricsMode,
            onToggleCameraMode = viewModel::setCameraMode,
            onSelectLyricsMode = viewModel::setLyricsMode,
            onDismiss = { showDiagnostics = false },
        )
    }
}

@Composable
private fun SplitWorkspaceContent(
    uiState: ScoreUiState,
    webCommands: SharedFlow<WebViewCommand>,
    onScanClick: () -> Unit,
    onImportClick: () -> Unit,
    onPasteClick: () -> Unit,
    onSelectPage: (Int) -> Unit,
    onToggleOverlay: (Boolean) -> Unit,
    onWebReady: () -> Unit,
    onNoteSelected: (String, String) -> Unit,
    onApplyEdit: (String) -> Unit,
    modifier: Modifier = Modifier,
) {
    if (uiState.sourceBitmaps.isEmpty()) {
        EmptyScoreState(
            onScanClick = onScanClick,
            onImportClick = onImportClick,
            onPasteClick = onPasteClick,
            modifier = modifier,
        )
        return
    }

    var topFraction by remember { mutableFloatStateOf(0.42f) }
    var isTopCollapsed by remember { mutableStateOf(false) }
    val density = LocalDensity.current

    BoxWithConstraints(modifier = modifier) {
        val totalHeightPx = with(density) { maxHeight.toPx().coerceAtLeast(1f) }
        val dividerHeight = 28.dp

        Column(modifier = Modifier.fillMaxSize()) {
            if (!isTopCollapsed) {
                SourceImagePane(
                    sourceBitmaps = uiState.sourceBitmaps,
                    overlayBitmaps = uiState.overlayBitmaps,
                    currentPageIndex = uiState.currentPageIndex,
                    showOverlay = uiState.showOverlay,
                    highlightedBbox = uiState.highlightedBbox,
                    onSelectPage = onSelectPage,
                    onToggleOverlay = onToggleOverlay,
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(topFraction),
                )
            }

            // Resizable / collapsible divider bar
            Surface(
                tonalElevation = 3.dp,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(dividerHeight)
                    .pointerInput(totalHeightPx) {
                        detectVerticalDragGestures { change, dragAmount ->
                            change.consume()
                            if (isTopCollapsed && dragAmount > 6f) {
                                isTopCollapsed = false
                            }
                            topFraction = (topFraction + dragAmount / totalHeightPx)
                                .coerceIn(0.20f, 0.72f)
                        }
                    },
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(horizontal = 12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Text(
                        text = if (isTopCollapsed) "Source Page (hidden)" else "Source Page",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    Box(
                        modifier = Modifier
                            .width(42.dp)
                            .height(4.dp)
                            .background(
                                color = MaterialTheme.colorScheme.outline,
                                shape = RoundedCornerShape(2.dp),
                            ),
                    )

                    IconButton(
                        onClick = { isTopCollapsed = !isTopCollapsed },
                        modifier = Modifier.size(28.dp),
                    ) {
                        Icon(
                            imageVector = if (isTopCollapsed) {
                                Icons.Rounded.ExpandMore
                            } else {
                                Icons.Rounded.ExpandLess
                            },
                            contentDescription = if (isTopCollapsed) "Expand source page" else "Collapse source page",
                        )
                    }
                }
            }

            ScoreWebView(
                webAssetsPresent = uiState.webAssetsPresent,
                score = uiState.score,
                webCommands = webCommands,
                onReady = onWebReady,
                onNoteSelected = onNoteSelected,
                onApplyEdit = onApplyEdit,
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(if (isTopCollapsed) 1f else (1f - topFraction)),
            )
        }
    }
}

@Composable
private fun EmptyScoreState(
    onScanClick: () -> Unit,
    onImportClick: () -> Unit,
    onPasteClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Surface(
            shape = RoundedCornerShape(20.dp),
            color = MaterialTheme.colorScheme.primaryContainer,
            modifier = Modifier.size(72.dp),
        ) {
            Box(contentAlignment = Alignment.Center) {
                Icon(
                    imageVector = Icons.Rounded.MusicNote,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onPrimaryContainer,
                    modifier = Modifier.size(38.dp),
                )
            }
        }

        Spacer(Modifier.height(16.dp))
        Text(
            text = "Scan or Import Sheet Music",
            style = MaterialTheme.typography.headlineSmall,
            fontWeight = FontWeight.SemiBold,
            textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(8.dp))
        Text(
            text = "Recognize modern hymns, SATB scores, and Gregorian chant offline with on-device OMR and ML Kit lyrics OCR.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )

        Spacer(Modifier.height(24.dp))
        Button(
            onClick = onScanClick,
            modifier = Modifier.fillMaxWidth(0.8f),
        ) {
            Icon(Icons.Rounded.DocumentScanner, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text("Scan with Camera")
        }

        Spacer(Modifier.height(10.dp))
        FilledTonalButton(
            onClick = onImportClick,
            modifier = Modifier.fillMaxWidth(0.8f),
        ) {
            Icon(Icons.Rounded.FolderOpen, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text("Import PDF or Photo")
        }

        Spacer(Modifier.height(10.dp))
        OutlinedButton(
            onClick = onPasteClick,
            modifier = Modifier.fillMaxWidth(0.8f),
        ) {
            Icon(Icons.Rounded.ContentPaste, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text("Paste from Clipboard")
        }
    }
}

private suspend fun saveExportToUri(
    context: Context,
    viewModel: ScoreViewModel,
    format: ExportFormat,
    destUri: Uri,
): Result<Unit> {
    return runCatching {
        val bytes: ByteArray = when (format) {
            ExportFormat.MIDI -> viewModel.getExportMidiBytes().getOrThrow()
            ExportFormat.ABC, ExportFormat.MUSICXML, ExportFormat.GABC ->
                viewModel.getExportText(format).getOrThrow().toByteArray(Charsets.UTF_8)
        }
        withContext(Dispatchers.IO) {
            context.contentResolver.openOutputStream(destUri)?.use { out ->
                out.write(bytes)
                out.flush()
            } ?: error("Cannot open output stream for $destUri")
        }
    }
}

private fun shareMidiBytes(context: Context, bytes: ByteArray, title: String): Boolean {
    return try {
        val exportsDir = File(context.cacheDir, "exports").apply { mkdirs() }
        val file = File(exportsDir, "${sanitizeFilename(title)}.mid")
        file.writeBytes(bytes)
        val uri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.fileprovider",
            file,
        )
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/midi"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "$title.mid")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(shareIntent, "Share MIDI"))
        true
    } catch (_: Exception) {
        false
    }
}

private fun sanitizeFilename(raw: String): String {
    val cleaned = raw.trim().replace(Regex("[^A-Za-z0-9._-]+"), "_").trim('_')
    return cleaned.ifBlank { "score" }
}
