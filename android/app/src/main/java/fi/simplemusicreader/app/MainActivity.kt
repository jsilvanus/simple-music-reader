package fi.simplemusicreader.app

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.IntentSenderRequest
import androidx.activity.result.contract.ActivityResultContract
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.isSystemInDarkTheme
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
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.core.content.IntentCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.google.mlkit.vision.documentscanner.GmsDocumentScannerOptions
import com.google.mlkit.vision.documentscanner.GmsDocumentScanning
import com.google.mlkit.vision.documentscanner.GmsDocumentScanningResult
import fi.simplemusicreader.app.input.ShakeToReportEffect
import fi.simplemusicreader.app.model.ExportFormat
import fi.simplemusicreader.app.model.RecognitionPreset
import fi.simplemusicreader.app.ui.ScoreUiState
import fi.simplemusicreader.app.ui.ScoreViewModel
import fi.simplemusicreader.app.ui.WebViewCommand
import fi.simplemusicreader.app.ui.components.DiagnosticsSheet
import fi.simplemusicreader.app.ui.components.FormatActionBar
import fi.simplemusicreader.app.ui.components.HomeScreen
import fi.simplemusicreader.app.ui.components.ProblemReportDialog
import fi.simplemusicreader.app.ui.components.RenameScoreDialog
import fi.simplemusicreader.app.ui.components.ScoreWebView
import fi.simplemusicreader.app.ui.components.SourceImagePane
import fi.simplemusicreader.app.ui.theme.SimurTheme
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
            SimurTheme {
                SimurAppScreen(viewModel = viewModel)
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

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class)
@Composable
fun SimurAppScreen(
    viewModel: ScoreViewModel,
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val snackbarHostState = remember { SnackbarHostState() }
    val darkTheme = isSystemInDarkTheme()

    var showDiagnostics by remember { mutableStateOf(false) }
    var showRenameActive by remember { mutableStateOf(false) }
    var showProblemReport by remember { mutableStateOf(false) }
    var shakeToReportEnabled by remember { mutableStateOf(true) }
    var pendingSaveFormat by remember { mutableStateOf<ExportFormat?>(null) }

    ShakeToReportEffect(
        enabled = shakeToReportEnabled && !showProblemReport && !showDiagnostics && !showRenameActive && !uiState.isProcessing,
        onShake = {
            haptics.performHapticFeedback(HapticFeedbackType.LongPress)
            showProblemReport = true
        },
    )

    BackHandler(enabled = !uiState.showHome) {
        viewModel.navigateHome()
    }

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
                        val shareOk = shareMidiBytes(
                            context = context,
                            bytes = bytes,
                            title = uiState.score?.title ?: uiState.sourceTitle,
                        )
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
        val baseName = "simur_${sanitizeFilename(uiState.score?.title ?: uiState.sourceTitle)}"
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
            if (uiState.showHome) {
                TopAppBar(
                    title = {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Image(
                                painter = painterResource(R.drawable.ic_simur_logo),
                                contentDescription = null,
                                modifier = Modifier
                                    .size(28.dp)
                                    .clip(RoundedCornerShape(7.dp)),
                            )
                            Spacer(Modifier.width(10.dp))
                            Text(
                                text = "Simur",
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                            )
                        }
                    },
                    actions = {
                        IconButton(onClick = { showDiagnostics = true }) {
                            Icon(
                                imageVector = Icons.Rounded.Analytics,
                                contentDescription = "Options & Licenses",
                            )
                        }
                    },
                )
            } else {
                Column {
                    TopAppBar(
                        navigationIcon = {
                            IconButton(onClick = viewModel::navigateHome) {
                                Icon(
                                    imageVector = Icons.Rounded.Home,
                                    contentDescription = "Home & Recents",
                                )
                            }
                        },
                        title = {
                            Column(
                                modifier = Modifier.combinedClickable(
                                    onClick = {},
                                    onLongClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                        showRenameActive = true
                                    },
                                ),
                            ) {
                                Text(
                                    text = "Simur",
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                                val subtitle = uiState.score?.let {
                                    "${it.title} \u2022 ${it.notation.uppercase()}"
                                } ?: uiState.sourceTitle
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

                    // Compact single-row bar: [ Auto | SATB | Chant ] + [ Original | OMR ]
                    Surface(
                        tonalElevation = 1.dp,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        val hasOverlay = uiState.overlayBitmaps.getOrNull(uiState.currentPageIndex) != null
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 8.dp, vertical = 4.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            SingleChoiceSegmentedButtonRow(
                                modifier = Modifier
                                    .weight(1.45f)
                                    .height(34.dp),
                            ) {
                                RecognitionPreset.entries.forEachIndexed { idx, preset ->
                                    SegmentedButton(
                                        selected = uiState.preset == preset,
                                        onClick = { viewModel.setPreset(preset) },
                                        icon = {},
                                        shape = SegmentedButtonDefaults.itemShape(
                                            index = idx,
                                            count = RecognitionPreset.entries.size,
                                        ),
                                    ) {
                                        Text(
                                            text = preset.label,
                                            style = MaterialTheme.typography.labelSmall,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                }
                            }

                            if (uiState.sourceBitmaps.isNotEmpty()) {
                                SingleChoiceSegmentedButtonRow(
                                    modifier = Modifier
                                        .weight(1.0f)
                                        .height(34.dp),
                                ) {
                                    SegmentedButton(
                                        selected = !uiState.showOverlay,
                                        onClick = { viewModel.setShowOverlay(false) },
                                        icon = {},
                                        shape = SegmentedButtonDefaults.itemShape(index = 0, count = 2),
                                    ) {
                                        Text(
                                            text = "Orig",
                                            style = MaterialTheme.typography.labelSmall,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
                                    SegmentedButton(
                                        selected = uiState.showOverlay,
                                        onClick = { viewModel.setShowOverlay(true) },
                                        enabled = hasOverlay,
                                        icon = {},
                                        shape = SegmentedButtonDefaults.itemShape(index = 1, count = 2),
                                    ) {
                                        Text(
                                            text = "OMR",
                                            style = MaterialTheme.typography.labelSmall,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis,
                                        )
                                    }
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
                                        .background(MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f))
                                        .padding(horizontal = 12.dp, vertical = 4.dp),
                                )
                            }
                        }
                    }
                }
            }
        },
        bottomBar = {
            if (!uiState.showHome) {
                FormatActionBar(
                    enabled = uiState.score != null && !uiState.isProcessing,
                    onTapFormat = onTapFormat,
                    onHoldFormat = onHoldFormat,
                )
            }
        },
    ) { innerPadding ->
        if (uiState.showHome) {
            HomeScreen(
                preset = uiState.preset,
                recents = uiState.recents,
                thumbnails = uiState.recentThumbnails,
                activeScoreTitle = uiState.score?.title,
                onSelectPreset = viewModel::setPreset,
                onScanClick = launchCameraScan,
                onImportClick = { openDocsLauncher.launch(arrayOf("image/*", "application/pdf")) },
                onPasteClick = pasteFromClipboard,
                onResumeActive = viewModel::resumeActiveScore,
                onOpenRecent = viewModel::openRecent,
                onRenameRecent = viewModel::renameRecent,
                onDeleteRecent = viewModel::deleteRecent,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding),
            )
        } else {
            SplitWorkspaceContent(
                uiState = uiState,
                webCommands = viewModel.webCommands,
                darkTheme = darkTheme,
                onSelectPage = viewModel::selectPage,
                onToggleOverlay = viewModel::setShowOverlay,
                onWebReady = viewModel::onWebViewReady,
                onWebDisposed = viewModel::onWebViewDisposed,
                onNoteSelected = viewModel::onNoteSelectedFromWeb,
                onApplyEdit = viewModel::applyEditFromWeb,
                onRequestRename = {
                    haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                    showRenameActive = true
                },
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding),
            )
        }
    }

    if (showRenameActive) {
        val currentTitle = uiState.score?.title ?: uiState.sourceTitle
        RenameScoreDialog(
            initialTitle = currentTitle,
            onConfirm = viewModel::renameActiveScore,
            onDismiss = { showRenameActive = false },
        )
    }

    if (showProblemReport) {
        val pageIdx = uiState.currentPageIndex.coerceIn(0, maxOf(0, uiState.sourceBitmaps.size - 1))
        ProblemReportDialog(
            sourceBitmap = if (!uiState.showHome) uiState.sourceBitmaps.getOrNull(pageIdx) else null,
            overlayBitmap = if (!uiState.showHome) uiState.overlayBitmaps.getOrNull(pageIdx) else null,
            pageIndex = pageIdx,
            score = if (!uiState.showHome) uiState.score else null,
            preset = uiState.preset,
            cameraMode = uiState.cameraMode,
            lyricsMode = uiState.lyricsMode,
            onCopyReport = { reportJson, summaryLabel ->
                val clipboard =
                    context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                clipboard.setPrimaryClip(ClipData.newPlainText("Simur Problem Report", reportJson))
                scope.launch {
                    snackbarHostState.showSnackbar(summaryLabel)
                }
            },
            onDismiss = { showProblemReport = false },
        )
    }

    if (showDiagnostics) {
        DiagnosticsSheet(
            score = uiState.score,
            pageCount = uiState.sourceBitmaps.size,
            cameraMode = uiState.cameraMode,
            lyricsMode = uiState.lyricsMode,
            shakeToReport = shakeToReportEnabled,
            canRerun = !uiState.showHome && uiState.sourcePagesPng.isNotEmpty() && !uiState.isProcessing,
            onToggleCameraMode = viewModel::setCameraMode,
            onSelectLyricsMode = viewModel::setLyricsMode,
            onToggleShakeToReport = { shakeToReportEnabled = it },
            onOpenProblemReport = { showProblemReport = true },
            onRerunRecognition = viewModel::rerunRecognition,
            onDismiss = { showDiagnostics = false },
        )
    }
}

@Composable
private fun SplitWorkspaceContent(
    uiState: ScoreUiState,
    webCommands: SharedFlow<WebViewCommand>,
    darkTheme: Boolean,
    onSelectPage: (Int) -> Unit,
    onToggleOverlay: (Boolean) -> Unit,
    onWebReady: () -> Unit,
    onWebDisposed: () -> Unit,
    onNoteSelected: (String, String) -> Unit,
    onApplyEdit: (String) -> Unit,
    onRequestRename: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var topFraction by remember { mutableFloatStateOf(0.30f) }
    var isTopCollapsed by remember { mutableStateOf(false) }
    val density = LocalDensity.current

    BoxWithConstraints(modifier = modifier) {
        val totalHeightPx = with(density) { maxHeight.toPx().coerceAtLeast(1f) }
        val dividerHeight = 24.dp

        Column(modifier = Modifier.fillMaxSize()) {
            if (!isTopCollapsed && uiState.sourceBitmaps.isNotEmpty()) {
                SourceImagePane(
                    sourceBitmaps = uiState.sourceBitmaps,
                    overlayBitmaps = uiState.overlayBitmaps,
                    pageDimensions = uiState.score?.pages.orEmpty(),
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

            if (uiState.sourceBitmaps.isNotEmpty()) {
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
            }

            ScoreWebView(
                webAssetsPresent = uiState.webAssetsPresent,
                score = uiState.score,
                webCommands = webCommands,
                onReady = onWebReady,
                onDisposed = onWebDisposed,
                onNoteSelected = onNoteSelected,
                onApplyEdit = onApplyEdit,
                onRequestRename = onRequestRename,
                darkTheme = darkTheme,
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(if (isTopCollapsed || uiState.sourceBitmaps.isEmpty()) 1f else (1f - topFraction)),
            )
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
        val fileName = "simur_${sanitizeFilename(title)}.mid"
        val file = File(exportsDir, fileName)
        file.writeBytes(bytes)
        val uri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.fileprovider",
            file,
        )
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "audio/midi"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, fileName)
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
