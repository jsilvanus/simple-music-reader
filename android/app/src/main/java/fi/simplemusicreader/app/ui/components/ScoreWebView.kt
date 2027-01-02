package fi.simplemusicreader.app.ui.components

import android.annotation.SuppressLint
import android.graphics.Color as AndroidColor
import android.os.Handler
import android.os.Looper
import android.view.ViewGroup
import android.webkit.JavascriptInterface
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.annotation.Keep
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.webkit.WebViewAssetLoader
import fi.simplemusicreader.app.model.ScorePayload
import fi.simplemusicreader.app.ui.WebViewCommand
import kotlinx.coroutines.flow.SharedFlow
import org.json.JSONObject

private const val SCORE_ASSET_URL = "https://appassets.androidplatform.net/assets/web/index.html"

@Keep
class AndroidBridge(
    private val mainHandler: Handler,
    private val onReadyCallback: () -> Unit,
    private val onNoteSelectedCallback: (eventId: String, bboxJson: String) -> Unit,
    private val onApplyEditCallback: (opJson: String) -> Unit,
    private val onRequestRenameCallback: () -> Unit,
) {
    @Keep
    @JavascriptInterface
    fun onReady() {
        mainHandler.post { onReadyCallback() }
    }

    @Keep
    @JavascriptInterface
    fun onNoteSelected(eventId: String, bboxJson: String) {
        mainHandler.post { onNoteSelectedCallback(eventId, bboxJson) }
    }

    @Keep
    @JavascriptInterface
    fun applyEdit(opJson: String) {
        mainHandler.post { onApplyEditCallback(opJson) }
    }

    @Keep
    @JavascriptInterface
    fun onRequestRename() {
        mainHandler.post { onRequestRenameCallback() }
    }
}

@SuppressLint("SetJavaScriptEnabled")
@Composable
fun ScoreWebView(
    webAssetsPresent: Boolean,
    score: ScorePayload?,
    webCommands: SharedFlow<WebViewCommand>,
    onReady: () -> Unit,
    onDisposed: () -> Unit,
    onNoteSelected: (eventId: String, bboxJson: String) -> Unit,
    onApplyEdit: (opJson: String) -> Unit,
    onRequestRename: () -> Unit = {},
    modifier: Modifier = Modifier,
    darkTheme: Boolean = isSystemInDarkTheme(),
) {
    val mainHandler = remember { Handler(Looper.getMainLooper()) }

    val webViewHolder = remember {
        object {
            var webView: WebView? = null
        }
    }

    LaunchedEffect(darkTheme) {
        val wv = webViewHolder.webView ?: return@LaunchedEffect
        wv.setBackgroundColor(if (darkTheme) AndroidColor.parseColor("#0B1510") else AndroidColor.parseColor("#F5FAF7"))
        wv.evaluateJavascript(
            "window.MusicApp && window.MusicApp.setTheme && window.MusicApp.setTheme($darkTheme);",
            null,
        )
    }

    LaunchedEffect(webCommands) {
        webCommands.collect { cmd ->
            val wv = webViewHolder.webView ?: return@collect
            when (cmd) {
                is WebViewCommand.LoadScore -> {
                    val quoted = JSONObject.quote(cmd.rawJson)
                    wv.evaluateJavascript(
                        "window.MusicApp && window.MusicApp.setTheme && window.MusicApp.setTheme($darkTheme);" +
                            "window.MusicApp && window.MusicApp.loadScore && window.MusicApp.loadScore($quoted);",
                        null,
                    )
                }
                is WebViewCommand.UpdateScore -> {
                    val quoted = JSONObject.quote(cmd.rawJson)
                    wv.evaluateJavascript(
                        "window.MusicApp && window.MusicApp.updateScore && window.MusicApp.updateScore($quoted);",
                        null,
                    )
                }
                is WebViewCommand.SetTheme -> {
                    wv.evaluateJavascript(
                        "window.MusicApp && window.MusicApp.setTheme && window.MusicApp.setTheme(${cmd.isDark});",
                        null,
                    )
                }
            }
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            onDisposed()
            webViewHolder.webView?.apply {
                removeJavascriptInterface("AndroidBridge")
                stopLoading()
                destroy()
            }
            webViewHolder.webView = null
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        if (webAssetsPresent) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    val assetLoader = WebViewAssetLoader.Builder()
                        .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(ctx))
                        .build()

                    WebView(ctx).apply {
                        layoutParams = ViewGroup.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.MATCH_PARENT,
                        )
                        settings.javaScriptEnabled = true
                        settings.domStorageEnabled = true
                        settings.mediaPlaybackRequiresUserGesture = false
                        settings.allowFileAccess = false
                        settings.allowContentAccess = false
                        setBackgroundColor(
                            if (darkTheme) AndroidColor.parseColor("#0B1510") else AndroidColor.parseColor("#F5FAF7"),
                        )

                        webViewClient = object : WebViewClient() {
                            override fun shouldInterceptRequest(
                                view: WebView,
                                request: WebResourceRequest,
                            ): WebResourceResponse? {
                                return assetLoader.shouldInterceptRequest(request.url)
                            }

                            override fun onPageFinished(view: WebView, url: String?) {
                                super.onPageFinished(view, url)
                                view.evaluateJavascript(
                                    "window.MusicApp && window.MusicApp.setTheme && window.MusicApp.setTheme($darkTheme);",
                                    null,
                                )
                            }
                        }

                        addJavascriptInterface(
                            AndroidBridge(
                                mainHandler = mainHandler,
                                onReadyCallback = {
                                    evaluateJavascript(
                                        "window.MusicApp && window.MusicApp.setTheme && window.MusicApp.setTheme($darkTheme);",
                                        null,
                                    )
                                    onReady()
                                },
                                onNoteSelectedCallback = onNoteSelected,
                                onApplyEditCallback = onApplyEdit,
                                onRequestRenameCallback = onRequestRename,
                            ),
                            "AndroidBridge",
                        )

                        webViewHolder.webView = this
                        loadUrl(SCORE_ASSET_URL)
                    }
                },
            )
        } else {
            Surface(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(16.dp),
                shape = MaterialTheme.shapes.medium,
                tonalElevation = 2.dp,
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(20.dp),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text(
                        text = if (score != null) {
                            "${score.title} (${score.notation.uppercase()})"
                        } else {
                            "Simur Score Player Ready"
                        },
                        style = MaterialTheme.typography.titleMedium,
                        textAlign = TextAlign.Center,
                    )
                    Spacer(Modifier.height(8.dp))
                    Text(
                        text = if (score != null) {
                            "Recognized ${score.voicesCount.coerceAtLeast(1)} voice(s), ${score.events.size} events. " +
                                "Web player assets (assets/web/index.html) are not bundled in this build yet; " +
                                "you can inspect overlays above and copy or save ABC, MusicXML, GABC, or MIDI below."
                        } else {
                            "Waiting for web player bundle (assets/web/index.html). " +
                                "Scan, import, or paste a score above to run offline OMR."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        textAlign = TextAlign.Center,
                    )
                }
            }
        }
    }
}
