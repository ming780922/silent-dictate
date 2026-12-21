package app.silentdictate.training

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import app.silentdictate.Prefs
import app.silentdictate.R
import app.silentdictate.lips.Frames
import app.silentdictate.lips.MouthAnalyzer
import app.silentdictate.util.Palette
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Record mode for personal fine-tuning: shows a sentence, the user holds the
 * button and mouths it silently, and the mouth crops (the same ones dictation
 * feeds the model) are saved with the sentence as the correct text.
 */
class RecordActivity : AppCompatActivity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val main = Handler(Looper.getMainLooper())
    private lateinit var store: TrainingStore
    private val prompts = Sentences.ZH_TW

    private lateinit var countView: TextView
    private lateinit var preview: ImageView
    private lateinit var faceHint: TextView
    private lateinit var prompt: EditText
    private lateinit var hold: Button
    private lateinit var message: TextView
    private lateinit var undo: Button
    private lateinit var export: Button

    private var provider: ProcessCameraProvider? = null
    private var analyzer: MouthAnalyzer? = null
    private val analyzerExecutor = Executors.newSingleThreadExecutor()

    private val collecting = AtomicBoolean(false)
    private val frames = ArrayList<Frames.Timed>()
    @Volatile private var faceVisible = false
    private var previewTick = 0

    private val exportZip =
        registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
            if (uri == null) return@registerForActivityResult
            scope.launch {
                val ok = withContext(Dispatchers.IO) {
                    try {
                        contentResolver.openOutputStream(uri)?.use { store.exportZip(it) } != null
                    } catch (t: Throwable) {
                        Log.w(TAG, "export failed", t)
                        false
                    }
                }
                show(if (ok) "已匯出 ${store.count()} 句。把這個 .zip 拿去訓練（見 tools/personalize/README）。" else "匯出失敗，請再試一次", !ok)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = TrainingStore(this, Prefs.LANG_ZH)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(buildUi())
        showPrompt()
        refreshCount()
    }

    override fun onStart() {
        super.onStart()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            bindCamera()
        } else {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), REQ_CAMERA)
        }
    }

    override fun onStop() {
        super.onStop()
        collecting.set(false)
        synchronized(frames) { frames.clear() }
        unbindCamera()
    }

    override fun onDestroy() {
        super.onDestroy()
        analyzerExecutor.shutdown()
        scope.cancel()
    }

    @Deprecated("Deprecated in Java")
    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_CAMERA) {
            if (grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) bindCamera()
            else show("需要相機權限才能錄製", true)
        }
    }

    // ---------------------------------------------------------------- camera

    private fun bindCamera() {
        if (provider != null) return
        scope.launch {
            try {
                val p = withContext(Dispatchers.IO) { ProcessCameraProvider.getInstance(this@RecordActivity).get() }
                val a = MouthAnalyzer(
                    outW = SIZE,
                    outH = SIZE,
                    // identity normalisation: frames come out as gray levels 0..255
                    mean = 0f,
                    std = 1f / 255f,
                    onFrame = { frame, ts -> onFrame(frame, ts) },
                    onFacePresence = { visible -> main.post { setFace(visible) } },
                )
                val useCase = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                useCase.setAnalyzer(analyzerExecutor, a)
                val selector = when {
                    p.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA) -> CameraSelector.DEFAULT_FRONT_CAMERA
                    else -> CameraSelector.DEFAULT_BACK_CAMERA
                }
                p.unbindAll()
                p.bindToLifecycle(this@RecordActivity, selector, useCase)
                provider = p
                analyzer = a
            } catch (t: Throwable) {
                Log.w(TAG, "camera bind failed", t)
                show("無法開啟相機", true)
            }
        }
    }

    private fun unbindCamera() {
        try {
            provider?.unbindAll()
        } catch (_: Throwable) {
        }
        provider = null
        analyzer?.release()
        analyzer = null
    }

    /** Analyzer thread. */
    private fun onFrame(frame: FloatArray, ts: Long) {
        if (collecting.get()) {
            synchronized(frames) {
                frames.add(Frames.Timed(ts, frame))
                val span = ts - frames.first().timestampNs
                if (span >= MAX_SECONDS * 1_000_000_000L) main.post { endHold(auto = true) }
            }
        }
        // a few previews a second are enough to check framing
        if (previewTick++ % 3 == 0) {
            val px = IntArray(frame.size) {
                val g = frame[it].roundToInt().coerceIn(0, 255)
                (0xFF shl 24) or (g shl 16) or (g shl 8) or g
            }
            val bmp = Bitmap.createBitmap(px, SIZE, SIZE, Bitmap.Config.ARGB_8888)
            main.post { preview.setImageBitmap(bmp) }
        }
    }

    private fun setFace(visible: Boolean) {
        faceVisible = visible
        faceHint.text = if (visible) "看得到你的嘴 ✓" else "看不到臉：正對鏡頭、光線充足"
        faceHint.setTextColor(if (visible) Palette.textSecondary else Palette.danger)
    }

    // ---------------------------------------------------------------- recording

    private fun beginHold() {
        if (provider == null) {
            show("相機還沒準備好", true)
            return
        }
        if (prompt.text.isBlank()) {
            show("先輸入要念的句子", true)
            return
        }
        prompt.clearFocus()
        synchronized(frames) { frames.clear() }
        collecting.set(true)
        hold.text = "錄製中… 念完放開"
        hold.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        show("無聲地、用平常說話的速度念出句子", false)
    }

    private fun endHold(auto: Boolean = false) {
        if (!collecting.getAndSet(false)) return
        hold.text = HOLD_LABEL
        val raw = synchronized(frames) { frames.toList().also { frames.clear() } }
        val captured = Frames.resample(raw)
        if (captured.size < MIN_FRAMES) {
            show(if (faceVisible) "太短了，按住久一點" else "看不到你的臉，請正對鏡頭", true)
            return
        }
        val text = prompt.text.toString().trim()
        scope.launch {
            val clip = withContext(Dispatchers.IO) {
                store.save(text, captured.map { toBytes(it) }, SIZE, SIZE)
            }
            val secs = "%.1f".format(clip.frames / TrainingStore.FPS.toFloat())
            show(
                (if (auto) "已到 ${MAX_SECONDS} 秒上限，自動停止。" else "") +
                    "已存：「$text」（$secs 秒）",
                false,
            )
            store.promptIndex = store.promptIndex + 1
            showPrompt()
            refreshCount()
        }
    }

    private fun toBytes(frame: FloatArray): ByteArray =
        ByteArray(frame.size) { frame[it].roundToInt().coerceIn(0, 255).toByte() }

    private fun showPrompt() {
        prompt.setText(prompts[store.promptIndex.mod(prompts.size)])
    }

    private fun refreshCount() {
        val n = store.count()
        val secs = store.seconds()
        countView.text = "已錄 $n 句 · %.0f 秒".format(secs) +
            when {
                n < 50 -> " · 建議至少 100 句"
                n < 100 -> " · 再錄 ${100 - n} 句就能開始訓練"
                else -> " · 可以訓練了，錄越多越準"
            }
        undo.isEnabled = n > 0
        export.isEnabled = n > 0
    }

    private fun show(text: String, error: Boolean) {
        message.text = text
        message.setTextColor(if (error) Palette.danger else Palette.textSecondary)
    }

    // ---------------------------------------------------------------- UI

    @SuppressLint("ClickableViewAccessibility")
    private fun buildUi(): View {
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(24), dp(20), dp(24))
        }
        col.addView(text("個人化訓練錄製", 22f, Palette.textPrimary, bold = true))
        col.addView(
            text(
                "畫面會出現一句話，按住下方按鈕、無聲念出，放開就存檔。錄的是和輸入法一模一樣的嘴部畫面，只存在這支手機，匯出後才會離開。",
                13.5f, Palette.textSecondary,
            ).apply { setPadding(0, dp(6), 0, 0) }
        )
        countView = text("", 13.5f, Palette.textPrimary).apply { setPadding(0, dp(12), 0, 0) }
        col.addView(countView)

        preview = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            background = GradientDrawable().apply {
                setColor(Palette.surface)
                cornerRadius = dp(12).toFloat()
            }
            clipToOutline = true
        }
        col.addView(preview, LinearLayout.LayoutParams(dp(168), dp(168)).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            topMargin = dp(16)
        })
        faceHint = text("正在開啟相機…", 12.5f, Palette.textSecondary).apply { gravity = Gravity.CENTER }
        col.addView(faceHint, matchWrap().apply { topMargin = dp(6) })

        col.addView(text("請無聲念出（可以直接修改成你常打的句子）", 12f, Palette.textFaint).apply {
            setPadding(0, dp(18), 0, dp(4))
        })
        prompt = EditText(this, null, 0, R.style.Input).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f)
            setTextColor(Palette.textPrimary)
            minLines = 1
            maxLines = 3
        }
        col.addView(prompt, matchWrap())

        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val skip = button("換一句", primary = false) {
            store.promptIndex = store.promptIndex + 1
            showPrompt()
        }
        undo = button("刪除上一句", primary = false) {
            scope.launch {
                val c = withContext(Dispatchers.IO) { store.deleteLast() }
                show(if (c != null) "已刪除：「${c.text}」" else "沒有可以刪的", c == null)
                refreshCount()
            }
        }
        row.addView(skip, wrapWrap().apply { marginEnd = dp(10) })
        row.addView(undo, wrapWrap())
        col.addView(row, matchWrap().apply { topMargin = dp(12) })

        hold = Button(this, null, 0, R.style.Button_Primary).apply {
            text = HOLD_LABEL
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            setOnTouchListener { v, e ->
                when (e.actionMasked) {
                    MotionEvent.ACTION_DOWN -> { beginHold(); v.isPressed = true }
                    MotionEvent.ACTION_UP -> { endHold(); v.isPressed = false }
                    MotionEvent.ACTION_CANCEL -> {
                        collecting.set(false); hold.text = HOLD_LABEL; v.isPressed = false
                    }
                }
                true
            }
        }
        col.addView(hold, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, dp(72)).apply {
            topMargin = dp(20)
        })
        message = text("", 13.5f, Palette.textSecondary).apply { setPadding(0, dp(10), 0, 0) }
        col.addView(message, matchWrap())

        val bottom = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        export = button("匯出錄音 (.zip)", primary = false) {
            exportZip.launch("silent-dictate-training-zh.zip")
        }
        val wipe = button("全部刪除", primary = false) {
            AlertDialog.Builder(this)
                .setTitle("刪除全部錄音？")
                .setMessage("${store.count()} 句錄音會從手機刪除，無法復原。")
                .setPositiveButton("刪除") { _, _ ->
                    store.wipe()
                    showPrompt()
                    refreshCount()
                    show("已全部刪除", false)
                }
                .setNegativeButton("取消", null)
                .show()
        }
        bottom.addView(export, wrapWrap().apply { marginEnd = dp(10) })
        bottom.addView(wipe, wrapWrap())
        col.addView(bottom, matchWrap().apply { topMargin = dp(28) })
        col.addView(
            text(
                "小提示：每次錄 10 分鐘左右、光線和平常用輸入法時一樣、手機拿在平常的位置。錄到 100～300 句後匯出，用 tools/personalize 裡的腳本訓練，再到設定頁「Use your own model (.zip)」匯入新模型。",
                12f, Palette.textFaint,
            ).apply { setPadding(0, dp(14), 0, 0) }
        )

        return ScrollView(this).apply {
            setBackgroundColor(Palette.bg)
            addView(col)
        }
    }

    private fun text(s: String, sp: Float, color: Int, bold: Boolean = false) = TextView(this).apply {
        text = s
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        setTextColor(color)
        if (bold) typeface = android.graphics.Typeface.create("sans-serif-medium", android.graphics.Typeface.NORMAL)
    }

    private fun button(label: String, primary: Boolean, onClick: () -> Unit) =
        Button(this, null, 0, if (primary) R.style.Button_Primary else R.style.Button_Secondary).apply {
            text = label
            setOnClickListener { onClick() }
        }

    private fun matchWrap() =
        LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT)

    private fun wrapWrap() =
        LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT)

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).roundToInt()

    companion object {
        private const val TAG = "SilentDictate"
        private const val REQ_CAMERA = 11
        /** Mouth crop size of the Chinese model (CNVSRC 2025: 88 x 88). */
        const val SIZE = 88
        private const val MIN_FRAMES = 12
        /** The phone reads ≤7 s pieces; sentences for training stay within one. */
        private const val MAX_SECONDS = 7
        private const val HOLD_LABEL = "按住，無聲念出"
    }
}
