package app.silentdictate.ime

import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.ViewGroup
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.TextView
import app.silentdictate.util.Palette

/**
 * A row of dictation suggestions shown above the mic button. The most likely
 * one is already in the text field (underlined, not committed); tapping any
 * chip commits that one instead, and ✕ throws the dictation away.
 */
class CandidateBar(context: Context) : HorizontalScrollView(context) {

    interface Listener {
        fun onPick(index: Int)
        fun onDiscard()
    }

    var listener: Listener? = null

    private val row = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        val pad = dp(8f).toInt()
        setPadding(pad, 0, pad, 0)
    }

    init {
        isHorizontalScrollBarEnabled = false
        overScrollMode = OVER_SCROLL_NEVER
        setBackgroundColor(Palette.bg)
        addView(row, LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.MATCH_PARENT))
    }

    fun show(options: List<String>) {
        row.removeAllViews()
        options.forEachIndexed { i, text ->
            row.addView(chip(text, emphasised = i == 0) { listener?.onPick(i) })
        }
        row.addView(chip("✕", emphasised = false, quiet = true) { listener?.onDiscard() })
        scrollTo(0, 0)
        visibility = VISIBLE
    }

    fun hide() {
        row.removeAllViews()
        visibility = GONE
    }

    private fun chip(text: String, emphasised: Boolean, quiet: Boolean = false, onTap: () -> Unit) =
        TextView(context).apply {
            this.text = text
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            maxWidth = (resources.displayMetrics.widthPixels * 0.8f).toInt()
            typeface = if (emphasised) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
            setTextColor(
                when {
                    emphasised -> Palette.bg
                    quiet -> Palette.textSecondary
                    else -> Palette.textPrimary
                }
            )
            background = GradientDrawable().apply {
                cornerRadius = dp(16f)
                setColor(if (emphasised) Palette.textPrimary else Palette.keyBg)
            }
            val h = dp(14f).toInt()
            val v = dp(7f).toInt()
            setPadding(h, v, h, v)
            gravity = Gravity.CENTER
            isClickable = true
            setOnClickListener {
                performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
                onTap()
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply { marginEnd = dp(6f).toInt() }
        }

    private fun dp(v: Float): Float = v * resources.displayMetrics.density
}
