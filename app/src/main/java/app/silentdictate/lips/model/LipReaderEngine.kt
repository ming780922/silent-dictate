package app.silentdictate.lips.model

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.nio.FloatBuffer

/**
 * Runs an exported CTC visual speech recognition model with ONNX Runtime.
 *
 * Input contract (from config.json):
 *   input_shape : full tensor shape, e.g. [1, 29, 1, 88, 88]
 *   input_order : axis order string over n,c,t,h,w, e.g. "ntchw"
 *   mean / std  : pixel normalization (typical lip crops: 0.421 / 0.165)
 *
 * Frames arrive as gray, c,h,w per frame. If the model wants RGB, the gray
 * channel is replicated.
 */
class LipReaderEngine(private val context: Context) {

    data class Spec(
        val inputName: String,
        val outputName: String,
        val shape: List<Int>,
        val order: String,
        val mean: Float,
        val std: Float,
        val blankId: Int,
        val ignore: Set<String>,
        val fixedT: Int,
        val channels: Int,
        val width: Int,   // model input W
        val height: Int,  // model input H
    )

    sealed class Ready {
        data class Yes(val spec: Spec) : Ready()
        data class No(val message: String) : Ready()
    }

    @Volatile
    private var session: OrtSession? = null
    @Volatile
    private var spec: Spec? = null

    /** Loads the installed model, replacing any previous session. Call from IO. */
    fun prepare(dir: File = File(context.filesDir, "model")): Ready {
        close()
        spec = null
        val result = load(dir)
        if (result is Loaded.Ok) {
            session = result.session
            spec = result.spec
            vocab = result.vocab
            return Ready.Yes(result.spec)
        }
        return Ready.No((result as Loaded.Fail).message)
    }

    /**
     * Verifies a model directory without touching the live session: it must
     * load, and one dummy clip must run through it. Call from IO.
     */
    fun prepareFrom(dir: File): Ready {
        val result = load(dir)
        if (result is Loaded.Fail) return Ready.No(result.message)
        result as Loaded.Ok
        return try {
            val sp = result.spec
            val t = if (sp.fixedT > 0) sp.fixedT else 8
            val blank = List(t) { FloatArray(sp.width * sp.height) }
            vocab = result.vocab
            infer(result.session, sp, blank)
            Ready.Yes(sp)
        } catch (e: Exception) {
            Ready.No("Model loads but doesn’t run: ${e.message ?: e.javaClass.simpleName}")
        } finally {
            try {
                result.session.close()
            } catch (_: Exception) {
            }
        }
    }

    private sealed class Loaded {
        class Ok(val session: OrtSession, val spec: Spec, val vocab: List<String>) : Loaded()
        class Fail(val message: String) : Loaded()
    }

    private fun load(dir: File): Loaded {
        try {
            val onnx = File(dir, "model.onnx")
            val configFile = File(dir, "config.json")
            val vocabFile = File(dir, "vocab.txt")
            if (!onnx.exists() || !configFile.exists() || !vocabFile.exists()) {
                return Loaded.Fail("Lip model not installed")
            }

            val config = org.json.JSONObject(configFile.readText())
            val shape = buildList {
                val arr = config.getJSONArray("input_shape")
                for (i in 0 until arr.length()) add(arr.getInt(i))
            }
            val order = config.optString("input_order", "ntchw")
            if (order.length != shape.size || order.any { it !in "ncthw" }) {
                return Loaded.Fail("config.json: input_order doesn’t match input_shape")
            }
            fun dimOf(letter: Char): Int = shape[order.indexOf(letter)]
            val t = dimOf('t')
            val channels = dimOf('c')
            val h = dimOf('h')
            val w = dimOf('w')
            if (channels != 1 && channels != 3) return Loaded.Fail("config.json: model must take 1 or 3 channels")

            val spec = Spec(
                inputName = config.optString("input_name", "input"),
                outputName = config.optString("output_name", "output"),
                shape = shape,
                order = order,
                mean = (config.optDouble("mean", 0.421)).toFloat(),
                std = (config.optDouble("std", 0.165)).toFloat(),
                blankId = config.optInt("blank_id", 0),
                ignore = config.optJSONArray("ignore")?.let { arr ->
                    (0 until arr.length()).map { arr.getString(it) }.toSet()
                } ?: setOf("<pad>", "<unk>"),
                fixedT = if (t > 0) t else 0,
                channels = channels,
                width = w,
                height = h,
            )

            val env = OrtEnvironment.getEnvironment()
            // XNNPACK EP runs the quantized conv/attention kernels noticeably
            // faster than the plain CPU EP on ARM phones; if a build/device
            // rejects it, fall back to the plain CPU session unchanged.
            val newSession = try {
                OrtSession.SessionOptions().use { opts ->
                    opts.setIntraOpNumThreads(1)   // XNNPACK brings its own pool
                    opts.addXnnpack(mapOf("intra_op_num_threads" to "4"))
                    env.createSession(onnx.absolutePath, opts)
                }
            } catch (_: Throwable) {
                OrtSession.SessionOptions().use { opts ->
                    opts.setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(1, 4))
                    env.createSession(onnx.absolutePath, opts)
                }
            }
            val vocab = vocabFile.readLines().map { it.trimEnd('\n', '\r') }
            return Loaded.Ok(newSession, spec, vocab)
        } catch (e: Exception) {
            return Loaded.Fail("Model failed to load: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    fun ready(): Boolean = session != null && spec != null

    fun currentSpec(): Spec? = spec

    /**
     * Greedy CTC decode over the model logits.
     * [frames] - oldest-first gray frames, each FloatArray(h*w), already normalized.
     *
     * Fixed-length models (`t` baked into input_shape) get the clip in
     * consecutive windows, so a long sentence isn't truncated to the last second.
     */
    suspend fun transcribe(frames: List<FloatArray>): String =
        kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.Default) {
            val s = requireNotNull(session) { "engine not ready" }
            val sp = requireNotNull(spec)
            if (frames.isEmpty()) return@withContext ""
            synchronized(s) {
                windows(frames, sp).joinToString(" ") { w ->
                    CtcDecoder.toText(CtcDecoder.greedy(infer(s, sp, w), sp.blankId), vocab, sp.ignore)
                }
                    .replace(Regex("\\s+"), " ")
                    .trim()
            }
        }

    /**
     * Like [transcribe], but returns up to [n] different readings, most likely
     * first, each with its log-probability. Uses CTC beam search.
     */
    suspend fun transcribeNBest(frames: List<FloatArray>, n: Int): List<Pair<String, Float>> =
        kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.Default) {
            val s = requireNotNull(session) { "engine not ready" }
            val sp = requireNotNull(spec)
            if (frames.isEmpty()) return@withContext emptyList()
            synchronized(s) {
                // fixed-length windows are decoded as one sequence of steps
                val steps = windows(frames, sp).flatMap { infer(s, sp, it) }
                val seen = LinkedHashMap<String, Float>()
                for (h in CtcDecoder.beamSearch(steps, sp.blankId, beamWidth = n * 2, nBest = n * 2)) {
                    val text = CtcDecoder.toText(h.tokens, vocab, sp.ignore)
                    if (text.isNotBlank() && text !in seen) seen[text] = h.logProb
                }
                seen.entries.take(n).map { it.key to it.value }
            }
        }

    private fun windows(frames: List<FloatArray>, sp: Spec): List<List<FloatArray>> = when {
        sp.fixedT <= 0 -> listOf(frames)
        // pad a short tail by holding the last frame
        else -> frames.chunked(sp.fixedT).map { it + List(sp.fixedT - it.size) { _ -> it.last() } }
    }

    /** Runs the model on one window; returns one row of outputs per time step. */
    private fun infer(s: OrtSession, sp: Spec, use: List<FloatArray>): List<FloatArray> {
        val t = use.size
        val env = OrtEnvironment.getEnvironment()
        val order = sp.order
        val dims = IntArray(order.length) { i ->
            when (order[i]) {
                'n' -> 1
                't' -> t
                else -> sp.shape[i]
            }
        }
        val shapeLongs = LongArray(dims.size) { dims[it].toLong() }
        val buf = FloatArray(dims.fold(1) { a, b -> a * b })

        fun stride(letter: Char): Int {
            val pos = order.indexOf(letter)
            var acc = 1
            for (k in pos + 1 until dims.size) acc *= dims[k]
            return acc
        }
        val sT = stride('t')
        val sC = stride('c')
        val sH = stride('h')
        val sW = stride('w')

        for (ti in 0 until t) {
            val frame = use[ti]
            for (hi in 0 until sp.height) {
                val rowBase = sT * ti + sH * hi
                for (wi in 0 until sp.width) {
                    val v = frame[hi * sp.width + wi]
                    val base = rowBase + sW * wi
                    buf[base] = v
                    if (sp.channels == 3) {
                        buf[base + sC] = v
                        buf[base + 2 * sC] = v
                    }
                }
            }
        }

        val tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(buf), shapeLongs)
        val outputs = try {
            s.run(java.util.Collections.singletonMap(sp.inputName, tensor))
        } finally {
            tensor.close()
        }
        return outputs.use { res ->
            val v = res[0].value
            @Suppress("UNCHECKED_CAST")
            val steps: List<FloatArray> = when {
                v is FloatArray -> listOf(v)
                v is Array<*> && v.isArrayOf<FloatArray>() -> (v as Array<FloatArray>).toList()
                v is Array<*> && v.isNotEmpty() && v[0] is Array<*> &&
                    (v[0] as Array<*>).isArrayOf<FloatArray>() -> (v[0] as Array<FloatArray>).toList()
                else -> emptyList()
            }
            steps
        }
    }

    private var vocab: List<String> = emptyList()

    fun close() {
        val old: OrtSession?
        synchronized(this) {
            old = session
            session = null
        }
        if (old == null) return
        // transcribe() holds this lock for the whole run: wait for it rather than
        // freeing native memory under a running inference
        synchronized(old) {
            try {
                old.close()
            } catch (_: Exception) {
            }
        }
    }
}
