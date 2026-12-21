package app.silentdictate.lips.model

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/**
 * CTC decoding over per-step model outputs, kept free of Android so it can be
 * unit-tested on the JVM.
 *
 * The lip reader often mistakes one mouth shape for another ("bat" / "pat" /
 * "mat" look the same), so the single greedy answer is frequently wrong while
 * the right one is close behind. [beamSearch] keeps several prefixes alive and
 * returns the best few, which the keyboard shows as candidates.
 */
object CtcDecoder {

    class Hypothesis(val tokens: IntArray, val logProb: Float)

    /** Argmax per step, collapse repeats, drop blanks. */
    fun greedy(steps: List<FloatArray>, blankId: Int): IntArray {
        val out = ArrayList<Int>()
        var prev = -1
        for (step in steps) {
            var best = 0
            var bestVal = Float.NEGATIVE_INFINITY
            for (i in step.indices) {
                if (step[i] > bestVal) {
                    bestVal = step[i]
                    best = i
                }
            }
            if (best == blankId) {
                prev = -1 // a blank separates genuine repeats
                continue
            }
            if (best == prev) continue
            prev = best
            out.add(best)
        }
        return out.toIntArray()
    }

    /**
     * CTC prefix beam search. Each step is normalised with log-softmax first,
     * so raw logits and log-probabilities both work.
     *
     * @param beamWidth prefixes kept after each step
     * @param tokensPerStep only the most likely tokens of each step are expanded
     * @param nBest how many finished hypotheses to return, best first
     */
    fun beamSearch(
        steps: List<FloatArray>,
        blankId: Int,
        beamWidth: Int = 8,
        tokensPerStep: Int = 12,
        nBest: Int = 5,
    ): List<Hypothesis> {
        if (steps.isEmpty()) return listOf(Hypothesis(IntArray(0), 0f))

        // prefix -> (log P ending in blank, log P ending in non-blank)
        var beams = HashMap<Prefix, Probs>()
        beams[Prefix(IntArray(0))] = Probs(0.0, NEG_INF)

        for (raw in steps) {
            val logp = logSoftmax(raw)
            val cands = topK(logp, tokensPerStep, exclude = blankId)
            val next = HashMap<Prefix, Probs>(beams.size * (cands.size + 1))

            for ((prefix, p) in beams) {
                val total = lse(p.blank, p.nonBlank)

                // stay on the same prefix through a blank
                if (blankId in logp.indices) {
                    next.getOrPut(prefix) { Probs() }.addBlank(total + logp[blankId])
                }

                val last = if (prefix.ids.isEmpty()) -1 else prefix.ids.last()
                for (c in cands) {
                    val lc = logp[c].toDouble()
                    val extended = prefix.plus(c)
                    if (c == last) {
                        // a repeat only extends the prefix after a blank;
                        // otherwise it is the same symbol held for longer
                        next.getOrPut(extended) { Probs() }.addNonBlank(p.blank + lc)
                        next.getOrPut(prefix) { Probs() }.addNonBlank(p.nonBlank + lc)
                    } else {
                        next.getOrPut(extended) { Probs() }.addNonBlank(total + lc)
                    }
                }
            }

            beams = HashMap<Prefix, Probs>(beamWidth * 2).apply {
                next.entries
                    .sortedByDescending { lse(it.value.blank, it.value.nonBlank) }
                    .take(beamWidth)
                    .forEach { put(it.key, it.value) }
            }
        }

        return beams.entries
            .map { Hypothesis(it.key.ids, lse(it.value.blank, it.value.nonBlank).toFloat()) }
            .sortedByDescending { it.logProb }
            .take(nBest.coerceAtLeast(1))
    }

    /**
     * Token ids to text. `▁` (sentencepiece) and `<space>`/`|`/`_` become
     * spaces; tokens in [ignore] are dropped. Character vocabularies such as
     * Chinese simply concatenate.
     */
    fun toText(ids: IntArray, vocab: List<String>, ignore: Set<String>): String {
        val sb = StringBuilder()
        for (id in ids) {
            val tok = vocab.getOrNull(id) ?: continue
            if (tok.isEmpty() || tok in ignore) continue
            sb.append(
                when (tok) {
                    "<space>", "|", "_" -> " "
                    else -> tok.replace('\u2581', ' ')
                }
            )
        }
        return sb.toString().replace(Regex("\\s+"), " ").trim()
    }

    /**
     * A long hold is read in pieces, each with its own candidate list. Joins
     * them into whole-utterance candidates: the first is every piece's best;
     * each following one swaps in a runner-up for one piece, preferring the
     * pieces whose runner-up is closest to their best. Duplicates and blanks
     * are dropped.
     */
    fun combinePieces(
        pieces: List<List<Pair<String, Float>>>,
        limit: Int,
        separator: String = " ",
    ): List<String> {
        val usable = pieces.filter { it.isNotEmpty() }
        if (usable.isEmpty()) return emptyList()
        val best = usable.map { it[0].first }
        fun join(parts: List<String>) = parts.joinToString(separator).replace(Regex("\\s+"), " ").trim()

        val swaps = ArrayList<Triple<Int, Int, Float>>() // (piece, rank, score gap)
        usable.forEachIndexed { pi, list ->
            for (rank in 1 until list.size) swaps.add(Triple(pi, rank, list[0].second - list[rank].second))
        }
        swaps.sortBy { it.third }

        val out = LinkedHashSet<String>()
        join(best).takeIf { it.isNotBlank() }?.let { out.add(it) }
        for ((pi, rank, _) in swaps) {
            if (out.size >= limit) break
            val parts = best.toMutableList()
            parts[pi] = usable[pi][rank].first
            join(parts).takeIf { it.isNotBlank() }?.let { out.add(it) }
        }
        return out.toList()
    }

    // ------------------------------------------------------------------ helpers

    private const val NEG_INF = Double.NEGATIVE_INFINITY

    private class Prefix(val ids: IntArray) {
        private val hash = ids.contentHashCode()
        fun plus(c: Int) = Prefix(ids.copyOf(ids.size + 1).also { it[ids.size] = c })
        override fun hashCode() = hash
        override fun equals(other: Any?) = other is Prefix && other.ids.contentEquals(ids)
    }

    private class Probs(var blank: Double = NEG_INF, var nonBlank: Double = NEG_INF) {
        fun addBlank(v: Double) { blank = lse(blank, v) }
        fun addNonBlank(v: Double) { nonBlank = lse(nonBlank, v) }
    }

    private fun lse(a: Double, b: Double): Double {
        if (a == NEG_INF) return b
        if (b == NEG_INF) return a
        val m = max(a, b)
        return m + ln(exp(a - m) + exp(b - m))
    }

    private fun logSoftmax(x: FloatArray): FloatArray {
        var m = Float.NEGATIVE_INFINITY
        for (v in x) if (v > m) m = v
        var sum = 0.0
        for (v in x) sum += exp((v - m).toDouble())
        val logZ = m + ln(sum).toFloat()
        return FloatArray(x.size) { x[it] - logZ }
    }

    private fun topK(x: FloatArray, k: Int, exclude: Int): IntArray {
        val idx = x.indices.filter { it != exclude }.sortedByDescending { x[it] }
        return idx.take(k).toIntArray()
    }
}
