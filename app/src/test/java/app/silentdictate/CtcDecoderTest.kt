package app.silentdictate

import app.silentdictate.lips.model.CtcDecoder
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.ln

class CtcDecoderTest {

    // vocab: 0 blank, 1 "▁a", 2 "b", 3 "▁c"
    private val vocab = listOf("<blank>", "▁a", "b", "▁c")

    /** One step from probabilities, as log-probs. */
    private fun step(vararg p: Double) = FloatArray(p.size) { ln(p[it].coerceAtLeast(1e-9)).toFloat() }

    @Test
    fun greedyCollapsesRepeatsAndBlanks() {
        val steps = listOf(
            step(0.1, 0.8, 0.05, 0.05),
            step(0.1, 0.8, 0.05, 0.05),
            step(0.9, 0.05, 0.03, 0.02),
            step(0.1, 0.8, 0.05, 0.05),
            step(0.1, 0.05, 0.8, 0.05),
        )
        val ids = CtcDecoder.greedy(steps, blankId = 0)
        assertEquals(listOf(1, 1, 2), ids.toList())
        assertEquals("a ab", CtcDecoder.toText(ids, vocab, emptySet()))
    }

    @Test
    fun beamTopMatchesGreedyOnPeakyOutput() {
        val steps = listOf(
            step(0.05, 0.9, 0.025, 0.025),
            step(0.9, 0.05, 0.025, 0.025),
            step(0.05, 0.025, 0.025, 0.9),
        )
        val best = CtcDecoder.beamSearch(steps, blankId = 0, nBest = 3)
        assertEquals(
            CtcDecoder.greedy(steps, 0).toList(),
            best.first().tokens.toList(),
        )
        assertTrue(best.size > 1)
        // best first
        for (i in 1 until best.size) assertTrue(best[i - 1].logProb >= best[i].logProb)
    }

    @Test
    fun beamBeatsGreedyWhenPathsMerge() {
        // Classic case: greedy picks blank at every step, but the many paths
        // that spell "a" together outweigh the single all-blank path.
        val steps = listOf(
            step(0.4, 0.35, 0.25, 0.0),
            step(0.4, 0.35, 0.25, 0.0),
        )
        assertEquals(0, CtcDecoder.greedy(steps, 0).size)
        // P("")=0.16, P("a")=0.35*0.35+0.35*0.4+0.4*0.35=0.4025
        val best = CtcDecoder.beamSearch(steps, blankId = 0, nBest = 3)
        assertEquals(listOf(1), best.first().tokens.toList())
        assertEquals(ln(0.4025), best.first().logProb.toDouble(), 1e-3)
    }

    @Test
    fun repeatedSymbolNeedsBlankBetween() {
        // "a a" (two tokens) is only reachable through a blank in between
        val steps = listOf(
            step(0.01, 0.98, 0.005, 0.005),
            step(0.98, 0.01, 0.005, 0.005),
            step(0.01, 0.98, 0.005, 0.005),
        )
        val best = CtcDecoder.beamSearch(steps, blankId = 0, nBest = 1)
        assertEquals(listOf(1, 1), best.first().tokens.toList())
    }

    @Test
    fun toTextHandlesIgnoreAndCharVocab() {
        val zh = listOf("<blank>", "<unk>", "你", "好")
        assertEquals("你好", CtcDecoder.toText(intArrayOf(2, 1, 3), zh, setOf("<unk>")))
    }

    @Test
    fun combinePiecesSwapsClosestRunnerUpFirst() {
        val pieces = listOf(
            listOf("hello" to -1f, "yellow" to -5f),
            listOf("world" to -1f, "word" to -1.5f, "whirled" to -9f),
        )
        val out = CtcDecoder.combinePieces(pieces, limit = 5)
        assertEquals(
            listOf("hello world", "hello word", "yellow world", "hello whirled"),
            out,
        )
        assertEquals(2, CtcDecoder.combinePieces(pieces, limit = 2).size)
        assertTrue(CtcDecoder.combinePieces(emptyList(), 5).isEmpty())
    }
}
