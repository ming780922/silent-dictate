package app.silentdictate

import app.silentdictate.ai.OpenRouterClient
import org.junit.Assert.assertEquals
import org.junit.Test

class ParseOptionsTest {

    @Test
    fun plainLines() {
        assertEquals(
            listOf("Did you enjoy the conference?", "Did you enjoy that conference?"),
            OpenRouterClient.parseOptions("Did you enjoy the conference?\nDid you enjoy that conference?\n", 5),
        )
    }

    @Test
    fun stripsNumberingBulletsQuotesFencesAndLeadIn() {
        val content = """
            Here are some options:
            ```
            1. "See you at noon."
            2) See you at nine.
            - See you at noon.
            • 中午見。
            ```
        """.trimIndent()
        assertEquals(
            listOf("See you at noon.", "See you at nine.", "中午見。"),
            OpenRouterClient.parseOptions(content, 5),
        )
    }

    @Test
    fun respectsLimit() {
        assertEquals(2, OpenRouterClient.parseOptions("a\nb\nc\nd", 2).size)
    }
}
