package app.silentdictate

import app.silentdictate.lang.ChineseConverter
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

class ChineseConverterTest {

    private val cc: ChineseConverter by lazy {
        // unit tests run from the module dir
        val dir = File("src/main/assets/opencc")
        ChineseConverter(listOf("s2t.txt", "t2tw.txt").map {
            ChineseConverter.Table.read(File(dir, it).bufferedReader(Charsets.UTF_8))
        })
    }

    @Test
    fun simplifiedBecomesTaiwanTraditional() {
        assertEquals("我們明天幾點見", cc.convert("我们明天几点见"))
        assertEquals("頭髮", cc.convert("头发"))
        assertEquals("發現", cc.convert("发现"))
        assertEquals("軟體", cc.convert("软件"))   // Taiwan phrase
        assertEquals("裡面", cc.convert("里面"))   // Taiwan variant
    }

    @Test
    fun leavesOtherTextAlone() {
        assertEquals("OK 啦 123", cc.convert("OK 啦 123"))
        assertEquals("", cc.convert(""))
    }

    @Test
    fun longestMatchWins() {
        val t = ChineseConverter.Table(mapOf("a" to "x", "ab" to "Y"))
        assertEquals("Yx", t.apply("aba"))
    }
}
