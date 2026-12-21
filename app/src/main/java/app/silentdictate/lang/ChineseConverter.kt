package app.silentdictate.lang

import java.io.BufferedReader

/**
 * Simplified -> Traditional Chinese (Taiwan standard, with Taiwan phrases),
 * the same chain as OpenCC's s2twp: phrase/character table, then Taiwan
 * phrases and variants. Each stage is a greedy longest match.
 *
 * The Chinese lip reader was trained on mainland data and writes simplified
 * characters; this turns them into what a zh-TW user expects to type.
 * Tables are built by tools/build_opencc_assets.py (OpenCC data, Apache-2.0).
 * Kept free of Android so it can be unit-tested on the JVM.
 */
class ChineseConverter(private val stages: List<Table>) {

    class Table(private val map: Map<String, String>) {
        private val maxLen = map.keys.maxOfOrNull { it.length } ?: 1

        fun apply(text: String): String {
            val sb = StringBuilder(text.length)
            var i = 0
            while (i < text.length) {
                var matched = false
                var len = minOf(maxLen, text.length - i)
                while (len > 0) {
                    val v = map[text.substring(i, i + len)]
                    if (v != null) {
                        sb.append(v)
                        i += len
                        matched = true
                        break
                    }
                    len--
                }
                if (!matched) {
                    sb.append(text[i])
                    i++
                }
            }
            return sb.toString()
        }

        companion object {
            /** Lines of `key<TAB>value`. */
            fun read(reader: BufferedReader): Table {
                val m = HashMap<String, String>(1 shl 16)
                reader.useLines { lines ->
                    for (line in lines) {
                        val tab = line.indexOf('\t')
                        if (tab <= 0) continue
                        m[line.substring(0, tab)] = line.substring(tab + 1)
                    }
                }
                return Table(m)
            }
        }
    }

    fun convert(text: String): String = stages.fold(text) { t, stage -> stage.apply(t) }

    companion object {
        @Volatile
        private var shared: ChineseConverter? = null

        /** s2twp from the app's assets; loaded once (~50k entries). */
        fun s2twp(context: android.content.Context): ChineseConverter =
            shared ?: synchronized(this) {
                shared ?: ChineseConverter(
                    listOf("opencc/s2t.txt", "opencc/t2tw.txt").map {
                        Table.read(context.assets.open(it).bufferedReader(Charsets.UTF_8))
                    }
                ).also { shared = it }
            }
    }
}
