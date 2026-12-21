package app.silentdictate

import app.silentdictate.training.TrainingStore
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.ByteArrayOutputStream

class NpyWriterTest {
    @Test
    fun writesNumpyV1Uint8() {
        val frames = List(3) { t -> ByteArray(4 * 2) { (t * 10 + it).toByte() } }
        val out = ByteArrayOutputStream()
        TrainingStore.writeNpy(out, frames, width = 4, height = 2)
        val b = out.toByteArray()

        assertArrayEquals(byteArrayOf(0x93.toByte(), 'N'.code.toByte(), 'U'.code.toByte(), 'M'.code.toByte(),
            'P'.code.toByte(), 'Y'.code.toByte(), 1, 0), b.copyOfRange(0, 8))
        val headerLen = (b[8].toInt() and 0xFF) or ((b[9].toInt() and 0xFF) shl 8)
        val dataStart = 10 + headerLen
        assertEquals("data must start on a 64-byte boundary", 0, dataStart % 64)
        val header = String(b, 10, headerLen, Charsets.US_ASCII)
        assertEquals('\n', header.last())
        assert(header.contains("'shape': (3, 2, 4)")) { header }
        assert(header.contains("'descr': '|u1'")) { header }
        assertEquals(3 * 8, b.size - dataStart)
        assertEquals(21.toByte(), b[dataStart + 8 * 2 + 1])
    }
}
