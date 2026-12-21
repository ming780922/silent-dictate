package app.silentdictate.training

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * The user's own recordings for personal fine-tuning: one clip per sentence,
 * kept on the phone until they export them.
 *
 * Each clip is the exact mouth crop sequence the lip reader sees at dictation
 * time (aligned, grayscale, resampled to 25 fps), stored as uint8 so training
 * matches inference pixel for pixel. Layout under filesDir/training/<lang>/:
 *
 *     manifest.jsonl     {"file":"clips/0001.npy","text":"…","frames":75,"fps":25,"width":88,"height":88,…}
 *     clips/0001.npy     uint8 [frames, height, width]
 *
 * The export is a zip of the same tree, which tools/personalize/train_lora.py reads.
 */
class TrainingStore(context: Context, val language: String) {

    private val root = File(context.filesDir, "training/$language")
    private val clipsDir = File(root, "clips")
    private val manifest = File(root, "manifest.jsonl")
    private val sp = context.getSharedPreferences("training_$language", Context.MODE_PRIVATE)

    data class Clip(val file: String, val text: String, val frames: Int)

    @Synchronized
    fun clips(): List<Clip> {
        if (!manifest.exists()) return emptyList()
        return manifest.readLines().mapNotNull { line ->
            if (line.isBlank()) return@mapNotNull null
            try {
                val o = JSONObject(line)
                Clip(o.getString("file"), o.getString("text"), o.optInt("frames"))
            } catch (_: Exception) {
                null
            }
        }
    }

    fun count(): Int = clips().size

    /** Total recorded time in seconds. */
    fun seconds(): Float = clips().sumOf { it.frames } / FPS.toFloat()

    /** Index of the next suggested sentence; survives restarts so sessions pick up where they left off. */
    var promptIndex: Int
        get() = sp.getInt(KEY_PROMPT, 0)
        set(v) = sp.edit().putInt(KEY_PROMPT, v).apply()

    /**
     * Saves one clip. [frames] are row-major gray pixels 0..255 of [width] x [height],
     * already at [FPS].
     */
    @Synchronized
    fun save(text: String, frames: List<ByteArray>, width: Int, height: Int): Clip {
        clipsDir.mkdirs()
        val name = nextName()
        val file = File(clipsDir, name)
        file.outputStream().buffered().use { out -> writeNpy(out, frames, width, height) }
        val rel = "clips/$name"
        val o = JSONObject()
            .put("file", rel)
            .put("text", text)
            .put("frames", frames.size)
            .put("fps", FPS)
            .put("width", width)
            .put("height", height)
            .put("recorded", iso.format(Date()))
        manifest.appendText(o.toString() + "\n")
        return Clip(rel, text, frames.size)
    }

    /** Removes the most recent clip; returns it, or null when there is none. */
    @Synchronized
    fun deleteLast(): Clip? {
        val all = clips()
        val last = all.lastOrNull() ?: return null
        File(root, last.file).delete()
        // drop the last line as written, so every field of the others is kept
        val lines = manifest.readLines().filter { it.isNotBlank() }
        manifest.writeText(lines.dropLast(1).joinToString("") { it + "\n" })
        return last
    }

    @Synchronized
    fun wipe() {
        root.deleteRecursively()
        promptIndex = 0
    }

    /** Writes the manifest and every clip as a zip to [out]. */
    @Synchronized
    fun exportZip(out: OutputStream) {
        ZipOutputStream(out.buffered()).use { zip ->
            // clips are raw pixels that compress ~3x; manifest first so tools can peek at it
            val lines = manifest.takeIf { it.exists() }?.readBytes() ?: ByteArray(0)
            zip.putNextEntry(ZipEntry("manifest.jsonl"))
            zip.write(lines)
            zip.closeEntry()
            for (c in clips()) {
                val f = File(root, c.file)
                if (!f.exists()) continue
                zip.putNextEntry(ZipEntry(c.file))
                f.inputStream().use { it.copyTo(zip) }
                zip.closeEntry()
            }
        }
    }

    private fun nextName(): String {
        val used = clipsDir.list()?.mapNotNull { it.removeSuffix(".npy").toIntOrNull() }?.maxOrNull() ?: 0
        return "%04d.npy".format(used + 1)
    }

    companion object {
        const val FPS = 25
        private const val KEY_PROMPT = "prompt_index"
        private val iso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }

        /** NumPy .npy v1.0, dtype uint8, C order, shape (frames, height, width). */
        fun writeNpy(out: OutputStream, frames: List<ByteArray>, width: Int, height: Int) {
            val dict = "{'descr': '|u1', 'fortran_order': False, 'shape': (${frames.size}, $height, $width), }"
            // magic(6) + version(2) + header length(2) + header, padded so data starts on a 64-byte boundary
            val unpadded = 10 + dict.length + 1
            val pad = (64 - unpadded % 64) % 64
            val header = dict + " ".repeat(pad) + "\n"
            val prefix = ByteBuffer.allocate(10).order(ByteOrder.LITTLE_ENDIAN)
            prefix.put(0x93.toByte()).put("NUMPY".toByteArray(Charsets.US_ASCII))
            prefix.put(1).put(0).putShort(header.length.toShort())
            out.write(prefix.array())
            out.write(header.toByteArray(Charsets.US_ASCII))
            for (f in frames) {
                require(f.size == width * height) { "frame is ${f.size} bytes, expected ${width * height}" }
                out.write(f)
            }
        }
    }
}
