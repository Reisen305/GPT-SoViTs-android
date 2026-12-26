package ai.gsv.mobile

import android.util.Log
import java.io.Closeable
import java.io.File
import org.json.JSONObject

/** Japanese frontend using OpenJTalk full-context G2P, with lexicon fallback. */
internal class JapaneseFrontend(frontendDir: File) : Closeable {
    data class Prepared(
        val normalized: String,
        val phoneIds: LongArray,
    )

    private val config = JSONObject(File(frontendDir, "japanese.json").readText(Charsets.UTF_8))
    private val symbolIds: JSONObject = config.getJSONObject("symbol_ids")
    private val unkId: Long = config.getLong("unk_id")
    private val words: JSONObject = config.getJSONObject("words")
    private val chars: JSONObject = config.getJSONObject("chars")
    private val punctuation: JSONObject = config.getJSONObject("punctuation")

    private val dictDir = File(frontendDir, "open_jtalk_dic_utf_8-1.11")
    private val nativeHandle: Long = if (dictDir.isDirectory) {
        runCatching { OpenJTalkNative.create(dictDir.absolutePath) }.getOrDefault(0L)
    } else {
        0L
    }

    fun prepare(text: String): Prepared {
        if (nativeHandle != 0L) {
            return prepareNative(text)
        }
        return prepareLexicon(text)
    }

    private fun prepareNative(text: String): Prepared {
        val normalized = normalize(text)
        val phones = ArrayList<Long>()
        val segment = StringBuilder()
        for (ch in normalized) {
            if (isJapaneseChar(ch)) {
                segment.append(ch)
            } else {
                flushSegment(segment, phones)
                val mark = postReplacePh(ch.toString())
                if (mark != " ") phones.add(symbolId(mark))
            }
        }
        flushSegment(segment, phones)
        Log.i("GSV_JA", "native phones=${phones.size} ids=${phones.take(96).joinToString(",")}")
        return Prepared(normalized, phones.toLongArray())
    }

    private fun flushSegment(segment: StringBuilder, phones: ArrayList<Long>) {
        if (segment.isEmpty()) return
        val symbols = g2pProsody(segment.toString())
        if (symbols.size > 2) {
            for (symbol in symbols.subList(1, symbols.size - 1)) {
                phones.add(symbolId(symbol))
            }
        }
        segment.setLength(0)
    }

    private fun g2pProsody(text: String): List<String> {
        val labels = OpenJTalkNative.extractLabels(nativeHandle, text.toByteArray(Charsets.UTF_8))
        val result = ArrayList<String>()
        for (n in labels.indices) {
            val label = labels[n]
            val phoneMatch = PHONE.find(label) ?: continue
            var phone = phoneMatch.groupValues[1]
            if (phone in "AEIOU") phone = phone.lowercase()
            when (phone) {
                "sil" -> {
                    if (n == 0) result.add("^")
                    else if (n == labels.lastIndex) {
                        result.add(if (intFeature(QUESTION, label) == 1) "?" else "$")
                    }
                    continue
                }
                "pau" -> {
                    result.add("_")
                    continue
                }
            }
            result.add(phone)
            val a1 = intFeature(A1, label)
            val a2 = intFeature(A2, label)
            val a3 = intFeature(A3, label)
            val f1 = intFeature(F1, label)
            val next = labels.getOrNull(n + 1)
            val a2Next = if (next == null) -50 else intFeature(A2, next)
            if (a3 == 1 && a2Next == 1 && phone in "aeiouAEIOUNcl") {
                result.add("#")
            } else if (a1 == 0 && a2Next == a2 + 1 && a2 != f1) {
                result.add("]")
            } else if (a2 == 1 && a2Next == 2) {
                result.add("[")
            }
        }
        return result
    }

    private fun prepareLexicon(text: String): Prepared {
        val normalized = normalize(text)
        val phones = ArrayList<Long>()
        var i = 0
        while (i < normalized.length) {
            val ch = normalized[i].toString()
            if (ch == " " || ch == "\t" || ch == "\n" || ch == "\r") {
                i++
                continue
            }
            if (punctuation.has(ch)) {
                phones.add(punctuation.getLong(ch))
                i++
                continue
            }
            var matched = false
            val maxLength = minOf(MAX_WORD_CHARS, normalized.length - i)
            for (length in maxLength downTo 2) {
                val candidate = normalized.substring(i, i + length)
                if (words.has(candidate)) {
                    val ids = words.getJSONArray(candidate)
                    for (j in 0 until ids.length()) phones.add(ids.getLong(j))
                    i += length
                    matched = true
                    break
                }
            }
            if (matched) continue
            if (chars.has(ch)) {
                val ids = chars.getJSONArray(ch)
                for (j in 0 until ids.length()) phones.add(ids.getLong(j))
            } else {
                phones.add(unkId)
            }
            i++
        }
        return Prepared(normalized, phones.toLongArray())
    }

    private fun normalize(text: String): String {
        var value = text.replace("％", "パーセント").lowercase()
        val output = StringBuilder(value.length)
        var previousPunctuation = false
        for (ch in value) {
            val isPunctuation = ch in PUNCTUATION_SET
            if (isPunctuation && previousPunctuation) continue
            output.append(ch)
            previousPunctuation = isPunctuation
        }
        value = output.toString()
        return value
    }

    private fun symbolId(symbol: String): Long = symbolIds.optInt(symbol, unkId.toInt()).toLong()

    private fun intFeature(regex: Regex, value: String): Int =
        regex.find(value)?.groupValues?.get(1)?.toIntOrNull() ?: -50

    private fun isJapaneseChar(ch: Char): Boolean {
        val cp = ch.code
        return cp in 'A'.code..'Z'.code ||
            cp in 'a'.code..'z'.code ||
            cp in '0'.code..'9'.code ||
            cp == 0x3005 ||
            cp in 0x3040..0x30ff ||
            cp in 0x4e00..0x9fff ||
            cp in 0xff11..0xff19 ||
            cp in 0xff21..0xff3a ||
            cp in 0xff41..0xff5a ||
            cp in 0xff66..0xff9d
    }

    private fun postReplacePh(phone: String): String = REPLACEMENTS[phone] ?: phone

    override fun close() {
        if (nativeHandle != 0L) OpenJTalkNative.destroy(nativeHandle)
    }

    private companion object {
        const val MAX_WORD_CHARS = 8
        val PUNCTUATION_SET = setOf('!', '?', '…', ',', '.', '-')
        val REPLACEMENTS = mapOf(
            "：" to ",", "；" to ",", "，" to ",", "。" to ".", "！" to "!", "？" to "?",
            "\n" to ".", "·" to ",", "、" to ",", "..." to "…"
        )
        val PHONE = Regex("\\-(.*?)\\+")
        val A1 = Regex("/A:([0-9\\-]+)\\+")
        val A2 = Regex("\\+(\\d+)\\+")
        val A3 = Regex("\\+(\\d+)/")
        val F1 = Regex("/F:(\\d+)_")
        val QUESTION = Regex("!(\\d+)_")
    }
}
