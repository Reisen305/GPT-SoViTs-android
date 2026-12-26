package ai.gsv.mobile

import fi.iki.elonen.NanoHTTPD
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileInputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.Base64
import java.util.UUID
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.logging.Logger

/** Loopback-only OpenAI and GSVI speech gateway backed by the computer or loaded artifact. */
class LocalOpenAiServer(
    port: Int,
    private val outputDir: File,
    private val isReady: () -> Boolean,
    private val backendName: () -> String,
    private val referenceExactPcm16kSamples: () -> Int?,
    private val synthesize: (SynthesisRequest, File) -> File,
    private val synthesizeBatch: ((List<SynthesisRequest>, List<File>, (Int, File) -> Unit, () -> Boolean) -> List<File>)? = null,
    private val requestLock: Any = Any(),
    private val decodeReferenceFile: (File, String, String, Int?) -> ReferenceInput =
        ReferenceAudioDecoder::decode,
    private val upstreamBaseUrl: String = DEFAULT_COMPUTER_UPSTREAM,
    private val onRequestStart: () -> Unit = {},
    private val onRequestFinish: () -> Unit = {},
    private val debugVits: (Int) -> String = { "unsupported" },
    private val ensureLocalReady: () -> Boolean = { false },
) : NanoHTTPD(LOOPBACK, port) {
    val endpoint: String = "http://$LOOPBACK:$port/v1"

    override fun serve(session: IHTTPSession): Response {
        val tracked = session.method == Method.POST &&
            (session.uri == "/tts" || session.uri == "/v1/audio/speech")
        if (tracked) onRequestStart()
        var finishOnClose = false
        return try {
            val response = serveInternal(session)
            finishOnClose = response.getData() is StreamingSentenceWav
            response
        } finally {
            // Streaming responses keep the request alive until the client has
            // consumed the whole WAV; the stream's close() calls onRequestFinish.
            if (tracked && !finishOnClose) onRequestFinish()
        }
    }

    private fun serveInternal(session: IHTTPSession): Response = try {
        when {
            session.method == Method.OPTIONS -> cors(newFixedLengthResponse(Response.Status.NO_CONTENT, MIME_PLAINTEXT, ""))
            session.method == Method.GET && session.uri == "/health" -> healthResponse()
            session.method == Method.GET && session.uri == "/debug/perf-stats" ->
                newFixedLengthResponse(Response.Status.OK, MIME_PLAINTEXT, PerfStats.snapshot().toString(2))
            session.method == Method.GET && session.uri == "/debug/perf-reset" -> {
                PerfStats.reset()
                newFixedLengthResponse(Response.Status.OK, MIME_PLAINTEXT, "ok")
            }
            session.method == Method.GET && session.uri == "/character_list" -> characterListResponse()
            session.method == Method.GET && session.uri.startsWith("/debug/vits-bench") ->
                newFixedLengthResponse(Response.Status.OK, MIME_PLAINTEXT, debugVits(session.parameters["runs"]?.firstOrNull()?.toIntOrNull() ?: 5))
            session.method == Method.GET && session.uri.startsWith("/debug/vits-refine") -> {
                val tier = session.parameters["tier"]?.firstOrNull()?.toIntOrNull() ?: 160
                val semanticLength = session.parameters["len"]?.firstOrNull()?.toIntOrNull() ?: tier
                val accel = session.parameters["accel"]?.firstOrNull()?.lowercase()
                val nativeMode = when (accel) {
                    "cpu-builtin" -> 1
                    "cpu-reference" -> 2
                    "cpu-noshape" -> 3
                    "cpu-builtin-noshape" -> 4
                    "cpu-reference-noshape" -> 5
                    "tflite" -> -1
                    "gpu-native" -> 7
                    "gpu-native-noshape" -> 8
                    else -> 0
                }
                val accelerators = when (accel) {
                    "cpu" -> setOf(com.google.ai.edge.litert.Accelerator.CPU)
                    "gpu-only" -> setOf(com.google.ai.edge.litert.Accelerator.GPU)
                    "gpu" -> setOf(
                        com.google.ai.edge.litert.Accelerator.GPU,
                        com.google.ai.edge.litert.Accelerator.CPU,
                    )
                    "npu-gpu" -> setOf(
                        com.google.ai.edge.litert.Accelerator.NPU,
                        com.google.ai.edge.litert.Accelerator.GPU,
                        com.google.ai.edge.litert.Accelerator.CPU,
                    )
                    "npu" -> setOf(com.google.ai.edge.litert.Accelerator.NPU, com.google.ai.edge.litert.Accelerator.CPU)
                    else -> setOf(com.google.ai.edge.litert.Accelerator.NPU, com.google.ai.edge.litert.Accelerator.CPU)
                }
                newFixedLengthResponse(
                    Response.Status.OK,
                    MIME_PLAINTEXT,
                    VitsRefineProbe.run(tier, accelerators, nativeMode, semanticLength),
                )
            }
            session.method == Method.POST && session.uri == "/tts" -> gsvSpeechResponse(session)
            session.method == Method.GET && session.uri == "/v1/models" -> modelsResponse()
            session.method == Method.POST && session.uri == "/v1/audio/speech" -> speechResponse(session)
            session.uri.startsWith("/v1/") -> errorResponse(Response.Status.NOT_FOUND, "unknown endpoint ${session.uri}", "invalid_request_error")
            else -> errorResponse(Response.Status.NOT_FOUND, "not found", "invalid_request_error")
        }
    } catch (error: IllegalArgumentException) {
        errorResponse(Response.Status.BAD_REQUEST, error.message ?: "invalid request", "invalid_request_error")
    } catch (error: ModelUnavailableException) {
        errorResponse(Response.Status.SERVICE_UNAVAILABLE, error.message ?: "model unavailable", "server_error")
    } catch (error: Throwable) {
        errorResponse(Response.Status.INTERNAL_ERROR, error.message ?: error::class.java.simpleName, "server_error")
    }

    private fun speechResponse(session: IHTTPSession): Response = synchronized(requestLock) {
        if (!ensureLocalReady()) throw ModelUnavailableException("model is not loaded")
        val body = readJsonBody(session)
        val json = runCatching { JSONObject(body) }
            .getOrElse { throw IllegalArgumentException("request body must be valid JSON") }
        val input = json.optString("input").trim()
        require(input.isNotEmpty()) { "input is required" }
        val format = json.optString("response_format", "wav").lowercase()
        require(format == "wav") { "response_format=$format is unsupported; use wav" }

        val request = SynthesisRequest(
            text = input,
            language = json.optString("language", "auto"),
            seed = json.optLong("seed", -1L),
            options = SynthesisOptions(
                temperature = json.number("temperature", 1.0).toFloat(),
                topP = json.number("top_p", 1.0).toFloat(),
                topK = json.integer("top_k", 10),
                repetitionPenalty = json.number("repetition_penalty", 1.35).toFloat(),
                speedFactor = json.number("speed", 1.0).toFloat(),
                sampleSteps = json.integer("sample_steps", 32),
            ),
            reference = decodeReference(json),
        )
        outputDir.mkdirs()
        val output = File(outputDir, "openai-${UUID.randomUUID()}.wav")
        return try {
            val result = synthesize(request, output)
            val timing = File("${result.path}.timing.json")
            val stream = object : FileInputStream(result) {
                override fun close() {
                    try {
                        super.close()
                    } finally {
                        result.delete()
                        timing.delete()
                    }
                }
            }
            cors(newChunkedResponse(Response.Status.OK, "audio/wav", stream)).apply {
                addHeader("Content-Disposition", "inline; filename=tts.wav")
                addHeader("X-GSV-Backend", backendName())
            }
        } catch (error: Throwable) {
            output.delete()
            File("${output.path}.timing.json").delete()
            throw error
        }
    }

    private fun gsvSpeechResponse(session: IHTTPSession): Response {
        val requestStartNanos = System.nanoTime()
        val body = readJsonBody(session)
        val forceLocal = session.parameters["local"]?.firstOrNull()?.equals("1", ignoreCase = true) == true
        if (!forceLocal) proxyComputerSpeech(body)?.let { return it }
        val json = runCatching { JSONObject(body) }
            .getOrElse { throw IllegalArgumentException("request body must be valid JSON") }
        val text = sanitizeGsvText(json.optString("text"))
        val topKOverride = session.parameters["topk"]?.firstOrNull()?.toIntOrNull()
        if (topKOverride != null) require(topKOverride in 1..100) { "topk must be 1..100" }
        if (text.isEmpty()) {
            val silent = silenceWav()
            return cors(newFixedLengthResponse(Response.Status.OK, "audio/wav", ByteArrayInputStream(silent), silent.size.toLong())).apply {
                addHeader("Content-Disposition", "inline; filename=tts.wav")
                addHeader("X-GSV-Backend", "android-local")
            }
        }
        val ttfaCold = PerfStats.nextRequestIsCold()
        awaitLocalReady()
        val request = SynthesisRequest(
            text = text,
            language = localLanguage(json, text),
            seed = 7L,
            options = SynthesisOptions(
                temperature = json.number("temperature", 0.6).toFloat(),
                topP = json.number("top_p", 0.6).toFloat(),
                topK = topKOverride ?: json.integer("top_k", 20),
                repetitionPenalty = 1.35f,
                speedFactor = json.number("speed_factor", 1.0).toFloat(),
                sampleSteps = 32,
            ),
        )
        outputDir.mkdirs()
        val sentences = splitIntoSentences(text)
        if (sentences.size == 1) {
            // Single sentence: keep the original one-shot path (already fast enough).
            val output = File(outputDir, "gsvi-${UUID.randomUUID()}.wav")
            return try {
                val result = synthesize(request, output)
                PerfStats.recordWavSha(PerfStats.sha256(result.readBytes()))
                val ttfaMs = (System.nanoTime() - requestStartNanos) / 1_000_000.0
                PerfStats.recordTtfa(ttfaMs, ttfaCold)
                android.util.Log.i(
                    "GSV_TIMING",
                    "stage=ttfa phase=end duration_ms=$ttfaMs sentences=1 mode=single ok=true",
                )
                val timing = File("${result.path}.timing.json")
                val stream = object : FileInputStream(result) {
                    override fun close() {
                        try {
                            super.close()
                        } finally {
                            result.delete()
                            timing.delete()
                        }
                    }
                }
                cors(newChunkedResponse(Response.Status.OK, "audio/wav", stream)).apply {
                    addHeader("Content-Disposition", "inline; filename=tts.wav")
                    addHeader("X-GSV-Backend", "android-local")
                }
            } catch (error: Throwable) {
                output.delete()
                File("${output.path}.timing.json").delete()
                throw error
            }
        }
        // Multiple sentences: stream each sentence as soon as it is synthesized,
        // so BVoice receives audio well within its 60s read timeout.
        val stream = StreamingSentenceWav(
            requestStartNanos = requestStartNanos,
            ttfaCold = ttfaCold,
            sentences = sentences,
            baseRequest = request,
            outputDir = outputDir,
            synthesize = synthesize,
            synthesizeBatch = synthesizeBatch,
            onFinish = onRequestFinish,
        )
        return cors(newChunkedResponse(Response.Status.OK, "audio/wav", stream)).apply {
            addHeader("Content-Disposition", "inline; filename=tts.wav")
            addHeader("X-GSV-Backend", "android-local")
        }
    }

    private fun awaitLocalReady() {
        if (isReady()) return
        ensureLocalReady()
        val deadline = System.nanoTime() + LOCAL_READY_TIMEOUT_MILLIS * 1_000_000L
        while (!isReady() && System.nanoTime() < deadline) {
            try {
                Thread.sleep(100)
            } catch (error: InterruptedException) {
                Thread.currentThread().interrupt()
                throw ModelUnavailableException("local model loading was interrupted")
            }
        }
        if (!isReady()) {
            throw ModelUnavailableException("computer unavailable and local model is not loaded")
        }
    }

    private fun readJsonBody(session: IHTTPSession): String {
        val length = session.headers["content-length"]?.toIntOrNull() ?: -1
        require(length >= 0) { "request body is required" }
        val bytes = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val count = session.inputStream.read(bytes, offset, length - offset)
            require(count > 0) { "request body ended before Content-Length" }
            offset += count
        }
        return bytes.toString(Charsets.UTF_8)
    }

    private fun proxyComputerSpeech(body: String): Response? {
        if (upstreamBaseUrl.isBlank()) return null
        val connection = URL("${upstreamBaseUrl.trimEnd('/')}/tts").openConnection() as HttpURLConnection
        return try {
            connection.requestMethod = "POST"
            connection.connectTimeout = 2_000
            connection.readTimeout = 60_000
            connection.doOutput = true
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            connection.setRequestProperty("Accept", "audio/wav")
            val bytes = body.toByteArray(Charsets.UTF_8)
            connection.setFixedLengthStreamingMode(bytes.size)
            connection.outputStream.use { it.write(bytes) }
            val status = connection.responseCode
            val stream = if (status in 200..299) connection.inputStream else connection.errorStream
            val response = stream?.use { it.readBytes() } ?: ByteArray(0)
            if (status in 200..299 && isWav(response)) {
                cors(newFixedLengthResponse(Response.Status.OK, "audio/wav", ByteArrayInputStream(response), response.size.toLong())).apply {
                    addHeader("Content-Disposition", "inline; filename=tts.wav")
                    addHeader("X-GSV-Backend", "computer")
                }
            } else {
                LOGGER.warning("computer TTS unusable: HTTP $status, bytes=${response.size}")
                null
            }
        } catch (error: Exception) {
            LOGGER.warning("computer TTS unavailable: ${error.javaClass.simpleName}: ${error.message}")
            null
        } finally {
            connection.disconnect()
        }
    }

    private fun sanitizeGsvText(source: String): String {
        var text = MARKDOWN_LINK.replace(source) { it.groupValues[1] }
        text = URL_PATTERN.replace(text, "")
        text = text.replace("℃", "摄氏度").replace("℉", "华氏度")
        text = EMOJI.replace(text, "")
        text = LIST_MARKER.replace(text, "")
        text = text.replace("**", "").replace("__", "")
        text = text.replace(Regex("[ \\t]+"), " ")
        return text.replace(Regex("[ \\t]*\\n\\s*"), "。")
            .replace(Regex("。+"), "。")
            .replace(Regex(" +([，。！？；：、])"), "$1")
            .trim()
    }

    private fun localLanguage(json: JSONObject, text: String): String {
        val requested = json.optString("text_language", "中文").lowercase()
        if (requested in setOf("en", "english", "英文")) return "en"
        if (requested in setOf("ja", "japanese", "all_ja", "日文", "日语")) return "ja"
        val hasCjk = text.codePoints().anyMatch { value ->
            value in 0x3400..0x9fff || value in 0x3040..0x30ff || value in 0xac00..0xd7af
        }
        val hasLatin = text.codePoints().anyMatch { Character.UnicodeScript.of(it) == Character.UnicodeScript.LATIN }
        val hasKana = text.codePoints().anyMatch { it in 0x3040..0x30ff }
        return when {
            hasKana -> "ja"
            hasCjk && hasLatin -> "auto"
            hasCjk -> "zh"
            else -> "en"
        }
    }

    private fun healthResponse(): Response = jsonResponse(
        Response.Status.OK,
        JSONObject()
            .put("status", "ok")
            .put("ok", true)
            .put("routing", "computer-first-android-fallback")
            .put("computer_upstream", upstreamBaseUrl)
            .put("local_ready", isReady())
            .put("local_backend", backendName()),
    )

    private fun characterListResponse(): Response = jsonResponse(
        Response.Status.OK,
        JSONObject().put(
            "Foxy",
            JSONArray(listOf("default", "neutral", "question", "angry", "excited")),
        ),
    )

    private fun isWav(bytes: ByteArray): Boolean =
        bytes.size >= 12 && String(bytes, 0, 4, Charsets.US_ASCII) == "RIFF" &&
            String(bytes, 8, 4, Charsets.US_ASCII) == "WAVE"

    private fun silenceWav(): ByteArray {
        val dataSize = 1_600 * 2
        return ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(36 + dataSize)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16)
            putShort(1)
            putShort(1)
            putInt(32_000)
            putInt(32_000 * 2)
            putShort(2)
            putShort(16)
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataSize)
            put(ByteArray(dataSize))
        }.array()
    }

    private fun decodeReference(json: JSONObject): ReferenceInput? {
        val encoded = json.optString("reference_audio", "").trim()
        if (encoded.isEmpty()) return null
        val prompt = json.optString("reference_text", "").trim()
        require(prompt.isNotEmpty()) { "reference_text is required when reference_audio is supplied" }
        require(encoded.count { !it.isWhitespace() } <= MAX_REFERENCE_BASE64_CHARS) {
            "reference_audio exceeds the 50 MiB limit"
        }
        val compact = encoded.filterNot(Char::isWhitespace)
        val bytes = runCatching { Base64.getDecoder().decode(compact) }
            .getOrElse { throw IllegalArgumentException("reference_audio must be base64-encoded audio") }
        require(bytes.size <= MAX_REFERENCE_BYTES) { "reference_audio exceeds the 50 MiB limit" }
        outputDir.mkdirs()
        val source = File(outputDir, "reference-${UUID.randomUUID()}.audio")
        return try {
            source.writeBytes(bytes)
            decodeReferenceFile(
                source,
                prompt,
                json.optString("reference_language", "auto"),
                referenceExactPcm16kSamples(),
            )
        } finally {
            source.delete()
        }
    }

    private fun modelsResponse(): Response {
        val model = JSONObject()
            .put("id", "gpt-sovits-local")
            .put("object", "model")
            .put("created", 0)
            .put("owned_by", "local")
            .put("ready", isReady())
            .put("backend", backendName())
        return jsonResponse(Response.Status.OK, JSONObject().put("object", "list").put("data", JSONArray().put(model)))
    }

    private fun errorResponse(status: Response.Status, message: String, type: String): Response = jsonResponse(
        status,
        JSONObject().put(
            "error",
            JSONObject()
                .put("message", message)
                .put("type", type)
                .put("param", JSONObject.NULL)
                .put("code", JSONObject.NULL),
        ),
    )

    private fun jsonResponse(status: Response.Status, value: JSONObject): Response =
        cors(newFixedLengthResponse(status, "application/json; charset=utf-8", value.toString()))

    private fun cors(response: Response): Response = response.apply {
        addHeader("Access-Control-Allow-Origin", "*")
        addHeader("Access-Control-Allow-Headers", "Authorization, Content-Type")
        addHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    }

    private fun JSONObject.number(name: String, default: Double): Double {
        if (!has(name)) return default
        return opt(name)?.toString()?.toDoubleOrNull()
            ?: throw IllegalArgumentException("$name must be a number")
    }

    private fun JSONObject.integer(name: String, default: Int): Int {
        if (!has(name)) return default
        return opt(name)?.toString()?.toIntOrNull()
            ?: throw IllegalArgumentException("$name must be an integer")
    }

    private class ModelUnavailableException(message: String) : IllegalStateException(message)

    /** Split text into sentences at natural punctuation boundaries.
     *
     * Fixes two bugs in the old 12-char hard-wrap:
     *  - terminal punctuation was emitted as a standalone 1-char sentence
     *    (producing an empty audio segment);
     *  - comma clauses were split mid-phrase.
     * Terminal punctuation is allowed to ride along with its sentence
     * (MAX + 1 chars), and adjacent comma clauses are merged only when the
     * whole clause fits. Only an over-long unpunctuated run is hard-wrapped.
     */
    fun splitIntoSentences(text: String): List<String> {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return listOf(trimmed)
        val sentenceEnd = "。！？；!?;"
        val clauseEnd = "，,、"
        val raw = Regex("(?<=[。！？；!?;])|\\n+").split(trimmed)
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        if (raw.isEmpty()) return listOf(trimmed)
        val ordinalStart = Regex("^(第[一二三四五六七八九十百千零〇0-9]+|[0-9]+|[一二三四五六七八九十]+)")
        if (raw.size in 2..5 && raw.all { ordinalStart.containsMatchIn(it) }) {
            val merged = raw.joinToString("，") { it.trimEnd(*sentenceEnd.toCharArray()) }
            if (merged.length <= MAX_SENTENCE_CHARS) return listOf(merged)
        }
        val result = mutableListOf<String>()
        for (part in raw) {
            // Terminal punctuation may exceed MAX by one char.
            val core = part.trimEnd(*sentenceEnd.toCharArray())
            val punctuation = part.substring(core.length)
            val limit = MAX_SENTENCE_CHARS + punctuation.length
            if (part.length <= limit) {
                result.add(part)
                continue
            }
            // Split on comma boundaries; keep each clause intact and merge
            // neighbours only when the combined length still fits.
            val clauses = Regex("(?<=[，,、])").split(part)
                .map { it.trim() }.filter { it.isNotEmpty() }
            var buffer = ""
            for (clause in clauses) {
                // A single clause longer than MAX (unpunctuated run) must be
                // hard-wrapped; use even chunks so no tiny tail fragment remains.
                if (clause.length > MAX_SENTENCE_CHARS) {
                    if (buffer.isNotEmpty()) { result.add(buffer); buffer = "" }
                    val n = (clause.length + MAX_SENTENCE_CHARS - 1) / MAX_SENTENCE_CHARS
                    val size = (clause.length + n - 1) / n
                    for (chunk in clause.chunked(size)) result.add(chunk)
                    continue
                }
                if (buffer.isEmpty()) {
                    buffer = clause
                } else if (buffer.length + clause.length <= MAX_SENTENCE_CHARS) {
                    buffer += clause
                } else {
                    result.add(buffer)
                    buffer = clause
                }
            }
            if (buffer.isNotEmpty()) result.add(buffer)
        }
        // Merge any orphan punctuation fragment back into the previous sentence.
        val merged = mutableListOf<String>()
        for (seg in result) {
            if (seg.length == 1 && (seg[0] in sentenceEnd || seg[0] in clauseEnd) && merged.isNotEmpty()) {
                merged[merged.lastIndex] += seg
            } else {
                merged.add(seg)
            }
        }
        return merged.ifEmpty { listOf(trimmed) }
    }

    /**
     * Exposes the concatenated PCM as a single WAV stream. With a batch callback
     * the backend overlaps T2S/VITS across sentences and results are emitted in
     * sentence order; without it the previous lazy serial path is preserved.
     *
     * Each sentence is emitted at its natural PCM length. The streaming WAV header
     * declares data size 0 (unknown up front); BVoice's StreamingWavDecoder ignores
     * the declared size and consumes raw PCM until EOF, so no padding or truncation
     * is needed.
     */
    private class StreamingSentenceWav(
        private val requestStartNanos: Long,
        private val ttfaCold: Boolean,
        private val sentences: List<String>,
        private val baseRequest: SynthesisRequest,
        private val outputDir: File,
        private val synthesize: (SynthesisRequest, File) -> File,
        private val synthesizeBatch: ((List<SynthesisRequest>, List<File>, (Int, File) -> Unit, () -> Boolean) -> List<File>)?,
        private val onFinish: () -> Unit,
    ) : InputStream() {
        private data class BatchResult(val index: Int, val wav: ByteArray)

        private var header: ByteArray? = null
        private var headerPos = 0
        private var pcm: ByteArray = ByteArray(0)
        private var pcmPos = 0
        private var sentenceIndex = 0
        private var sampleRate = 32_000
        private var finished = false
        private var closed = false
        private var ttfaLogged = false
        private val wavDigest = MessageDigest.getInstance("SHA-256")

        private val batchRequests = sentences.map { baseRequest.copy(text = it, seed = 7L) }
        private val resultQueue = LinkedBlockingQueue<BatchResult>()
        @Volatile private var producerFailure: Throwable? = null
        @Volatile private var producerDone = false
        private var producerStarted = false

        override fun read(): Int {
            val one = ByteArray(1)
            return if (read(one, 0, 1) == 1) one[0].toInt() and 0xFF else -1
        }

        override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
            if (length == 0) return 0
            val wavHeader = header
            if (wavHeader == null) {
                // First read: synthesize first sentence, then emit the WAV header.
                if (!advance()) return -1
                if (!ttfaLogged) {
                    ttfaLogged = true
                    val ttfaMs = (System.nanoTime() - requestStartNanos) / 1_000_000.0
                    PerfStats.recordTtfa(ttfaMs, ttfaCold)
                    android.util.Log.i(
                        "GSV_TIMING",
                        "stage=ttfa phase=end duration_ms=$ttfaMs sentences=${sentences.size} mode=stream ok=true",
                    )
                }
                val h = header ?: return -1
                val count = minOf(length, h.size - headerPos)
                System.arraycopy(h, headerPos, buffer, offset, count)
                wavDigest.update(buffer, offset, count)
                headerPos += count
                return count
            }
            if (headerPos < wavHeader.size) {
                val count = minOf(length, wavHeader.size - headerPos)
                System.arraycopy(wavHeader, headerPos, buffer, offset, count)
                wavDigest.update(buffer, offset, count)
                headerPos += count
                return count
            }
            if (pcmPos >= pcm.size) {
                if (!advance()) return -1
            }
            val count = minOf(length, pcm.size - pcmPos)
            System.arraycopy(pcm, pcmPos, buffer, offset, count)
            wavDigest.update(buffer, offset, count)
            pcmPos += count
            return count
        }

        /** Returns false when no more PCM is available. */
        private fun advance(): Boolean {
            if (finished) return false
            if (sentenceIndex >= sentences.size) {
                finished = true
                return false
            }
            val wav = if (synthesizeBatch != null) {
                startBatch()
                awaitBatchResult() ?: return false
            } else {
                synthesizeOne(sentenceIndex)
            }
            sentenceIndex++
            val parsed = parseWav(wav)
            sampleRate = parsed.first
            val data = parsed.second
            if (header == null) header = wavHeader(0, sampleRate)
            pcm = data
            pcmPos = 0
            if (sentenceIndex >= sentences.size) finished = true
            return data.isNotEmpty()
        }

        private fun synthesizeOne(index: Int): ByteArray {
            val output = File(outputDir, "gsvi-stream-${UUID.randomUUID()}.wav")
            return try {
                val result = synthesize(batchRequests[index], output)
                val wav = result.readBytes()
                cleanup(result)
                wav
            } catch (error: Throwable) {
                cleanup(output)
                throw error
            }
        }

        private fun startBatch() {
            if (producerStarted) return
            producerStarted = true
            val batch = requireNotNull(synthesizeBatch)
            val outputs = sentences.map { File(outputDir, "gsvi-stream-${UUID.randomUUID()}.wav") }
            Thread({
                try {
                    batch(
                        batchRequests,
                        outputs,
                        { index, result ->
                            val wav = result.readBytes()
                            cleanup(result)
                            resultQueue.put(BatchResult(index, wav))
                        },
                        { closed },
                    )
                } catch (error: Throwable) {
                    android.util.Log.e("GSV_PIPELINE", "batch synthesis failed", error)
                    producerFailure = error
                } finally {
                    producerDone = true
                    resultQueue.put(BatchResult(-1, ByteArray(0)))
                }
            }, "gsv-tts-pipeline").start()
        }

        private fun awaitBatchResult(): ByteArray? {
            while (true) {
                val waitStartNs = System.nanoTime()
                val item = resultQueue.poll(1, TimeUnit.SECONDS)
                val waitMs = (System.nanoTime() - waitStartNs) / 1_000_000.0
                if (item == null) {
                    PerfStats.recordFallback("queue_wait_timeout")
                    producerFailure?.let { throw it }
                    if (producerDone && resultQueue.isEmpty()) return null
                    continue
                }
                if (item.index < 0) {
                    PerfStats.recordQueueWait(waitMs, "producer_done")
                    producerFailure?.let { throw it }
                    return null
                }
                PerfStats.recordQueueWait(waitMs, "vits_result")
                return item.wav
            }
        }

        private fun cleanup(result: File) {
            result.delete()
            File("${result.path}.timing.json").delete()
        }

        override fun close() {
            if (closed) return
            closed = true
            finished = true
            try {
                super.close()
            } finally {
                PerfStats.recordWavSha(wavDigest.digest().joinToString("") { "%02x".format(it) })
                onFinish()
            }
        }

        private fun parseWav(wav: ByteArray): Pair<Int, ByteArray> {
            require(wav.size >= 44 && String(wav, 0, 4, Charsets.US_ASCII) == "RIFF") {
                "synthesized output is not a WAV"
            }
            var rate = 32_000
            var dataOffset = 44
            var dataSize = wav.size - 44
            var pos = 12
            while (pos + 8 <= wav.size) {
                val id = String(wav, pos, 4, Charsets.US_ASCII)
                val size = ByteBuffer.wrap(wav, pos + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
                if (id == "fmt " && size >= 16) {
                    rate = ByteBuffer.wrap(wav, pos + 12, 4).order(ByteOrder.LITTLE_ENDIAN).int
                } else if (id == "data") {
                    dataOffset = pos + 8
                    dataSize = size.coerceAtMost(wav.size - dataOffset)
                    break
                }
                pos += 8 + size + (size and 1)
            }
            return rate to wav.copyOfRange(dataOffset, dataOffset + dataSize)
        }

        private fun wavHeader(dataSize: Int, rate: Int): ByteArray =
            ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
                put("RIFF".toByteArray(Charsets.US_ASCII))
                putInt(36 + dataSize)
                put("WAVE".toByteArray(Charsets.US_ASCII))
                put("fmt ".toByteArray(Charsets.US_ASCII))
                putInt(16)
                putShort(1)
                putShort(1)
                putInt(rate)
                putInt(rate * 2)
                putShort(2)
                putShort(16)
                put("data".toByteArray(Charsets.US_ASCII))
                putInt(dataSize)
            }.array()
    }

    companion object {
        const val DEFAULT_COMPUTER_UPSTREAM = "http://192.168.31.90:5000"
        // The root bridge owns 127.0.0.1 so other apps can reach this gateway on Android 17.
        private const val LOOPBACK = "127.0.0.2"
        private const val LOCAL_READY_TIMEOUT_MILLIS = 20_000L
        internal const val MAX_SENTENCE_CHARS = 24
        private const val MAX_REFERENCE_BYTES = 50 * 1024 * 1024
        private const val MAX_REFERENCE_BASE64_CHARS = ((MAX_REFERENCE_BYTES + 2) / 3) * 4
        private val LOGGER = Logger.getLogger(LocalOpenAiServer::class.java.name)
        private val MARKDOWN_LINK = Regex("!?\\[([^\\]]*)\\]\\([^)]*\\)")
        private val URL_PATTERN = Regex("https?://[^\\s<>()\\[\\]，。！？；：、]+", RegexOption.IGNORE_CASE)
        private val EMOJI = Regex("[\\p{So}\\u2600-\\u27BF\\uFE0F\\u200D\\u20E3]+")
        private val LIST_MARKER = Regex("(?m)^\\s*(?:[-*+•]|\\d+[.)、])\\s*")
    }
}
