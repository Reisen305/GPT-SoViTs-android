package ai.gsv.mobile

import fi.iki.elonen.NanoHTTPD
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.URL
import java.nio.file.Files
import java.util.Base64
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class LocalOpenAiServerTest {
    private val root = Files.createTempDirectory("gsv-openai-test-").toFile()
    private var server: LocalOpenAiServer? = null
    private val upstreamServers = mutableListOf<NanoHTTPD>()

    @After
    fun cleanup() {
        server?.stop()
        upstreamServers.forEach(NanoHTTPD::stop)
        root.deleteRecursively()
    }

    @Test
    fun omittedReferenceUsesPresetAndReturnsWav() {
        var captured: SynthesisRequest? = null
        val wav = "RIFF-fake-WAVE".toByteArray()
        startServer(
            isReady = { true },
            synthesize = { request, output ->
                captured = request
                output.writeBytes(wav)
                output
            },
        )

        val response = post("/v1/audio/speech", 
            JSONObject()
                .put("model", "gpt-sovits-local")
                .put("voice", "loaded-artifact")
                .put("input", "Hello from the local API")
                .put("language", "en")
                .put("response_format", "wav")
                .put("temperature", 0.8)
                .put("top_p", 0.9)
                .put("top_k", 20)
                .put("repetition_penalty", 1.2)
                .put("speed", 1.1)
                .put("sample_steps", 24)
                .put("seed", 1234),
        )

        assertEquals(200, response.status)
        assertEquals("audio/wav", response.contentType.substringBefore(';'))
        assertEquals("QNN HTP (test)", response.backend)
        assertArrayEquals(wav, response.body)
        val request = assertNotNull(captured).let { captured!! }
        assertEquals("Hello from the local API", request.text)
        assertEquals("en", request.language)
        assertEquals(1234L, request.seed)
        assertEquals(0.8f, request.options.temperature)
        assertEquals(0.9f, request.options.topP)
        assertEquals(20, request.options.topK)
        assertEquals(1.2f, request.options.repetitionPenalty)
        assertEquals(1.1f, request.options.speedFactor)
        assertEquals(24, request.options.sampleSteps)
        assertNull(request.reference)
    }

    @Test
    fun temporaryReferenceIsDecodedForOneRequest() {
        val requestLock = Any()
        var decodedSource: File? = null
        var decodedExactSamples: Int? = null
        var captured: SynthesisRequest? = null
        val encoded = Base64.getEncoder().encodeToString("encoded-audio".toByteArray())
            .chunked(4)
            .joinToString("\n")
        val expectedReference = ReferenceInput(
            pcm16k = floatArrayOf(0.1f),
            pcm32k = floatArrayOf(0.1f, 0.2f),
            text = "temporary prompt",
            language = "zh",
        )
        startServer(
            isReady = { true },
            exactSamples = { 80_000 },
            requestLock = requestLock,
            decodeReference = { source, text, language, exact ->
                assertTrue(Thread.holdsLock(requestLock))
                decodedSource = source
                decodedExactSamples = exact
                assertArrayEquals("encoded-audio".toByteArray(), source.readBytes())
                assertEquals("temporary prompt", text)
                assertEquals("zh", language)
                expectedReference
            },
            synthesize = { request, output ->
                assertTrue(Thread.holdsLock(requestLock))
                captured = request
                output.writeBytes("RIFF-reference-WAVE".toByteArray())
                output
            },
        )

        val response = post("/v1/audio/speech", 
            JSONObject()
                .put("input", "使用临时参考语音")
                .put("response_format", "wav")
                .put("reference_audio", encoded)
                .put("reference_text", "temporary prompt")
                .put("reference_language", "zh"),
        )

        assertEquals(200, response.status)
        assertEquals(80_000, decodedExactSamples)
        assertFalse(requireNotNull(decodedSource).exists())
        assertTrue(captured?.reference === expectedReference)
    }

    @Test
    fun unavailableModelReturnsOpenAiServiceUnavailableError() {
        startServer(
            isReady = { false },
            synthesize = { _, _ -> error("must not synthesize") },
        )

        val response = post("/v1/audio/speech", JSONObject().put("input", "not ready"))
        assertEquals(503, response.status)
        val error = JSONObject(response.body.toString(Charsets.UTF_8)).getJSONObject("error")
        assertEquals("server_error", error.getString("type"))
        assertTrue(error.getString("message").contains("not loaded"))
    }

    @Test
    fun gsvRequestPrefersComputerAndIdentifiesBackend() {
        val wav = fakeWav()
        var capturedBody = ""
        val upstream = startUpstream(wav) { capturedBody = it }
        startServer(
            isReady = { false },
            synthesize = { _, _ -> error("local synthesis must not run") },
            upstreamBaseUrl = "http://127.0.0.1:$upstream",
        )

        val response = post(
            "/tts",
            JSONObject().put("text", "电脑在线时使用电脑合成。").put("text_language", "多语种混合"),
        )

        assertEquals(200, response.status)
        assertEquals("computer", response.backend)
        assertArrayEquals(wav, response.body)
        assertEquals("电脑在线时使用电脑合成。", JSONObject(capturedBody).getString("text"))
    }

    @Test
    fun gsvRequestFallsBackAndSanitizesAssistantText() {
        var captured: SynthesisRequest? = null
        val wav = fakeWav()
        startServer(
            isReady = { true },
            synthesize = { request, output ->
                captured = request
                output.writeBytes(wav)
                output
            },
            upstreamBaseUrl = "http://127.0.0.1:1",
        )

        val response = post(
            "/tts",
            JSONObject()
                .put("text", "- 明天北京最高气温15℃ 🌅\n看看[故宫](https://example.com/a)和**昆明湖**。\nhttps://baike.sogou.com/v1")
                .put("text_language", "多语种混合"),
        )

        assertEquals(200, response.status)
        assertEquals("android-local", response.backend)
        // Two sanitized sentences are streamed as one WAV (single header + concatenated PCM).
        val sentences = server!!.splitIntoSentences("明天北京最高气温15摄氏度。看看故宫和昆明湖。")
        assertTrue(sentences.size >= 2)
        assertTrue(sentences.all { it.length <= 12 })
        assertEquals(44 + 8 * sentences.size, response.body.size)
        assertEquals(0, java.nio.ByteBuffer.wrap(response.body, 40, 4)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN).int)
        assertEquals(sentences.last(), captured?.text)
        assertEquals("zh", captured?.language)
    }

    @Test
    fun gsvRequestUsesBatchPipelineAndKeepsSentenceOrder() {
        val wav = fakeWav()
        val completed = mutableListOf<String>()
        var batchCalls = 0
        startServer(
            isReady = { true },
            synthesize = { _, _ -> error("serial synthesis must not be used") },
            synthesizeBatch = { requests, outputs, onResult, _ ->
                batchCalls++
                requests.forEachIndexed { index, request ->
                    outputs[index].writeBytes(wav)
                    synchronized(completed) { completed += request.text }
                    onResult(index, outputs[index])
                }
                outputs
            },
        )

        val text = "明天北京最高气温15摄氏度。看看故宫和昆明湖。"
        val response = post(
            "/tts",
            JSONObject()
                .put("text", text)
                .put("text_language", "多语种混合"),
        )

        assertEquals(200, response.status)
        assertEquals(1, batchCalls)
        val sentences = requireNotNull(server).splitIntoSentences(text)
        assertEquals(sentences, synchronized(completed) { completed.toList() })
        assertEquals(44 + 8 * sentences.size, response.body.size)
    }

    @Test
    fun gsvRequestStreamsVariableLengthSentencesWithoutTrimming() {
        val sentenceLengths = listOf(8, 16, 4)
        val completed = mutableListOf<String>()
        startServer(
            isReady = { true },
            synthesize = { _, _ -> error("serial synthesis must not be used") },
            synthesizeBatch = { requests, outputs, onResult, _ ->
                requests.forEachIndexed { index, request ->
                    val pcm = ByteArray(sentenceLengths[index % sentenceLengths.size]) {
                        (index * 16 + it).toByte()
                    }
                    outputs[index].writeBytes(wavOf(pcm))
                    synchronized(completed) { completed += request.text }
                    onResult(index, outputs[index])
                }
                outputs
            },
        )

        val text = "第一句比较长一些。第二句。第三句中等长度。"
        val response = post(
            "/tts",
            JSONObject()
                .put("text", text)
                .put("text_language", "多语种混合"),
        )

        assertEquals(200, response.status)
        val sentences = requireNotNull(server).splitIntoSentences(text)
        assertEquals(3, sentences.size)
        assertEquals(sentences, synchronized(completed) { completed.toList() })
        assertEquals(44 + sentenceLengths.sum(), response.body.size)
        var offset = 44
        sentenceLengths.forEachIndexed { index, size ->
            val expected = ByteArray(size) { (index * 16 + it).toByte() }
            assertArrayEquals(expected, response.body.copyOfRange(offset, offset + size))
            offset += size
        }
    }

    @Test
    fun gsvRequestWaitsForLocalModelBeforeFallback() {
        val ready = AtomicBoolean(false)
        val wav = fakeWav()
        startServer(
            isReady = ready::get,
            synthesize = { _, output ->
                output.writeBytes(wav)
                output
            },
            upstreamBaseUrl = "http://127.0.0.1:1",
        )
        Thread {
            Thread.sleep(150)
            ready.set(true)
        }.start()

        val response = post("/tts", JSONObject().put("text", "等待本地模型加载"))

        assertEquals(200, response.status)
        assertEquals("android-local", response.backend)
        assertArrayEquals(wav, response.body)
    }

    @Test
    fun invalidComputerAudioFallsBackToLocalModel() {
        val upstream = startUpstream("not audio".toByteArray())
        var called = false
        startServer(
            isReady = { true },
            synthesize = { request, output ->
                called = true
                output.writeBytes(fakeWav())
                output
            },
            upstreamBaseUrl = "http://127.0.0.1:$upstream",
        )

        val response = post("/tts", JSONObject().put("text", "本地兜底测试"))

        assertEquals(200, response.status)
        assertEquals("android-local", response.backend)
        assertTrue(called)
    }

    @Test
    fun emojiOnlyGsvRequestReturnsSilentWavWithoutModel() {
        startServer(
            isReady = { false },
            synthesize = { _, _ -> error("local synthesis must not run") },
            upstreamBaseUrl = "http://127.0.0.1:1",
        )

        val response = post("/tts", JSONObject().put("text", "🌅✅"))

        assertEquals(200, response.status)
        assertEquals("android-local", response.backend)
        assertEquals("RIFF", String(response.body, 0, 4, Charsets.US_ASCII))
        assertEquals(3_244, response.body.size)
    }

    @Test
    fun speechRequestsReportActiveLifecycle() {
        val starts = AtomicInteger()
        val finishes = AtomicInteger()
        val wav = fakeWav()
        startServer(
            isReady = { true },
            synthesize = { _, output ->
                assertEquals(1, starts.get())
                assertEquals(0, finishes.get())
                output.writeBytes(wav)
                output
            },
            upstreamBaseUrl = "http://127.0.0.1:1",
            onRequestStart = starts::incrementAndGet,
            onRequestFinish = finishes::incrementAndGet,
        )

        val response = post("/tts", JSONObject().put("text", "请求生命周期"))

        assertEquals(200, response.status)
        assertEquals(1, starts.get())
        assertEquals(1, finishes.get())
    }

    @Test
    fun failedSpeechRequestStillFinishesActiveLifecycle() {
        val starts = AtomicInteger()
        val finishes = AtomicInteger()
        startServer(
            isReady = { false },
            synthesize = { _, _ -> error("must not synthesize") },
            upstreamBaseUrl = "http://127.0.0.1:1",
            onRequestStart = starts::incrementAndGet,
            onRequestFinish = finishes::incrementAndGet,
        )

        val response = post("/v1/audio/speech", JSONObject().put("input", "not ready"))

        assertEquals(503, response.status)
        assertEquals(1, starts.get())
        assertEquals(1, finishes.get())
    }

    private fun startServer(
        isReady: () -> Boolean,
        exactSamples: () -> Int? = { null },
        requestLock: Any = Any(),
        synthesize: (SynthesisRequest, File) -> File,
        synthesizeBatch: ((List<SynthesisRequest>, List<File>, (Int, File) -> Unit, () -> Boolean) -> List<File>)? = null,
        decodeReference: (File, String, String, Int?) -> ReferenceInput = { _, _, _, _ ->
            error("reference decoder must not be called")
        },
        upstreamBaseUrl: String = "",
        onRequestStart: () -> Unit = {},
        onRequestFinish: () -> Unit = {},
    ) {
        val port = freeLoopbackPort()
        server = LocalOpenAiServer(
            port = port,
            outputDir = File(root, "runtime"),
            isReady = isReady,
            backendName = { "QNN HTP (test)" },
            referenceExactPcm16kSamples = exactSamples,
            synthesize = synthesize,
            synthesizeBatch = synthesizeBatch,
            requestLock = requestLock,
            decodeReferenceFile = decodeReference,
            upstreamBaseUrl = upstreamBaseUrl,
            onRequestStart = onRequestStart,
            onRequestFinish = onRequestFinish,
        ).also { it.start(NanoHTTPD.SOCKET_READ_TIMEOUT, false) }
    }

    private fun post(path: String, body: JSONObject): HttpResult {
        val endpoint = requireNotNull(server).endpoint.substringBefore("/v1")
        val connection = URL("$endpoint$path").openConnection() as HttpURLConnection
        connection.requestMethod = "POST"
        connection.connectTimeout = 5_000
        connection.readTimeout = 5_000
        connection.doOutput = true
        connection.setRequestProperty("Content-Type", "application/json")
        val request = body.toString().toByteArray(Charsets.UTF_8)
        connection.setFixedLengthStreamingMode(request.size)
        return try {
            connection.outputStream.use { it.write(request) }
            val status = connection.responseCode
            val response = (if (status in 200..299) connection.inputStream else connection.errorStream)
                ?.use { it.readBytes() }
                ?: ByteArray(0)
            HttpResult(
                status = status,
                contentType = connection.contentType.orEmpty(),
                backend = connection.getHeaderField("X-GSV-Backend"),
                body = response,
            )
        } finally {
            connection.disconnect()
        }
    }

    private fun startUpstream(body: ByteArray, onRequest: (String) -> Unit = {}): Int {
        val upstream = object : NanoHTTPD("127.0.0.1", 0) {
            override fun serve(session: IHTTPSession): Response {
                val length = requireNotNull(session.headers["content-length"]).toInt()
                val request = ByteArray(length)
                var offset = 0
                while (offset < length) {
                    val count = session.inputStream.read(request, offset, length - offset)
                    require(count > 0)
                    offset += count
                }
                onRequest(request.toString(Charsets.UTF_8))
                return newFixedLengthResponse(
                    Response.Status.OK,
                    "audio/wav",
                    ByteArrayInputStream(body),
                    body.size.toLong(),
                )
            }
        }
        upstream.start(NanoHTTPD.SOCKET_READ_TIMEOUT, false)
        upstreamServers += upstream
        return upstream.listeningPort
    }

    private fun fakeWav(): ByteArray = wavOf(ByteArray(8) { (it * 100).toByte() })

    private fun wavOf(pcm: ByteArray): ByteArray {
        val buffer = java.nio.ByteBuffer.allocate(44 + pcm.size).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        buffer.put("RIFF".toByteArray(Charsets.US_ASCII))
        buffer.putInt(36 + pcm.size)
        buffer.put("WAVE".toByteArray(Charsets.US_ASCII))
        buffer.put("fmt ".toByteArray(Charsets.US_ASCII))
        buffer.putInt(16)
        buffer.putShort(1)
        buffer.putShort(1)
        buffer.putInt(32_000)
        buffer.putInt(64_000)
        buffer.putShort(2)
        buffer.putShort(16)
        buffer.put("data".toByteArray(Charsets.US_ASCII))
        buffer.putInt(pcm.size)
        buffer.put(pcm)
        return buffer.array()
    }

    private fun freeLoopbackPort(): Int = ServerSocket(
        0,
        1,
        InetAddress.getByName("127.0.0.1"),
    ).use { it.localPort }

    private data class HttpResult(
        val status: Int,
        val contentType: String,
        val backend: String?,
        val body: ByteArray,
    )
}
