package ai.gsv.mobile

import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.TensorBuffer
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

private data class T2sOutput(
    val index: Int,
    val output: File,
    val semantics: IntArray,
    val textPadded: IntArray,
    val textMask: FloatArray,
    val trace: TimingTrace,
)

private sealed interface T2sEvent {
    data class Item(val value: T2sOutput) : T2sEvent
    object Done : T2sEvent
    data class Failed(val error: Throwable) : T2sEvent
}

private inline fun <T> Module.useModule(block: (Module) -> T): T = try {
    block(this)
} finally {
    destroy()
}

class LitertVitsNpuBackend : ExecutionBackend {
    override fun supports(model: ModelPackage): Boolean {
        if (model.executor != "torchscript-cpu-staged" || !model.deployable) return false
        val manifest = runCatching { ModelRuntimeManager.load(model, root) }.getOrNull().also {
            if (it == null) Log.w("GSV_VITS_SPLIT", "supports: manifest load failed")
        } ?: return false
        val missing = requiredFiles(manifest).filterNot { it.isFile && it.length() > 0L }
        if (missing.isNotEmpty()) Log.w("GSV_VITS_SPLIT", "supports: missing ${missing.joinToString { it.path }}")
        return missing.isEmpty()
    }

    override fun open(model: ModelPackage): ExecutionSession {
        Log.i("GSV_VITS_SPLIT", "open requested")
        return LitertVitsNpuSession(model)
    }

    internal companion object {
        val root: File get() = VoiceRoleManager.currentRoot()
        val runtimeDir: File = File("/data/local/tmp/litert-cli/r8test")

        fun requiredFiles(manifest: LitertModelManifest): List<File> = listOf(
            File(root, "t2s_int8.tflite"),
            File(root, "t2s_litert.pt"),
            File(root, "refer.bin"),
            File(root, "sv_emb.bin"),
            File(root, "prompt_semantic.bin"),
            File(manifest.vitsModelPath),
            File(runtimeDir, "libgsv_vits_jni.so"),
            File(runtimeDir, "libLiteRtDispatch_MediaTek.so"),
            File(runtimeDir, "libLiteRtCompilerPlugin_MediaTek.so"),
        ) + manifest.vitsTiersOrFallback().map { File(it.path) } +
            if (manifest.isSplitVits) {
                listOf(File(manifest.vitsAcousticPath), File(manifest.vitsVocoderPath))
            } else {
                emptyList()
            }
    }
}

private class LitertVitsNpuSession(private val model: ModelPackage) : ExecutionSession {
    private val manifest = ModelRuntimeManager.load(model, LitertVitsNpuBackend.root)
    override val displayName = if (manifest.isSplitVits) {
        "Android CPU + LiteRT INT8 T2S + CPU acoustic + GPU vocoder (experimental)"
    } else if (manifest.vitsAccelerator == "gpu") {
        "Android CPU + LiteRT INT8 T2S + GPU VITS (experimental)"
    } else {
        "Android CPU + LiteRT INT8 T2S + NPU VITS (experimental)"
    }

    private val vitsTiers = manifest.vitsTiersOrFallback().sortedBy { it.semanticCapacity }
    private val vitsHandles = mutableMapOf<Int, Long>()
    private val environment = Environment.create()
    private var vocoderModel: CompiledModel? = null
    private var vocoderInputs: List<TensorBuffer> = emptyList()
    private var vocoderOutputs: List<TensorBuffer> = emptyList()
    private val t2sModel: CompiledModel
    private var t2sHandle: Long = 0L
    private var t2sStepHandle: Long = 0L
    private var bertModule: Module? = null
    private val frontend: FullTextFrontend
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>
    private val refer: FloatArray
    private val speakerEmbedding: FloatArray
    private val promptSemantic: LongArray
    private val bertCache = object : LinkedHashMap<String, FloatArray>(128, 0.75f, true) {
        override fun removeEldestEntry(
            eldest: MutableMap.MutableEntry<String, FloatArray>?,
        ): Boolean = size > 128
    }

    init {
        try {
            GsvPerfConfig.load(LitertVitsNpuBackend.root)
            val options = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(GsvPerfConfig.prefillThreads, 0x23, null)
            }
            t2sModel = CompiledModel.create(
                File(LitertVitsNpuBackend.root, "t2s_int8.tflite").absolutePath,
                options,
                environment,
            )
            inputs = t2sModel.createInputBuffers()
            outputs = t2sModel.createOutputBuffers()
            createT2sRunner()
            frontend = FullTextFrontend(model.runtimeFile("runtime/frontend"))
            refer = readFloats(File(LitertVitsNpuBackend.root, "refer.bin"))
            speakerEmbedding = readFloats(File(LitertVitsNpuBackend.root, "sv_emb.bin"))
            promptSemantic = readInts(File(LitertVitsNpuBackend.root, "prompt_semantic.bin")).map { it.toLong() }.toLongArray()

            getVitsHandle(vitsTiers.last())
            if (manifest.isSplitVits) createVocoderRunner()
            verifyJniArtifact()

            require(inputs.size == 3 && outputs.size == 3) { "unexpected T2S signature" }
            require(refer.size == manifest.vocab * manifest.referFrames) { "bad refer size ${refer.size}" }
            require(speakerEmbedding.size == manifest.svDim) { "bad sv_emb size ${speakerEmbedding.size}" }
            require(promptSemantic.size == manifest.promptSemanticLen) {
                "bad prompt semantic size ${promptSemantic.size}, expected ${manifest.promptSemanticLen}"
            }
            manifest.verifyArtifacts(LitertVitsNpuBackend.root)
            vitsTiers.forEach { manifest.verifyTierArtifact(it) }
            warmUp()
        } catch (error: Throwable) {
            Log.e("GSV_VITS_SPLIT", "VITS backend open failed", error)
            if (t2sHandle != 0L) runCatching { GsvVitsNative.nativeDestroyT2s(t2sHandle) }
            vitsHandles.values.forEach { handle -> runCatching { GsvVitsNative.nativeDestroy(handle) } }
            vitsHandles.clear()
            runCatching { environment.close() }
            throw error
        }
    }

    private fun createT2sRunner(): Long {
        val stepPath = File(LitertVitsNpuBackend.root, "t2s_step_pos_c502.tflite")
        if (stepPath.isFile) {
            runCatching {
                t2sStepHandle = GsvVitsNative.nativeCreateT2sStep(
                    stepPath.path,
                    manifest.layers,
                    manifest.compactLength,
                    manifest.compactLength + manifest.semanticCapacity,
                    manifest.hidden,
                    GsvPerfConfig.t2sThreads,
                    0,  // kLiteRtCpuKernelModeDelegate
                )
                require(t2sStepHandle != 0L) { "native T2S step runner failed" }
                Log.i("GSV_T2S_STEP", "created ${stepPath.path}")
                return t2sStepHandle
            }.onFailure { error ->
                t2sStepHandle = 0L
                PerfStats.recordFallback("t2s_step_to_torchscript")
                Log.w("GSV_T2S_STEP", "fallback to TorchScript", error)
            }
        }
        val modulePath = File(LitertVitsNpuBackend.root, "t2s_litert.pt").path
        val handle = try {
            GsvVitsNative.nativeCreateT2sWithSpec(
                modulePath,
                manifest.layers,
                manifest.compactLength,
                manifest.hidden,
            )
        } catch (error: UnsatisfiedLinkError) {
            require(LitertModelManifest.matchesLegacyJniSpec(manifest)) {
                "installed libgsv_vits_jni.so does not support manifest shapes; rebuild the JNI library"
            }
            GsvVitsNative.nativeCreateT2s(modulePath)
        }
        require(handle != 0L) { "native T2S runner failed" }
        t2sHandle = handle
        return handle
    }

    private fun createVocoderRunner() {
        val options = CompiledModel.Options(setOf(Accelerator.GPU, Accelerator.CPU))
        val model = CompiledModel.create(File(manifest.vitsVocoderPath).absolutePath, options, environment)
        val inputs = model.createInputBuffers()
        val outputs = model.createOutputBuffers()
        require(inputs.size == 1 && outputs.size == 1) { "unexpected vocoder signature" }
        vocoderModel = model
        vocoderInputs = inputs
        vocoderOutputs = outputs
        Log.i("GSV_VITS_SPLIT", "GPU vocoder created: ${manifest.vitsVocoderPath}")
    }

    private fun runVocoder(mel: FloatArray): FloatArray {
        val model = vocoderModel
        if (model == null || vocoderInputs.isEmpty() || vocoderOutputs.isEmpty()) {
            throw IllegalStateException("GPU vocoder is not initialized")
        }
        vocoderInputs[0].writeFloat(mel)
        model.run(vocoderInputs, vocoderOutputs)
        return vocoderOutputs[0].readFloat()
    }

    private fun createVitsRunner(tier: VitsTier): Long {
        val modelPath = if (manifest.isSplitVits) {
            File(manifest.vitsAcousticPath).absolutePath
        } else {
            File(tier.path).absolutePath
        }
        val outputSamples = if (manifest.isSplitVits) manifest.vitsAcousticSamples else tier.audioSamples
        val libraryDir = LitertVitsNpuBackend.runtimeDir.absolutePath
        val nativeMode = when {
            manifest.modelVersion.startsWith("v5") && manifest.vitsAccelerator == "gpu" -> 9
            manifest.modelVersion.startsWith("v5") && manifest.vitsAccelerator == "npu" -> 10
            manifest.modelVersion.startsWith("v5") -> 3
            manifest.vitsAccelerator == "gpu" -> 7
            else -> 0
        }
        val handle = try {
            GsvVitsNative.nativeCreateWithSpecEx(
                modelPath,
                libraryDir,
                manifest.textCapacity,
                manifest.vocab,
                manifest.referFrames,
                manifest.svDim,
                tier.semanticCapacity,
                outputSamples,
                nativeMode,
            )
        } catch (error: UnsatisfiedLinkError) {
            PerfStats.recordFallback("vits_legacy_jni")
            require(
                LitertModelManifest.matchesLegacyVitsSpec(manifest) &&
                    tier.semanticCapacity == LitertModelManifest.legacyDefaults.semanticCapacity,
            ) {
                "installed libgsv_vits_jni.so does not support this VITS tier; rebuild the JNI library"
            }
            GsvVitsNative.nativeCreate(modelPath, libraryDir)
        }
        require(handle != 0L) { "native VITS runner failed for tier ${tier.semanticCapacity}" }
        return handle
    }

    private fun getVitsHandle(tier: VitsTier): Long = vitsHandles.getOrPut(tier.semanticCapacity) {
        createVitsRunner(tier)
    }

    private fun verifyJniArtifact() {
        if (manifest.jniSha.isBlank()) return
        val path = try {
            GsvVitsNative.nativeLibraryPath()
        } catch (error: UnsatisfiedLinkError) {
            throw IllegalStateException(
                "installed libgsv_vits_jni.so cannot report its path for sha verification",
                error,
            )
        }
        manifest.verifyJniLibrary(File(path))
    }

    private fun bert(): Module {
        bertModule?.let { return it }
        val loaded = Module.load(model.runtimeFile("runtime/bert.pt").path)
        bertModule = loaded
        return loaded
    }

    private fun warmUp() {
        inputs[0].writeInt(IntArray(manifest.phoneCapacity))
        inputs[1].writeFloat(FloatArray(manifest.phoneCapacity * 1024))
        inputs[2].writeFloat(FloatArray(manifest.phoneCapacity))
        t2sModel.run(inputs, outputs)
        outputs[0].readFloat()
        val keyFlat = outputs[1].readFloat()
        val valueFlat = outputs[2].readFloat()

        val options = SynthesisOptions()
        val y = LongArray(promptSemantic.size + 1)
        if (t2sStepHandle != 0L) {
            GsvVitsNative.nativeRunT2sStep(
                t2sStepHandle,
                y,
                keyFlat,
                valueFlat,
                options.topK,
                options.temperature,
                options.topP,
                options.repetitionPenalty,
                maxSteps = 2,
                eos = manifest.eos,
                seed = 7,
                generated = IntArray(2),
            )
        } else {
            GsvVitsNative.nativeRunT2s(
                t2sHandle,
                y,
                keyFlat,
                valueFlat,
                options.topK,
                options.temperature,
                options.topP,
                options.repetitionPenalty,
                maxSteps = 2,
                eos = manifest.eos,
                generated = IntArray(2),
            )
        }
        Log.i("GSV_LITERT", "T2S warm-up OK (LiteRT + 2 native steps)")
        if (GsvPerfConfig.vitsWarmup) {
            vitsTiers.forEach { tier ->
                val dummySemantics = IntArray(tier.semanticCapacity) { 0 }
                val dummyText = IntArray(manifest.textCapacity) { 0 }
                val audio = TimingContext.measure("vits.warmup") {
                    runVits(dummySemantics, dummyText, FloatArray(manifest.textCapacity) { 1f })
                }
                Log.i(
                    "GSV_LITERT",
                    "VITS warm-up OK tier=${tier.semanticCapacity} samples=${audio.size}",
                )
            }
        }
    }

    override fun synthesize(request: SynthesisRequest, output: File): File {
        val trace = TimingTrace("synthesis.litert.t2s", output)
        return try {
            val prepared = runT2s(0, request, output, trace)
            val audio = TimingContext.with(trace) {
                TimingContext.measure("vits.npu") {
                    runVits(prepared.semantics, prepared.textPadded, prepared.textMask)
                }
            }
            TimingContext.with(trace) {
                TimingContext.measure("pcm.wav") { writePcmWav(output, audio) }
            }
            trace.finish(true)
            output
        } catch (error: Throwable) {
            trace.finish(false, error)
            throw error
        }
    }

    override fun synthesizeBatch(
        requests: List<SynthesisRequest>,
        outputs: List<File>,
        onResult: (Int, File) -> Unit,
        shouldStop: () -> Boolean,
    ): List<File> {
        require(requests.size == outputs.size) { "requests/outputs size mismatch" }
        if (requests.isEmpty()) return emptyList()
        if (requests.size == 1) {
            val result = synthesize(requests[0], outputs[0])
            onResult(0, result)
            return listOf(result)
        }

        // Capacity 1 lets T2S start sentence i+1 while VITS is still rendering i.
        val semanticQueue = ArrayBlockingQueue<T2sEvent>(1)
        val batchStartNs = System.nanoTime()
        val failure = AtomicReference<Throwable?>(null)
        val t2sExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "gsv-t2s-worker") }
        val vitsExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "gsv-vits-worker") }

        val t2sFuture = t2sExecutor.submit {
            try {
                for ((index, request) in requests.withIndex()) {
                    if (shouldStop()) break
                    val trace = TimingTrace("synthesis.litert.t2s", outputs[index])
                    val prepared = runT2s(index, request, outputs[index], trace)
                    PerfStats.recordProducerComplete((System.nanoTime() - batchStartNs) / 1_000_000.0)
                    semanticQueue.put(T2sEvent.Item(prepared))
                    PerfStats.recordQueueDepth(semanticQueue.size, "producer_put")
                }
                semanticQueue.put(T2sEvent.Done)
            } catch (error: Throwable) {
                if (error is InterruptedException) Thread.currentThread().interrupt()
                semanticQueue.offer(T2sEvent.Failed(error))
            }
        }

        val vitsFuture = vitsExecutor.submit {
            try {
                while (true) {
                    val waitStartNs = System.nanoTime()
                    val event = semanticQueue.take()
                    PerfStats.recordQueueWait((System.nanoTime() - waitStartNs) / 1_000_000.0, "t2s_to_vits")
                    PerfStats.recordQueueDepth(semanticQueue.size, "consumer_take")
                    when (event) {
                        T2sEvent.Done -> break
                        is T2sEvent.Failed -> {
                            failure.compareAndSet(null, event.error)
                            break
                        }
                        is T2sEvent.Item -> {
                            val item = event.value
                            if (shouldStop()) {
                                item.trace.finish(true)
                                continue
                            }
                            try {
                                val audio = TimingContext.with(item.trace) {
                                    TimingContext.measure("vits.npu") {
                                        runVits(item.semantics, item.textPadded, item.textMask)
                                    }
                                }
                                TimingContext.with(item.trace) {
                                    TimingContext.measure("pcm.wav") {
                                        writePcmWav(item.output, audio)
                                    }
                                }
                                item.trace.finish(true)
                                Log.i(
                                    "GSV_BATCH",
                                    "onResult index=${item.index} tokens=${item.semantics.size} " +
                                        "file=${item.output.name}",
                                )
                                onResult(item.index, item.output)
                            } catch (error: Throwable) {
                                item.trace.finish(false, error)
                                failure.compareAndSet(null, error)
                                break
                            }
                        }
                    }
                }
            } catch (error: Throwable) {
                failure.compareAndSet(null, error)
            }
        }

        try {
            vitsFuture.get()
        } finally {
            t2sFuture.cancel(true)
            t2sExecutor.shutdownNow()
            vitsExecutor.shutdownNow()
        }
        failure.get()?.let { throw it }
        return outputs
    }

    private fun runT2s(
        index: Int,
        request: SynthesisRequest,
        output: File,
        trace: TimingTrace,
    ): T2sOutput = TimingContext.with(trace) {
        require(request.text.isNotBlank()) { "text must not be empty" }
        requireOptions(model, request.options, request.seed)
        requireReferenceInput(model, request.reference)

        val prepared = TimingContext.measure("frontend.prepare") {
            frontend.prepare(request.text, request.language)
        }
        val bertFeatures = TimingContext.measure("bert.inference") {
            val features = FloatArray(prepared.phoneIds.size * 1024)
            prepared.bertSpans.forEach { span ->
                val key = span.tokenIds.contentToString() + "|" + span.word2ph.contentToString()
                val cached = synchronized(bertCache) { bertCache[key] }
                PerfStats.recordCache("bert", cached != null)
                val result = cached ?: run {
                    val shape = longArrayOf(1, span.tokenIds.size.toLong())
                    val computed = bert().forward(
                        IValue.from(Tensor.fromBlob(span.tokenIds, shape)),
                        IValue.from(Tensor.fromBlob(LongArray(span.tokenIds.size) { 1L }, shape)),
                        IValue.from(Tensor.fromBlob(LongArray(span.tokenIds.size) { 0L }, shape)),
                        IValue.from(Tensor.fromBlob(span.word2ph, longArrayOf(span.word2ph.size.toLong()))),
                    ).toTensor().dataAsFloatArray
                    synchronized(bertCache) { bertCache[key] = computed }
                    computed
                }
                require(result.size == span.phoneCount * 1024) { "BERT output size mismatch" }
                result.copyInto(features, span.phoneOffset * 1024)
            }
            features
        }

        val phoneLength = minOf(prepared.phoneIds.size, manifest.phoneCapacity)
        require(phoneLength > 0) { "empty phone sequence" }
        val phoneIds = LongArray(manifest.phoneCapacity)
        prepared.phoneIds.copyInto(phoneIds, 0, 0, phoneLength)
        val phoneIdsInt = IntArray(manifest.phoneCapacity) { phoneIds[it].toInt() }
        val textValid = FloatArray(manifest.phoneCapacity) { if (it < phoneLength) 1f else 0f }
        val bertPadded = FloatArray(manifest.phoneCapacity * 1024)
        bertFeatures.copyInto(bertPadded, 0, 0, minOf(bertFeatures.size, bertPadded.size))

        val logits = TimingContext.measure("t2s.prefill.litert") {
            inputs[0].writeInt(phoneIdsInt)
            inputs[1].writeFloat(bertPadded)
            inputs[2].writeFloat(textValid)
            t2sModel.run(inputs, outputs)
            outputs[0].readFloat()
        }
        val keyFlat = outputs[1].readFloat()
        val valueFlat = outputs[2].readFloat()
        require(keyFlat.size == manifest.layers * manifest.compactLength * manifest.hidden)

        val firstToken = sampleToken(
            logits.copyOfRange(0, logits.size - 1),
            promptSemantic,
            request.options,
            request.seed,
            excludeEos = true,
        )
        val yValues = LongArray(promptSemantic.size + 1).also {
            promptSemantic.copyInto(it)
            it[it.lastIndex] = firstToken.toLong()
        }
        val generated = IntArray(manifest.semanticCapacity)
        val semantics = TimingContext.measure("t2s.steps") {
            val stepsStart = System.currentTimeMillis()
            val count = if (t2sStepHandle != 0L) {
                GsvVitsNative.nativeRunT2sStep(
                    t2sStepHandle,
                    yValues,
                    keyFlat,
                    valueFlat,
                    request.options.topK,
                    request.options.temperature,
                    request.options.topP,
                    request.options.repetitionPenalty,
                    manifest.semanticCapacity,
                    manifest.eos,
                    request.seed.toInt(),
                    generated,
                )
            } else {
                GsvVitsNative.nativeRunT2s(
                    t2sHandle,
                    yValues,
                    keyFlat,
                    valueFlat,
                    request.options.topK,
                    request.options.temperature,
                    request.options.topP,
                    request.options.repetitionPenalty,
                    manifest.semanticCapacity,
                    manifest.eos,
                    generated,
                )
            }
            val stepsMs = System.currentTimeMillis() - stepsStart
            Log.i("GSV_T2S", "native_steps=$count total_ms=$stepsMs output=$index")
            if (count >= 4) {
                Log.i("GSV_T2S_TOKENS", "count=$count tail=" +
                    (count - 4 until count).joinToString(",") { generated[it].toString() } +
                    " full=" + generated.copyOfRange(0, count).joinToString(","))
            }
            InferenceProgressBus.report(count, manifest.semanticCapacity)
            val result = generated.copyOfRange(0, count).toMutableList()
            if (result.isEmpty()) result += 0
            PerfStats.recordTokenHash(
                PerfStats.sha256(request.text.toByteArray()).take(16),
                count,
                PerfStats.sha256(result.toIntArray()),
            )
            result
        }

        val textPadded = IntArray(manifest.textCapacity)
        phoneIds.take(manifest.textCapacity).forEachIndexed { slot, value -> textPadded[slot] = value.toInt() }
        val textMask = FloatArray(manifest.textCapacity) { slot ->
            if (slot < phoneLength) 1f else 0f
        }
        T2sOutput(index, output, semantics.toIntArray(), textPadded, textMask, trace)
    }

    private fun runVits(semantics: IntArray, textPadded: IntArray, textMask: FloatArray): FloatArray {
        val tier = manifest.selectVitsTier(semantics.size)
        val capacity = tier.semanticCapacity
        val padValue = when (manifest.vitsPadMode) {
            "last" -> semantics.lastOrNull() ?: 0
            "silence" -> manifest.silenceTokens.firstOrNull() ?: 0
            else -> 0
        }
        val semanticPadded = IntArray(capacity) { padValue }
        semantics.take(capacity).forEachIndexed { index, value ->
            semanticPadded[index] = value
        }
        // semantic padding mask：真实 token 位置=1，补0位置=0。
        // 6 输入模型使用此 mask；5 输入基线模型忽略。
        val semanticMask = FloatArray(capacity) { index ->
            if (index < semantics.size) 1f else 0f
        }
        val refMask = FloatArray(manifest.referFrames) { 1f }
        val acousticOutput = FloatArray(
            if (manifest.isSplitVits) manifest.vitsAcousticSamples else tier.audioSamples
        )
        val svOrTextMask = if (manifest.modelVersion.startsWith("v5")) textMask else speakerEmbedding
        GsvVitsNative.nativeRun(
            getVitsHandle(tier),
            semanticPadded,
            textPadded,
            refer,
            svOrTextMask,
            refMask,
            semanticMask,
            acousticOutput,
        )
        val audio = if (manifest.isSplitVits) runVocoder(acousticOutput) else acousticOutput
        // 生成层精准裁剪：按 manifest 的静音 token 从尾部剥离，而非固定 tail。
        var effective = semantics.size
        while (effective > 0 && semantics[effective - 1] in manifest.silenceTokens) {
            effective--
        }
        val usefulSamples = minOf(
            audio.size,
            (effective + manifest.decoderTailTokens) * manifest.samplesPerSemantic,
        )
        val result = if (usefulSamples == audio.size) audio else audio.copyOf(usefulSamples)
        fadeTail(result)
        return result
    }

    /** Cosine fade the last 0.1s to suppress the decoder's boundary residue. */
    private fun fadeTail(samples: FloatArray) {
        val n = minOf(3200, samples.size)
        if (n < 2) return
        val start = samples.size - n
        for (i in 0 until n) {
            val phase = Math.PI * i.toDouble() / n.toDouble()
            val gain = 0.5 * (1.0 + Math.cos(phase))
            samples[start + i] = (samples[start + i].toDouble() * gain).toFloat()
        }
    }

    private fun writePcmWav(output: File, audio: FloatArray) {
        val pcm = ShortArray(audio.size) { index ->
            (audio[index].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
        }
        writeWav(output, pcm, manifest.sampleRate)
    }

    override fun debugVits(runs: Int): String {
        val tier = vitsTiers.last()
        val semantic = IntArray(tier.semanticCapacity) { (it * 13 + 7) % manifest.vocab }
        val text = IntArray(manifest.textCapacity) { (it * 7 + 3) % 100 }
        val refMask = FloatArray(manifest.referFrames) { 1f }
        val semMask = FloatArray(tier.semanticCapacity) { 1f }
        val acousticOutput = FloatArray(
            if (manifest.isSplitVits) manifest.vitsAcousticSamples else tier.audioSamples
        )
        val durations = ArrayList<Long>(runs)
        repeat(maxOf(1, minOf(runs, 20))) {
            val start = System.currentTimeMillis()
            val svOrTextMask = if (manifest.modelVersion.startsWith("v5")) {
                FloatArray(manifest.textCapacity) { 1f }
            } else {
                speakerEmbedding
            }
            GsvVitsNative.nativeRun(getVitsHandle(tier), semantic, text, refer, svOrTextMask, refMask, semMask, acousticOutput)
            if (manifest.isSplitVits) runVocoder(acousticOutput)
            durations += System.currentTimeMillis() - start
        }
        return durations.joinToString(",")
    }

    override fun close() {
        outputs.forEach { it.close() }
        inputs.forEach { it.close() }
        t2sModel.close()
        runCatching { bertModule?.destroy() }
        bertModule = null
        runCatching { frontend.close() }
        if (t2sStepHandle != 0L) {
            runCatching { GsvVitsNative.nativeDestroyT2sStep(t2sStepHandle) }
            t2sStepHandle = 0L
        }
        if (t2sHandle != 0L) {
            runCatching { GsvVitsNative.nativeDestroyT2s(t2sHandle) }
            t2sHandle = 0L
        }
        vitsHandles.values.forEach { handle -> runCatching { GsvVitsNative.nativeDestroy(handle) } }
        vitsHandles.clear()
        vocoderOutputs.forEach { runCatching { it.close() } }
        vocoderInputs.forEach { runCatching { it.close() } }
        runCatching { vocoderModel?.close() }
        vocoderModel = null
        environment.close()
    }

    private fun sampleToken(
        logits: FloatArray,
        previous: LongArray,
        options: SynthesisOptions,
        seed: Long,
        excludeEos: Boolean,
    ): Int {
        val values = logits.copyOf()
        for (token in previous) {
            val index = token.toInt()
            if (index in values.indices) {
                val value = values[index]
                values[index] = if (value < 0f) value * options.repetitionPenalty else value / options.repetitionPenalty
            }
        }
        if (excludeEos && manifest.eos in values.indices) values[manifest.eos] = -1e9f
        val topK = minOf(options.topK, values.size)
        val indices = values.indices.sortedByDescending { values[it] }.take(topK).toIntArray()
        val max = indices.maxOf { values[it] }
        val probs = FloatArray(indices.size) { i ->
            exp((values[indices[i]] - max) / maxOf(options.temperature, 1e-5f))
        }
        val sum = probs.sum()
        val random = java.util.Random(seed)
        var best = 0
        var bestScore = -Double.MAX_VALUE
        for (i in indices.indices) {
            val probability = (probs[i] / sum).toDouble().coerceAtLeast(1e-12)
            val gumbel = -ln(-ln(1.0 - random.nextDouble()))
            val score = ln(probability) - gumbel
            if (score > bestScore) {
                bestScore = score
                best = i
            }
        }
        return indices[best]
    }

    private fun readFloats(file: File): FloatArray {
        val bytes = file.readBytes()
        require(bytes.size % 4 == 0)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { buffer.float }
    }

    private fun readInts(file: File): IntArray {
        val bytes = file.readBytes()
        require(bytes.size % 4 == 0)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return IntArray(bytes.size / 4) { buffer.int }
    }

    private fun writeWav(file: File, pcm: ShortArray, sampleRate: Int) {
        RandomAccessFile(file, "rw").use { out ->
            out.setLength(0)
            val dataSize = pcm.size * 2
            out.writeBytes("RIFF"); writeIntLE(out, 36 + dataSize); out.writeBytes("WAVE")
            out.writeBytes("fmt "); writeIntLE(out, 16); writeShortLE(out, 1); writeShortLE(out, 1)
            writeIntLE(out, sampleRate); writeIntLE(out, sampleRate * 2)
            writeShortLE(out, 2); writeShortLE(out, 16)
            out.writeBytes("data"); writeIntLE(out, dataSize)
            val buffer = ByteArray(64 * 1024)
            var position = 0
            for (sample in pcm) {
                val value = sample.toInt()
                buffer[position++] = value.toByte()
                buffer[position++] = (value ushr 8).toByte()
                if (position == buffer.size) {
                    out.write(buffer)
                    position = 0
                }
            }
            if (position > 0) out.write(buffer, 0, position)
        }
    }

    private fun writeIntLE(out: RandomAccessFile, value: Int) {
        out.write(value); out.write(value ushr 8); out.write(value ushr 16); out.write(value ushr 24)
    }

    private fun writeShortLE(out: RandomAccessFile, value: Int) {
        out.write(value); out.write(value ushr 8)
    }
}
