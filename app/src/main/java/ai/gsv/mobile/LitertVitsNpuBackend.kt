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

private const val LITERT_PHONE_CAPACITY = 128
private const val LITERT_LAYERS = 24
private const val LITERT_HIDDEN = 512
private const val LITERT_COMPACT_LENGTH = 406
private const val LITERT_EOS = 1024
private const val LITERT_MAX_SEMANTICS = 80

private data class T2sOutput(
    val index: Int,
    val output: File,
    val semantics: IntArray,
    val textPadded: IntArray,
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
        return requiredFiles().all { it.isFile && it.length() > 0L }
    }

    override fun open(model: ModelPackage): ExecutionSession = LitertVitsNpuSession(model)

    internal companion object {
        val root: File = File("/sdcard/models/gs/litert")
        val runtimeDir: File = File("/data/local/tmp/litert-cli/r8test")
        val vitsModelFile: File = File("/data/local/tmp/litert-cli/vits_litert_export_mask.tflite")

        fun requiredFiles(): List<File> = listOf(
            File(root, "t2s_int8.tflite"),
            File(root, "t2s_litert.pt"),
            File(root, "refer.bin"),
            File(root, "sv_emb.bin"),
            File(root, "prompt_semantic.bin"),
            vitsModelFile,
            File(runtimeDir, "libgsv_vits_jni.so"),
            File(runtimeDir, "libLiteRtDispatch_MediaTek.so"),
            File(runtimeDir, "libLiteRtCompilerPlugin_MediaTek.so"),
        )
    }
}

private class LitertVitsNpuSession(private val model: ModelPackage) : ExecutionSession {
    override val displayName = "Android CPU + LiteRT INT8 T2S + NPU VITS (experimental)"

    private val environment = Environment.create()
    private val t2sModel: CompiledModel
    private var vitsHandle: Long = 0L
    private val vitsAudio = FloatArray(102400)
    private val t2sModule: Module
    private val bertModule: Module
    private val frontend: FullTextFrontend
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>
    private val refer: FloatArray
    private val speakerEmbedding: FloatArray
    private val promptSemantic: LongArray

    init {
        try {
            val options = CompiledModel.Options(Accelerator.CPU).apply {
                cpuOptions = CompiledModel.CpuOptions(4, 0x23, null)
            }
            t2sModel = CompiledModel.create(
                File(LitertVitsNpuBackend.root, "t2s_int8.tflite").absolutePath,
                options,
                environment,
            )
            inputs = t2sModel.createInputBuffers()
            outputs = t2sModel.createOutputBuffers()
            t2sModule = Module.load(File(LitertVitsNpuBackend.root, "t2s_litert.pt").path)
            bertModule = Module.load(model.runtimeFile("runtime/bert.pt").path)
            frontend = FullTextFrontend(model.runtimeFile("runtime/frontend"))
            refer = readFloats(File(LitertVitsNpuBackend.root, "refer.bin"))
            speakerEmbedding = readFloats(File(LitertVitsNpuBackend.root, "sv_emb.bin"))
            promptSemantic = readInts(File(LitertVitsNpuBackend.root, "prompt_semantic.bin")).map { it.toLong() }.toLongArray()

            vitsHandle = GsvVitsNative.nativeCreate(
                LitertVitsNpuBackend.vitsModelFile.absolutePath,
                LitertVitsNpuBackend.runtimeDir.absolutePath,
            )
            require(vitsHandle != 0L) { "native VITS runner failed" }

            require(inputs.size == 3 && outputs.size == 3) { "unexpected T2S signature" }
            require(refer.size == 1025 * 392) { "bad refer size ${refer.size}" }
            require(speakerEmbedding.size == 20480) { "bad sv_emb size ${speakerEmbedding.size}" }
            require(promptSemantic.size == 196) { "bad prompt semantic size ${promptSemantic.size}" }
            warmUp()
        } catch (error: Throwable) {
            if (vitsHandle != 0L) runCatching { GsvVitsNative.nativeDestroy(vitsHandle) }
            runCatching { environment.close() }
            throw error
        }
    }

    private fun warmUp() {
        inputs[0].writeInt(IntArray(LITERT_PHONE_CAPACITY))
        inputs[1].writeFloat(FloatArray(LITERT_PHONE_CAPACITY * 1024))
        inputs[2].writeFloat(FloatArray(LITERT_PHONE_CAPACITY))
        t2sModel.run(inputs, outputs)
        outputs[0].readFloat()
        val keyFlat = outputs[1].readFloat()
        val valueFlat = outputs[2].readFloat()

        val options = SynthesisOptions()
        var y = Tensor.fromBlob(
            LongArray(promptSemantic.size + 1),
            longArrayOf(1, (promptSemantic.size + 1).toLong()),
        )
        var xyPos = t2sModule.runMethod(
            "token_position",
            IValue.from(0L),
            IValue.from(promptSemantic.size.toLong()),
        ).toTensor()
        var keyList = IValue.listFrom(*cacheTensors(keyFlat))
        var valueList = IValue.listFrom(*cacheTensors(valueFlat))
        repeat(2) { idx ->
            val tuple = t2sModule.runMethod(
                "forward",
                IValue.from((idx + 1).toLong()),
                IValue.from(options.topK.toLong()),
                IValue.from(options.temperature.toDouble()),
                IValue.from(options.topP.toDouble()),
                IValue.from(options.repetitionPenalty.toDouble()),
                IValue.from(promptSemantic.size.toLong()),
                IValue.from(y),
                IValue.from(xyPos),
                keyList,
                valueList,
            ).toTuple()
            y = tuple[0].toTensor()
            xyPos = tuple[1].toTensor()
            keyList = tuple[3]
            valueList = tuple[4]
        }
        Log.i("GSV_LITERT", "T2S warm-up OK (LiteRT + 2 TorchScript steps)")
    }

    override fun synthesize(request: SynthesisRequest, output: File): File {
        val trace = TimingTrace("synthesis.litert.t2s", output)
        return try {
            val prepared = runT2s(0, request, output, trace)
            val audio = TimingContext.with(trace) {
                TimingContext.measure("vits.npu") {
                    runVits(prepared.semantics, prepared.textPadded)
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
        val failure = AtomicReference<Throwable?>(null)
        val t2sExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "gsv-t2s-worker") }
        val vitsExecutor = Executors.newSingleThreadExecutor { r -> Thread(r, "gsv-vits-worker") }

        val t2sFuture = t2sExecutor.submit {
            try {
                for ((index, request) in requests.withIndex()) {
                    if (shouldStop()) break
                    val trace = TimingTrace("synthesis.litert.t2s", outputs[index])
                    val prepared = runT2s(index, request, outputs[index], trace)
                    semanticQueue.put(T2sEvent.Item(prepared))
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
                    when (val event = semanticQueue.take()) {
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
                                        runVits(item.semantics, item.textPadded)
                                    }
                                }
                                TimingContext.with(item.trace) {
                                    TimingContext.measure("pcm.wav") {
                                        writePcmWav(item.output, audio)
                                    }
                                }
                                item.trace.finish(true)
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
                val shape = longArrayOf(1, span.tokenIds.size.toLong())
                val result = bertModule.forward(
                    IValue.from(Tensor.fromBlob(span.tokenIds, shape)),
                    IValue.from(Tensor.fromBlob(LongArray(span.tokenIds.size) { 1L }, shape)),
                    IValue.from(Tensor.fromBlob(LongArray(span.tokenIds.size) { 0L }, shape)),
                    IValue.from(Tensor.fromBlob(span.word2ph, longArrayOf(span.word2ph.size.toLong()))),
                ).toTensor().dataAsFloatArray
                require(result.size == span.phoneCount * 1024) { "BERT output size mismatch" }
                result.copyInto(features, span.phoneOffset * 1024)
            }
            features
        }

        val phoneLength = minOf(prepared.phoneIds.size, LITERT_PHONE_CAPACITY)
        require(phoneLength > 0) { "empty phone sequence" }
        val phoneIds = LongArray(LITERT_PHONE_CAPACITY)
        prepared.phoneIds.copyInto(phoneIds, 0, 0, phoneLength)
        val phoneIdsInt = IntArray(LITERT_PHONE_CAPACITY) { phoneIds[it].toInt() }
        val textValid = FloatArray(LITERT_PHONE_CAPACITY) { if (it < phoneLength) 1f else 0f }
        val bertPadded = FloatArray(LITERT_PHONE_CAPACITY * 1024)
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
        require(keyFlat.size == LITERT_LAYERS * LITERT_COMPACT_LENGTH * LITERT_HIDDEN)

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
        var y = Tensor.fromBlob(yValues, longArrayOf(1, yValues.size.toLong()))
        var xyPos = t2sModule.runMethod(
            "token_position",
            IValue.from(firstToken.toLong()),
            IValue.from(promptSemantic.size.toLong()),
        ).toTensor()
        var keyList = IValue.listFrom(*cacheTensors(keyFlat))
        var valueList = IValue.listFrom(*cacheTensors(valueFlat))

        val semantics = TimingContext.measure("t2s.steps") {
            val generated = ArrayList<Int>()
            val stepsStart = System.currentTimeMillis()
            var maxStepMs = 0L
            var slowSteps = 0
            for (idx in 1..LITERT_MAX_SEMANTICS) {
                val stepStart = System.currentTimeMillis()
                val tuple = t2sModule.runMethod(
                    "forward",
                    IValue.from(idx.toLong()),
                    IValue.from(request.options.topK.toLong()),
                    IValue.from(request.options.temperature.toDouble()),
                    IValue.from(request.options.topP.toDouble()),
                    IValue.from(request.options.repetitionPenalty.toDouble()),
                    IValue.from(promptSemantic.size.toLong()),
                    IValue.from(y),
                    IValue.from(xyPos),
                    keyList,
                    valueList,
                ).toTuple()
                val stepMs = System.currentTimeMillis() - stepStart
                if (stepMs > maxStepMs) maxStepMs = stepMs
                if (stepMs >= 1000L) {
                    slowSteps++
                    Log.w("GSV_T2S", "slow_step output=$index idx=$idx step_ms=$stepMs")
                }
                y = tuple[0].toTensor()
                xyPos = tuple[1].toTensor()
                val lastToken = tuple[2].toLong().toInt()
                keyList = tuple[3]
                valueList = tuple[4]
                if (lastToken == LITERT_EOS) break
                generated += lastToken
                InferenceProgressBus.report(generated.size, LITERT_MAX_SEMANTICS)
            }
            val stepsMs = System.currentTimeMillis() - stepsStart
            Log.i(
                "GSV_T2S",
                "steps=${generated.size} total_ms=$stepsMs avg_ms=${
                    if (generated.isEmpty()) 0 else stepsMs / generated.size
                } max_step_ms=$maxStepMs slow_steps=$slowSteps output=$index",
            )
            if (generated.isEmpty()) generated += 0
            generated
        }

        val textPadded = IntArray(48)
        phoneIds.take(48).forEachIndexed { slot, value -> textPadded[slot] = value.toInt() }
        T2sOutput(index, output, semantics.toIntArray(), textPadded, trace)
    }

    private fun runVits(semantics: IntArray, textPadded: IntArray): FloatArray {
        val semanticPadded = IntArray(80)
        semantics.take(80).forEachIndexed { index, value -> semanticPadded[index] = value }
        val refMask = FloatArray(392) { 1f }
        val audio = FloatArray(102400)
        GsvVitsNative.nativeRun(
            vitsHandle,
            semanticPadded,
            textPadded,
            refer,
            speakerEmbedding,
            refMask,
            audio,
        )
        return audio
    }

    private fun writePcmWav(output: File, audio: FloatArray) {
        val pcm = ShortArray(audio.size) { index ->
            (audio[index].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
        }
        writeWav(output, pcm, 32000)
    }

    override fun debugVits(runs: Int): String {
        val semantic = IntArray(80) { (it * 13 + 7) % 1024 }
        val text = IntArray(48) { (it * 7 + 3) % 100 }
        val refMask = FloatArray(392) { 1f }
        val durations = ArrayList<Long>(runs)
        repeat(maxOf(1, minOf(runs, 20))) {
            val start = System.currentTimeMillis()
            GsvVitsNative.nativeRun(vitsHandle, semantic, text, refer, speakerEmbedding, refMask, vitsAudio)
            durations += System.currentTimeMillis() - start
        }
        return durations.joinToString(",")
    }

    override fun close() {
        outputs.forEach { it.close() }
        inputs.forEach { it.close() }
        t2sModel.close()
        runCatching { t2sModule.destroy() }
        runCatching { bertModule.destroy() }
        runCatching { frontend.close() }
        if (vitsHandle != 0L) {
            runCatching { GsvVitsNative.nativeDestroy(vitsHandle) }
            vitsHandle = 0L
        }
        environment.close()
    }

    private fun cacheTensors(flat: FloatArray): Array<Tensor> = Array(LITERT_LAYERS) { layer ->
        val start = layer * LITERT_COMPACT_LENGTH * LITERT_HIDDEN
        Tensor.fromBlob(
            flat.copyOfRange(start, start + LITERT_COMPACT_LENGTH * LITERT_HIDDEN),
            longArrayOf(1, LITERT_COMPACT_LENGTH.toLong(), LITERT_HIDDEN.toLong()),
        )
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
        if (excludeEos && LITERT_EOS in values.indices) values[LITERT_EOS] = -1e9f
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
