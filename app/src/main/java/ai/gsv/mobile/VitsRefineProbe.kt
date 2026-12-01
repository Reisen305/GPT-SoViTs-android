package ai.gsv.mobile

import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import java.io.File
import kotlin.math.sqrt

internal object VitsRefineProbe {
    fun run(tierCapacity: Int): String {
        val manifest = ModelRuntimeManager.load(LitertVitsNpuBackend.root)
        val tier = manifest.vitsTiersOrFallback()
            .firstOrNull { it.semanticCapacity == tierCapacity }
            ?: throw IllegalArgumentException("unknown VITS tier $tierCapacity")

        val compilerOptions = CompiledModel.CompilerOptions()
            .addPositionalInputShape(listOf(1, 1, tier.semanticCapacity))
            .addPositionalInputShape(listOf(1, manifest.textCapacity))
            .addPositionalInputShape(listOf(1, manifest.vocab, manifest.referFrames))
            .addPositionalInputShape(listOf(1, manifest.svDim))
            .addPositionalInputShape(listOf(1, 1, manifest.referFrames))

        val options = CompiledModel.Options(setOf(Accelerator.NPU, Accelerator.CPU)).apply {
            this.compilerOptions = compilerOptions
        }
        val nativeLibDir = File(GsvVitsNative.nativeLibraryPath()).parentFile.absolutePath
        val envOptions = mapOf(
            Environment.Option.CompilerPluginLibraryDir to nativeLibDir,
            Environment.Option.DispatchLibraryDir to nativeLibDir,
        )

        var environment: Environment? = null
        var model: CompiledModel? = null
        var inputs: List<com.google.ai.edge.litert.TensorBuffer> = emptyList()
        var outputs: List<com.google.ai.edge.litert.TensorBuffer> = emptyList()
        try {
            val envStart = System.nanoTime()
            environment = Environment.create(envOptions)
            val envMs = (System.nanoTime() - envStart) / 1_000_000

            val compileStart = System.nanoTime()
            model = CompiledModel.create(File(tier.path).absolutePath, options, environment)
            val compileMs = (System.nanoTime() - compileStart) / 1_000_000

            inputs = model.createInputBuffers()
            outputs = model.createOutputBuffers()
            if (inputs.size != 5 || outputs.size != 1) {
                throw IllegalStateException("unexpected refined VITS signature: in=${inputs.size} out=${outputs.size}")
            }

            val semantic = IntArray(tier.semanticCapacity) { (it * 13 + 7) % manifest.vocab }
            val text = IntArray(manifest.textCapacity) { (it * 7 + 3) % 100 }
            val refer = FloatArray(manifest.vocab * manifest.referFrames) {
                ((it % 251) - 125) / 125f
            }
            val sv = FloatArray(manifest.svDim) { ((it % 97) - 48) / 48f }
            val refMask = FloatArray(manifest.referFrames) { 1f }

            inputs[0].writeInt(semantic)
            inputs[1].writeInt(text)
            inputs[2].writeFloat(refer)
            inputs[3].writeFloat(sv)
            inputs[4].writeFloat(refMask)

            val runStart = System.nanoTime()
            model.run(inputs, outputs)
            val runMs = (System.nanoTime() - runStart) / 1_000_000
            val audio = outputs[0].readFloat()
            var max = 0f
            var sum = 0.0
            for (sample in audio) {
                val abs = kotlin.math.abs(sample)
                if (abs > max) max = abs
                sum += sample.toDouble() * sample.toDouble()
            }
            val rms = sqrt(sum / audio.size.coerceAtLeast(1))
            return listOf(
                "E2 fixed-shape refinement",
                "tier=${tier.semanticCapacity}",
                "env_ms=$envMs",
                "compile_ms=$compileMs",
                "run_ms=$runMs",
                "inputs=${inputs.size}",
                "outputs=${outputs.size}",
                "audio_samples=${audio.size}",
                "rms=${"%.6f".format(rms)}",
                "max=${"%.6f".format(max)}",
                "head=${audio.take(5).joinToString(",") { "%.6f".format(it) }}",
            ).joinToString("\n")
        } finally {
            outputs.forEach { runCatching { it.close() } }
            inputs.forEach { runCatching { it.close() } }
            runCatching { model?.close() }
            runCatching { environment?.close() }
        }
    }
}
