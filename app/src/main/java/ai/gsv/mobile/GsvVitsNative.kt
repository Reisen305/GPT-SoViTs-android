package ai.gsv.mobile

object GsvVitsNative {
    init {
        System.loadLibrary("gsv_vits_jni")
    }

    external fun nativeCreate(modelPath: String, libraryDir: String): Long
    external fun nativeCreateWithSpec(
        modelPath: String,
        libraryDir: String,
        textCapacity: Int,
        referRows: Int,
        referFrames: Int,
        svDim: Int,
        semanticCapacity: Int,
        audioSamples: Int,
    ): Long
    external fun nativeCreateWithSpecEx(
        modelPath: String,
        libraryDir: String,
        textCapacity: Int,
        referRows: Int,
        referFrames: Int,
        svDim: Int,
        semanticCapacity: Int,
        audioSamples: Int,
        mode: Int,
    ): Long
    external fun nativeCreateTfLite(
        modelPath: String,
        textCapacity: Int,
        referRows: Int,
        referFrames: Int,
        svDim: Int,
        semanticCapacity: Int,
        audioSamples: Int,
    ): Long
    external fun nativeRunTfLite(
        handle: Long,
        semanticLength: Int,
        semantic: IntArray,
        text: IntArray,
        refer: FloatArray,
        sv: FloatArray,
        mask: FloatArray,
        output: FloatArray,
    )
    external fun nativeDestroyTfLite(handle: Long)
    external fun nativeLibraryPath(): String
    external fun nativeRun(
        handle: Long,
        semantic: IntArray,
        text: IntArray,
        refer: FloatArray,
        sv: FloatArray,
        mask: FloatArray,
        semanticMask: FloatArray,
        output: FloatArray,
    )

    external fun nativeBenchmark(
        handle: Long,
        runs: Int,
        semantic: IntArray,
        text: IntArray,
        refer: FloatArray,
        sv: FloatArray,
        mask: FloatArray,
    ): Long

    external fun nativeCreateT2s(modulePath: String): Long
    external fun nativeCreateT2sWithSpec(
        modulePath: String,
        layers: Int,
        compactLength: Int,
        hidden: Int,
    ): Long
    external fun nativeRunT2s(
        handle: Long,
        y: LongArray,
        keyFlat: FloatArray,
        valueFlat: FloatArray,
        topK: Int,
        temperature: Float,
        topP: Float,
        repetitionPenalty: Float,
        maxSteps: Int,
        eos: Int,
        generated: IntArray,
    ): Int

    external fun nativeDestroyT2s(handle: Long)

    external fun nativeCreateT2sStep(
        modelPath: String,
        layers: Int,
        compactLength: Int,
        cacheLength: Int,
        hidden: Int,
        numThreads: Int,
        kernelMode: Int,
    ): Long
    external fun nativeRunT2sStep(
        handle: Long,
        y: LongArray,
        keyFlat: FloatArray,
        valueFlat: FloatArray,
        topK: Int,
        temperature: Float,
        topP: Float,
        repetitionPenalty: Float,
        maxSteps: Int,
        eos: Int,
        seed: Int,
        generated: IntArray,
    ): Int
    external fun nativeDestroyT2sStep(handle: Long)

    external fun nativeDestroy(handle: Long)
}
