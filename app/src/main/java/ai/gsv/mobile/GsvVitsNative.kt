package ai.gsv.mobile

object GsvVitsNative {
    init {
        System.loadLibrary("gsv_vits_jni")
    }

    external fun nativeCreate(modelPath: String, libraryDir: String): Long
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

    external fun nativeDestroy(handle: Long)
}
