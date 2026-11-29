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

    external fun nativeDestroy(handle: Long)
}
