package ai.gsv.mobile

internal object OpenJTalkNative {
    init {
        System.loadLibrary("openjtalk_g2p")
    }

    external fun create(dictDir: String): Long
    external fun extractLabels(handle: Long, textUtf8: ByteArray): Array<String>
    external fun destroy(handle: Long)
}
