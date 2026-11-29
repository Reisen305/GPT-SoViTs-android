package ai.gsv.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

class ZhTextNormalizerTest {
    private val normalizer = ZhTextNormalizer(JSONObject())

    @Test
    fun ellipsisBecomesSupportedPause() {
        assertEquals("你好,世界", normalizer.normalize("你好…世界—"))
        assertEquals("你好,世界,", normalizer.normalize("你好...世界~"))
        assertEquals("你好,世界", normalizer.normalize("你好……世界——"))
    }
}
