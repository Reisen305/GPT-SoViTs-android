package ai.gsv.mobile

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class LitertModelManifestTest {
    @Test
    fun legacyDefaultsSatisfyCompactAndAudioInvariants() {
        val manifest = LitertModelManifest.legacyDefaults
        assertEquals(342, manifest.compactLength)
        assertEquals(manifest.promptPhoneLen + manifest.phoneCapacity + manifest.promptSemanticLen, manifest.compactLength)
        assertEquals(manifest.semanticCapacity * manifest.samplesPerSemantic, manifest.audioSamples)
    }

    @Test
    fun loadRejectsCompactMismatch() {
        val file = writeManifest(
            """
            {"format":"gsv-litert-manifest","format_version":1,"compact_length":343}
            """.trimIndent(),
        )
        val error = assertThrows(IllegalArgumentException::class.java) {
            LitertModelManifest.load(requireNotNull(file.parentFile))
        }
        assertTrue(error.message!!.contains("compact_length"))
    }

    @Test
    fun loadUsesManifestValuesWithoutSourceChanges() {
        val file = writeManifest(
            """
            {
              "format":"gsv-litert-manifest",
              "format_version":1,
              "model_version":"v4-other-voice",
              "prompt_phone_len":10,
              "phone_capacity":20,
              "prompt_semantic_len":12,
              "compact_length":42,
              "layers":2,
              "hidden":8,
              "semantic_capacity":4,
              "samples_per_semantic":100,
              "audio_samples":400,
              "silence_tokens":[7,8]
            }
            """.trimIndent(),
        )
        val manifest = LitertModelManifest.load(requireNotNull(file.parentFile))
        assertEquals("v4-other-voice", manifest.modelVersion)
        assertEquals(42, manifest.compactLength)
        assertEquals(2, manifest.layers)
        assertEquals(setOf(7, 8), manifest.silenceTokens)
    }

    @Test
    fun missingManifestFallsBackToLegacyDefaults() {
        val root = Files.createTempDirectory("gsv-manifest-missing").toFile()
        assertEquals(LitertModelManifest.legacyDefaults, LitertModelManifest.load(root))
    }

    @Test
    fun gsvmEmbeddedSectionIsLoaded() {
        val json = JSONObject("""
            {
              "format":"gsv-litert-manifest",
              "format_version":1,
              "model_version":"v4-embedded",
              "vits_model_path":"/data/local/tmp/vits_test.tflite",
              "prompt_phone_len":10,
              "phone_capacity":20,
              "prompt_semantic_len":12,
              "compact_length":42,
              "layers":2,
              "hidden":8,
              "semantic_capacity":4,
              "samples_per_semantic":100,
              "audio_samples":400,
              "silence_tokens":[7,8]
            }
        """.trimIndent())
        val manifest = LitertModelManifest.loadFromGsvm(json)
        assertEquals("v4-embedded", manifest.modelVersion)
        assertEquals(42, manifest.compactLength)
        assertEquals(setOf(7, 8), manifest.silenceTokens)
        assertEquals("/data/local/tmp/vits_test.tflite", manifest.vitsModelPath)
    }

    @Test
    fun vitsTierSelectionPicksSmallestFittingTier() {
        val json = JSONObject("""
            {
              "format":"gsv-litert-manifest",
              "format_version":1,
              "model_version":"v4-tiered",
              "phone_capacity":20,
              "compact_length":42,
              "layers":2,
              "hidden":8,
              "prompt_phone_len":10,
              "prompt_semantic_len":12,
              "semantic_capacity":160,
              "samples_per_semantic":1280,
              "audio_samples":204800,
              "vits_tiers":[
                {"semantic_capacity":80,"audio_samples":102400,"path":"/tmp/v80.tflite","sha256":""},
                {"semantic_capacity":100,"audio_samples":128000,"path":"/tmp/v100.tflite","sha256":""},
                {"semantic_capacity":160,"audio_samples":204800,"path":"/tmp/v160.tflite","sha256":""}
              ]
            }
        """.trimIndent())
        val manifest = LitertModelManifest.loadFromGsvm(json)
        assertEquals(100, manifest.selectVitsTier(95).semanticCapacity)
        assertEquals(160, manifest.selectVitsTier(150).semanticCapacity)
        assertEquals(3, manifest.vitsTiers.size)
    }

    @Test
    fun jniShaPinRejectsMismatchedLibrary() {
        val file = File(Files.createTempDirectory("gsv-jni-sha").toFile(), "libgsv_vits_jni.so")
        file.writeBytes(byteArrayOf(1, 2, 3, 4))
        val manifest = LitertModelManifest.legacyDefaults.copy(jniSha = "00".repeat(32))
        val error = assertThrows(IllegalArgumentException::class.java) {
            manifest.verifyJniLibrary(file)
        }
        assertTrue(error.message!!.contains("sha256 mismatch"))
    }

    private fun writeManifest(json: String): File {
        val root = Files.createTempDirectory("gsv-manifest").toFile()
        return File(root, LitertModelManifest.FILE_NAME).apply { writeText(json) }
    }
}
