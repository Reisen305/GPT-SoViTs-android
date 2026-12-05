package ai.gsv.mobile

import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

internal data class VitsTier(
    val semanticCapacity: Int,
    val audioSamples: Int,
    val path: String,
    val sha256: String,
) {
    init {
        require(semanticCapacity > 0 && audioSamples > 0) { "invalid VITS tier shape" }
        require(path.isNotBlank()) { "VITS tier path is blank" }
    }
}

internal data class LitertModelManifest(
    val modelVersion: String,
    val phoneCapacity: Int,
    val compactLength: Int,
    val layers: Int,
    val hidden: Int,
    val eos: Int,
    val vocab: Int,
    val promptPhoneLen: Int,
    val promptSemanticLen: Int,
    val referFrames: Int,
    val svDim: Int,
    val semanticCapacity: Int,
    val samplesPerSemantic: Int,
    val audioSamples: Int,
    val textCapacity: Int,
    val decoderTailTokens: Int,
    val sampleRate: Int,
    val silenceTokens: Set<Int>,
    val t2sPrefillSha: String,
    val t2sDecodeSha: String,
    val t2sStepSha: String = "",
    val vitsSha: String,
    val conditioningSha: String,
    val jniSha: String,
    val frontendProfile: String,
    val referenceInput: String,
    val vitsModelPath: String = "/data/local/tmp/litert-cli/vits_litert_export_mask.tflite",
    val vitsAccelerator: String = "npu",
    val vitsPadMode: String = "zero",
    val vitsTiers: List<VitsTier> = emptyList(),
    val vitsAcousticPath: String = "",
    val vitsAcousticSamples: Int = 0,
    val vitsAcousticSha: String = "",
    val vitsVocoderPath: String = "",
    val vitsVocoderSha: String = "",
    val voiceId: String = "muxueer",
) {
    val isSplitVits: Boolean
        get() = vitsAcousticPath.isNotBlank() && vitsVocoderPath.isNotBlank() && vitsAcousticSamples > 0

    init {
        require(modelVersion.isNotBlank()) { "model_version is blank" }
        require(voiceId.isNotBlank()) { "voice_id is blank" }
        require(vitsPadMode in setOf("zero", "last", "silence")) {
            "unsupported vits_pad_mode=$vitsPadMode"
        }
        require(phoneCapacity > 0 && compactLength > 0 && layers > 0 && hidden > 0) {
            "invalid T2S shape: phone=$phoneCapacity compact=$compactLength layers=$layers hidden=$hidden"
        }
        require(promptPhoneLen > 0 && promptSemanticLen > 0) { "prompt lengths must be positive" }
        require(compactLength == promptPhoneLen + phoneCapacity + promptSemanticLen) {
            "compact_length=$compactLength must equal prompt_phone_len + phone_capacity + prompt_semantic_len " +
                "(${promptPhoneLen}+${phoneCapacity}+${promptSemanticLen})"
        }
        require(referFrames > 0 && svDim > 0 && semanticCapacity > 0 && audioSamples > 0 && textCapacity > 0) {
            "invalid VITS shape"
        }
        require(samplesPerSemantic > 0 && audioSamples == semanticCapacity * samplesPerSemantic) {
            "audio_samples=$audioSamples must equal semantic_capacity * samples_per_semantic"
        }
        require(eos in 0 until vocab) { "eos=$eos is outside vocab=$vocab" }
        require(sampleRate > 0) { "sample_rate must be positive" }
        require(decoderTailTokens >= 0) { "decoder_tail_tokens must not be negative" }
        require(silenceTokens.isNotEmpty()) { "silence_tokens must not be empty" }
        require(vitsTiers.all { it.audioSamples == it.semanticCapacity * samplesPerSemantic }) {
            "VITS tier audio_samples must equal semantic_capacity * samples_per_semantic"
        }
    }

    fun verifyArtifacts(root: File) {
        verifySha(File(root, "t2s_int8.tflite"), t2sPrefillSha)
        verifySha(File(root, "t2s_litert.pt"), t2sDecodeSha)
        verifySha(File(root, "t2s_step_pos_c502.tflite"), t2sStepSha)
        verifySha(File(vitsModelPath), vitsSha)
        if (isSplitVits) {
            verifySha(File(vitsAcousticPath), vitsAcousticSha)
            verifySha(File(vitsVocoderPath), vitsVocoderSha)
        }
        verifySha(File(root, "prompt_semantic.bin"), conditioningSha)
    }

    fun verifyJniLibrary(file: File) = verifySha(file, jniSha)

    fun verifyTierArtifact(tier: VitsTier) = verifySha(File(tier.path), tier.sha256)

    fun vitsTiersOrFallback(): List<VitsTier> = vitsTiers.ifEmpty {
        listOf(VitsTier(semanticCapacity, audioSamples, vitsModelPath, vitsSha))
    }

    fun selectVitsTier(tokens: Int): VitsTier {
        val tiers = vitsTiersOrFallback().sortedBy { it.semanticCapacity }
        return tiers.firstOrNull { it.semanticCapacity >= tokens }
            ?: tiers.last()
    }

    private fun verifySha(file: File, expected: String) {
        if (expected.isBlank()) return
        require(file.isFile) { "missing artifact for sha pin: ${file.path}" }
        val actual = sha256(file)
        require(actual.equals(expected, ignoreCase = true)) {
            "sha256 mismatch for ${file.path}: expected=$expected actual=$actual"
        }
    }

    companion object {
        const val FILE_NAME = "litert-manifest.json"
        const val FORMAT = "gsv-litert-manifest"
        const val FORMAT_VERSION = 1

        /** Last hardcoded configuration, used only when no manifest file is installed. */
        val legacyDefaults = LitertModelManifest(
            modelVersion = "v2Pro-michelle-calm",
            phoneCapacity = 78,
            compactLength = 342,
            layers = 24,
            hidden = 512,
            eos = 1024,
            vocab = 1025,
            promptPhoneLen = 73,
            promptSemanticLen = 191,
            referFrames = 392,
            svDim = 20480,
            semanticCapacity = 80,
            samplesPerSemantic = 1280,
            audioSamples = 102400,
            textCapacity = 48,
            decoderTailTokens = 0,
            sampleRate = 32000,
            silenceTokens = setOf(540, 714, 29, 8),
            t2sPrefillSha = "",
            t2sDecodeSha = "",
            vitsSha = "",
            conditioningSha = "",
            jniSha = "",
            frontendProfile = "full-zh-en-g2pw-v3",
            referenceInput = "embedded",
            voiceId = "muxueer",
        )

        fun load(root: File): LitertModelManifest {
            val file = File(root, FILE_NAME)
            if (!file.isFile) return legacyDefaults
            return fromJson(JSONObject(file.readText()))
        }

        fun loadFromGsvm(value: JSONObject): LitertModelManifest = fromJson(value)

        private fun fromJson(json: JSONObject): LitertModelManifest {
            require(json.optString("format", FORMAT) == FORMAT) { "unsupported litert manifest format" }
            require(json.optInt("format_version", FORMAT_VERSION) == FORMAT_VERSION) {
                "unsupported litert manifest version ${json.optInt("format_version")}"
            }
            fun intValue(name: String, fallback: Int) = if (json.has(name)) json.getInt(name) else fallback
            fun stringValue(name: String, fallback: String) =
                if (json.has(name)) json.getString(name) else fallback
            val silenceTokens = json.optJSONArray("silence_tokens")?.let { values ->
                (0 until values.length()).map { values.getInt(it) }.toSet()
            } ?: legacyDefaults.silenceTokens
            val vitsTiers = json.optJSONArray("vits_tiers")?.let { values ->
                (0 until values.length()).map { index ->
                    val tier = values.getJSONObject(index)
                    VitsTier(
                        semanticCapacity = tier.getInt("semantic_capacity"),
                        audioSamples = tier.getInt("audio_samples"),
                        path = tier.getString("path"),
                        sha256 = tier.optString("sha256", ""),
                    )
                }
            } ?: emptyList()
            return LitertModelManifest(
                modelVersion = stringValue("model_version", legacyDefaults.modelVersion),
                phoneCapacity = intValue("phone_capacity", legacyDefaults.phoneCapacity),
                compactLength = intValue("compact_length", legacyDefaults.compactLength),
                layers = intValue("layers", legacyDefaults.layers),
                hidden = intValue("hidden", legacyDefaults.hidden),
                eos = intValue("eos", legacyDefaults.eos),
                vocab = intValue("vocab", legacyDefaults.vocab),
                promptPhoneLen = intValue("prompt_phone_len", legacyDefaults.promptPhoneLen),
                promptSemanticLen = intValue("prompt_semantic_len", legacyDefaults.promptSemanticLen),
                referFrames = intValue("refer_frames", legacyDefaults.referFrames),
                svDim = intValue("sv_dim", legacyDefaults.svDim),
                semanticCapacity = intValue("semantic_capacity", legacyDefaults.semanticCapacity),
                samplesPerSemantic = intValue("samples_per_semantic", legacyDefaults.samplesPerSemantic),
                audioSamples = intValue("audio_samples", legacyDefaults.audioSamples),
                textCapacity = intValue("text_capacity", legacyDefaults.textCapacity),
                decoderTailTokens = intValue("decoder_tail_tokens", legacyDefaults.decoderTailTokens),
                sampleRate = intValue("sample_rate", legacyDefaults.sampleRate),
                silenceTokens = silenceTokens,
                t2sPrefillSha = stringValue("t2s_prefill_sha256", ""),
                t2sDecodeSha = stringValue("t2s_decode_sha256", ""),
                t2sStepSha = stringValue("t2s_step_sha256", ""),
                vitsSha = stringValue("vits_sha256", ""),
                conditioningSha = stringValue("conditioning_sha256", ""),
                jniSha = stringValue("jni_sha256", ""),
                frontendProfile = stringValue("frontend_profile", legacyDefaults.frontendProfile),
                referenceInput = stringValue("reference_input", legacyDefaults.referenceInput),
                vitsModelPath = stringValue("vits_model_path", legacyDefaults.vitsModelPath),
                vitsAccelerator = stringValue("vits_accelerator", "npu").lowercase(),
                vitsPadMode = stringValue("vits_pad_mode", "zero").lowercase(),
                vitsTiers = vitsTiers,
                vitsAcousticPath = stringValue("vits_acoustic_path", ""),
                vitsAcousticSamples = intValue("vits_acoustic_samples", 0),
                vitsAcousticSha = stringValue("vits_acoustic_sha256", ""),
                vitsVocoderPath = stringValue("vits_vocoder_path", ""),
                vitsVocoderSha = stringValue("vits_vocoder_sha256", ""),
                voiceId = stringValue("voice_id", legacyDefaults.voiceId),
            )
        }

        fun matchesLegacyJniSpec(manifest: LitertModelManifest) =
            manifest.layers == legacyDefaults.layers &&
                manifest.compactLength == legacyDefaults.compactLength &&
                manifest.hidden == legacyDefaults.hidden

        fun matchesLegacyVitsSpec(manifest: LitertModelManifest) =
            manifest.textCapacity == legacyDefaults.textCapacity &&
                manifest.vocab == legacyDefaults.vocab &&
                manifest.referFrames == legacyDefaults.referFrames &&
                manifest.svDim == legacyDefaults.svDim &&
                manifest.semanticCapacity == legacyDefaults.semanticCapacity &&
                manifest.audioSamples == legacyDefaults.audioSamples

        fun sha256(file: File): String = file.inputStream().use { input ->
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
            digest.digest().joinToString("") { "%02x".format(it) }
        }
    }
}

internal object ModelRuntimeManager {
    @Volatile
    private var cachedRoot: String? = null

    @Volatile
    private var cachedManifest: LitertModelManifest? = null

    @Synchronized
    fun load(root: File): LitertModelManifest {
        val canonical = try {
            root.canonicalPath
        } catch (error: Throwable) {
            root.path
        }
        val cached = cachedManifest
        if (cached != null && cachedRoot == canonical) return cached
        return LitertModelManifest.load(root).also {
            cachedManifest = it
            cachedRoot = canonical
        }
    }

    fun load(model: ModelPackage, root: File): LitertModelManifest {
        val embedded = model.mtkLitert ?: return load(root)
        return LitertModelManifest.loadFromGsvm(embedded)
    }
}
