package ai.gsv.mobile

import android.content.Context
import android.util.Log
import java.io.File

internal data class VoiceRole(val id: String, val label: String, val root: File) {
    val manifest: File get() = File(root, LitertModelManifest.FILE_NAME)
}

/** Switches the LiteRT voice role in-process by repointing the model root and reloading the session. */
internal object VoiceRoleManager {
    private const val PREF_NAME = "gsv_voice_role"
    private const val PREF_ROLE_ID = "voice_role_id"
    const val DEFAULT_ROLE_ID = "kotori-v5"

    val roles: List<VoiceRole> = listOf(
        VoiceRole("kotori-v5", "Kotori v5 (日本語)", File("/sdcard/models/gs/roles/kotori-v5")),
        VoiceRole("muxueer", "米雪儿 (中文)", File("/sdcard/models/gs/roles/muxueer")),
    )

    @Volatile
    private var currentRole: VoiceRole = roles.first()

    fun current(): VoiceRole = currentRole

    fun currentRoot(): File = currentRole.root

    fun initialize(context: Context) {
        val prefs = context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
        val id = prefs.getString(PREF_ROLE_ID, DEFAULT_ROLE_ID) ?: DEFAULT_ROLE_ID
        currentRole = roles.firstOrNull { it.id == id && it.manifest.isFile } ?: roles.first()
    }

    fun select(context: Context, roleId: String): VoiceRole {
        val target = roles.firstOrNull { it.id == roleId }
            ?: throw IllegalArgumentException("unknown voice role: $roleId")
        require(target.manifest.isFile) { "missing manifest for role ${target.id}: ${target.manifest}" }
        synchronized(GsvRuntime.engineLock) {
            if (currentRole.id == target.id) return target
            val previous = currentRole
            currentRole = target
            try {
                if (GsvRuntime.engine.isLoaded) {
                    val model = GsvRuntime.engine.loadedPackage ?: ModelPackage.openInstalledCpuPair(context)
                    GsvRuntime.engine.load(model)
                    Log.i("GSV_VOICE_ROLE", "switched to ${target.id}, backend=${GsvRuntime.engine.backendName}")
                }
                context.getSharedPreferences(PREF_NAME, Context.MODE_PRIVATE)
                    .edit().putString(PREF_ROLE_ID, target.id).apply()
            } catch (error: Throwable) {
                currentRole = previous
                throw error
            }
        }
        return target
    }
}
