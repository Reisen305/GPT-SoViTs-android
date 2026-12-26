package ai.gsv.mobile

import android.content.Context
import android.util.Log
import java.util.concurrent.atomic.AtomicInteger

object GsvRuntime {
    val engine = TtsEngine(listOf(QnnHtpBackend(), LitertVitsNpuBackend(), LitertT2sBackend(), CpuBackend()))
    val engineLock = Any()

    private var activityInstances = 0
    private var serviceInstances = 0
    private val requestCount = AtomicInteger()

    @Volatile
    var apiEndpoint: String? = null
        internal set

    @Volatile
    var apiError: String? = null
        internal set

    @Volatile
    var lastRequestActivityNanos: Long = 0L
        private set

    val hasActiveRequests: Boolean
        get() = requestCount.get() > 0

    fun beginRequest() {
        requestCount.incrementAndGet()
        lastRequestActivityNanos = System.nanoTime()
    }

    fun endRequest() {
        requestCount.updateAndGet { (it - 1).coerceAtLeast(0) }
        lastRequestActivityNanos = System.nanoTime()
    }

    fun retainActivity() = synchronized(engineLock) {
        activityInstances++
    }

    fun releaseActivity(finishing: Boolean) = synchronized(engineLock) {
        activityInstances = (activityInstances - 1).coerceAtLeast(0)
        if (finishing) closeEngineIfUnused()
    }

    fun retainService() = synchronized(engineLock) {
        serviceInstances++
    }

    fun releaseService() = synchronized(engineLock) {
        serviceInstances = (serviceInstances - 1).coerceAtLeast(0)
        closeEngineIfUnused()
    }

    private fun closeEngineIfUnused() {
        if (activityInstances == 0 && serviceInstances == 0) engine.close()
    }

    /** Load the installed local voice model on demand, under the shared engine lock. */
    fun ensureLocalModelLoaded(context: Context): Boolean = synchronized(engineLock) {
        if (engine.isLoaded) return true
        runCatching {
            val model = ModelPackage.openInstalled(context)
                ?: error("no installed local voice model")
            engine.load(model)
            lastRequestActivityNanos = System.nanoTime()
            Log.i("GSV_IDLE", "local model loaded on demand: ${engine.backendName}")
        }.onFailure { error ->
            Log.w("GSV_IDLE", "local model load failed: ${error.message}")
        }.isSuccess
    }

    /** Release native inference buffers after a period without requests. */
    fun unloadIfIdle(idleMillis: Long): Boolean = synchronized(engineLock) {
        val idle = (System.nanoTime() - lastRequestActivityNanos) / 1_000_000L
        if (!engine.isLoaded || hasActiveRequests || idle < idleMillis) return false
        engine.close()
        Log.i("GSV_IDLE", "local model unloaded after ${idle}ms idle")
        true
    }
}
