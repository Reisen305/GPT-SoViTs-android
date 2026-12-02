package ai.gsv.mobile

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.Process
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.ceil
import kotlin.math.max

private data class PerfStageSample(val durationMs: Double, val cpuMs: Long)

object PerfStats {
    private const val MAX_SAMPLES = 4096

    private data class Bucket(val samples: MutableList<PerfStageSample> = ArrayList())

    private val stages = ConcurrentHashMap<String, Bucket>()
    private val ttfaCold = Bucket()
    private val ttfaWarm = Bucket()
    private val queueWait = Bucket()
    private val queueDepth = ConcurrentHashMap<String, Bucket>()
    private val producerComplete = Bucket()
    private val consumerWait = ConcurrentHashMap<String, Bucket>()
    private val cacheHits = ConcurrentHashMap<String, AtomicInteger>()
    private val cacheMisses = ConcurrentHashMap<String, AtomicInteger>()
    private val fallbacks = ConcurrentHashMap<String, AtomicInteger>()
    private val requests = AtomicInteger(0)

    private val tokenHashes = ConcurrentHashMap<String, Pair<Int, String>>()
    @Volatile private var lastTokenKey: String? = null
    @Volatile private var lastTokenHash: String? = null
    @Volatile private var lastTokenCount: Int = 0
    private val tokenMatches = AtomicInteger(0)
    private val tokenMismatches = AtomicInteger(0)

    @Volatile private var lastWavSha: String? = null
    private val wavMatches = AtomicInteger(0)
    private val wavMismatches = AtomicInteger(0)

    @Volatile private var hardwareLatest = JSONObject()
    @Volatile private var peakPssMb = 0.0
    @Volatile private var peakNativeHeapMb = 0.0
    @Volatile private var hardwareSamples = 0

    fun nextRequestIsCold(): Boolean = requests.getAndIncrement() == 0

    fun recordStage(stage: String, durationMs: Double, cpuMs: Long = 0L) {
        addSample(stages.computeIfAbsent(stage) { Bucket() }, durationMs, cpuMs)
    }

    fun recordTtfa(durationMs: Double, cold: Boolean) {
        addSample(if (cold) ttfaCold else ttfaWarm, durationMs, 0L)
    }

    fun recordQueueWait(durationMs: Double, reason: String = "result") {
        addSample(queueWait, durationMs, 0L)
        addSample(consumerWait.computeIfAbsent(reason) { Bucket() }, durationMs, 0L)
    }

    fun recordQueueDepth(depth: Int, source: String) {
        addSample(queueDepth.computeIfAbsent(source) { Bucket() }, depth.toDouble(), 0L)
    }

    fun recordProducerComplete(durationMs: Double) {
        addSample(producerComplete, durationMs, 0L)
    }

    fun recordCache(kind: String, hit: Boolean) {
        val target = if (hit) cacheHits else cacheMisses
        target.computeIfAbsent(kind) { AtomicInteger(0) }.incrementAndGet()
    }

    fun recordFallback(kind: String) {
        fallbacks.computeIfAbsent(kind) { AtomicInteger(0) }.incrementAndGet()
    }

    fun recordTokenHash(key: String, count: Int, sha256: String): Boolean {
        val shortHash = sha256.take(16)
        val previous = tokenHashes[key]
        val matched = previous != null && previous.first == count && previous.second == shortHash
        if (matched) tokenMatches.incrementAndGet() else tokenMismatches.incrementAndGet()
        tokenHashes[key] = count to shortHash
        lastTokenKey = key.take(16)
        lastTokenHash = shortHash
        lastTokenCount = count
        return matched
    }

    fun recordWavSha(sha256: String): Boolean {
        val shortHash = sha256.take(16)
        val previous = lastWavSha
        val matched = previous != null && previous == shortHash
        if (matched) wavMatches.incrementAndGet() else wavMismatches.incrementAndGet()
        lastWavSha = shortHash
        return matched
    }

    fun recordHardware(
        stage: String?,
        cpuPercent: Double,
        cpuFreqMHz: Long,
        gpuClkMHz: Long,
        thermalC: Double,
        pssMb: Double,
        nativeHeapMb: Double,
    ) {
        peakPssMb = max(peakPssMb, pssMb)
        peakNativeHeapMb = max(peakNativeHeapMb, nativeHeapMb)
        hardwareSamples++
        hardwareLatest = JSONObject()
            .put("stage", stage ?: "idle")
            .put("cpu_percent", round2(cpuPercent))
            .put("cpu_freq_mhz", cpuFreqMHz)
            .put("gpu_clk_mhz", gpuClkMHz)
            .put("thermal_c", round2(thermalC))
            .put("pss_mb", round2(pssMb))
            .put("native_heap_mb", round2(nativeHeapMb))
    }

    fun snapshot(): JSONObject {
        val stageStats = JSONObject()
        stages.keys.sorted().forEach { stageStats.put(it, summarize(stages[it]!!)) }
        val cacheStats = JSONObject()
        (cacheHits.keys + cacheMisses.keys).distinct().sorted().forEach { kind ->
            val hits = cacheHits[kind]?.get() ?: 0
            val misses = cacheMisses[kind]?.get() ?: 0
            val total = hits + misses
            cacheStats.put(
                kind,
                JSONObject()
                    .put("hits", hits)
                    .put("misses", misses)
                    .put("hit_rate", if (total == 0) 0.0 else round2(hits * 100.0 / total)),
            )
        }
        val fallbackStats = JSONObject()
        fallbacks.keys.sorted().forEach { fallbackStats.put(it, fallbacks[it]!!.get()) }
        return JSONObject()
            .put("config", GsvPerfConfig.snapshot())
            .put("requests", requests.get())
            .put("stages", stageStats)
            .put("ttfa", JSONObject().put("cold", summarize(ttfaCold)).put("warm", summarize(ttfaWarm)))
            .put("queue_wait", summarize(queueWait))
            .put("consumer_wait_by_reason", summarizeByKey(consumerWait))
            .put("queue_depth", summarizeByKey(queueDepth))
            .put("producer_complete", summarize(producerComplete))
            .put("cache", cacheStats)
            .put("fallbacks", fallbackStats)
            .put(
                "ab",
                JSONObject()
                    .put("last_token_key", lastTokenKey)
                    .put("last_token_hash", lastTokenHash)
                    .put("last_token_count", lastTokenCount)
                    .put("token_matches", tokenMatches.get())
                    .put("token_mismatches", tokenMismatches.get())
                    .put("last_wav_sha", lastWavSha)
                    .put("wav_matches", wavMatches.get())
                    .put("wav_mismatches", wavMismatches.get()),
            )
            .put(
                "hardware",
                JSONObject()
                    .put("samples", hardwareSamples)
                    .put("latest", hardwareLatest)
                    .put("peak_pss_mb", round2(peakPssMb))
                    .put("peak_native_heap_mb", round2(peakNativeHeapMb)),
            )
    }

    fun reset() {
        stages.clear(); ttfaCold.samples.clear(); ttfaWarm.samples.clear(); queueWait.samples.clear()
        queueDepth.clear(); producerComplete.samples.clear(); consumerWait.clear()
        cacheHits.clear(); cacheMisses.clear(); fallbacks.clear()
        requests.set(0); tokenHashes.clear(); lastTokenKey = null; lastTokenHash = null; lastTokenCount = 0; lastWavSha = null
        tokenMatches.set(0); tokenMismatches.set(0); wavMatches.set(0); wavMismatches.set(0)
        hardwareLatest = JSONObject(); peakPssMb = 0.0; peakNativeHeapMb = 0.0; hardwareSamples = 0
    }

    private fun addSample(bucket: Bucket, durationMs: Double, cpuMs: Long) {
        synchronized(bucket.samples) {
            bucket.samples += PerfStageSample(durationMs, cpuMs)
            if (bucket.samples.size > MAX_SAMPLES) bucket.samples.removeAt(0)
        }
    }

    private fun summarize(bucket: Bucket): JSONObject = synchronized(bucket.samples) {
        if (bucket.samples.isEmpty()) return@synchronized JSONObject().put("count", 0)
        val values = bucket.samples.map { it.durationMs }.sorted()
        val cpu = bucket.samples.map { it.cpuMs.toDouble() }.sorted()
        JSONObject()
            .put("count", values.size)
            .put("mean_ms", round2(values.average()))
            .put("p50_ms", round2(percentile(values, 0.50)))
            .put("p90_ms", round2(percentile(values, 0.90)))
            .put("p95_ms", round2(percentile(values, 0.95)))
            .put("p99_ms", round2(percentile(values, 0.99)))
            .put("max_ms", round2(values.last()))
            .put("cpu_per_wall", round2(cpu.average() / max(0.001, values.average())))
    }

    private fun summarizeByKey(buckets: ConcurrentHashMap<String, Bucket>): JSONObject =
        JSONObject().apply {
            buckets.keys.sorted().forEach { put(it, summarize(buckets[it]!!)) }
        }

    private fun percentile(sorted: List<Double>, p: Double): Double {
        if (sorted.isEmpty()) return 0.0
        val index = minOf(sorted.lastIndex, maxOf(0, ceil(p * sorted.lastIndex).toInt()))
        return sorted[index]
    }

    private fun round2(value: Double): Double = Math.round(value * 100.0) / 100.0

    fun sha256(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { "%02x".format(it) }
    }

    fun sha256(ints: IntArray): String {
        val bytes = ByteArray(ints.size * 4)
        ints.forEachIndexed { index, value ->
            val offset = index * 4
            bytes[offset] = (value ushr 24).toByte()
            bytes[offset + 1] = (value ushr 16).toByte()
            bytes[offset + 2] = (value ushr 8).toByte()
            bytes[offset + 3] = value.toByte()
        }
        return sha256(bytes)
    }
}

object PerfSampler {
    private const val INTERVAL_MS = 250L
    @Volatile private var running = false

    fun start(context: Context) {
        if (running) return
        running = true
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val batteryIntent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val pid = Process.myPid()
        var lastCpuTicks = 0L
        var lastSampleNs = System.nanoTime()
        Thread({
            while (running) {
                try {
                    val now = System.nanoTime()
                    val stat = File("/proc/$pid/stat").readText()
                    val fields = stat.substring(stat.lastIndexOf(')') + 1).trim().split(' ')
                    val cpuTicks = (fields[11].toLongOrNull() ?: 0L) + (fields[12].toLongOrNull() ?: 0L)
                    val elapsedSec = (now - lastSampleNs) / 1_000_000_000.0
                    val cpuPercent = if (elapsedSec > 0 && lastCpuTicks > 0) {
                        (cpuTicks - lastCpuTicks) * 100.0 / 100.0 / elapsedSec
                    } else 0.0
                    lastCpuTicks = cpuTicks
                    lastSampleNs = now

                    val amPssMb = activityManager.getProcessMemoryInfo(intArrayOf(pid))
                        .firstOrNull()?.totalPss?.div(1024.0) ?: 0.0
                    val pssMb = max(amPssMb, readPssMb(pid))
                    val nativeHeapMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
                    val batteryTempC = (batteryIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10.0
                    PerfStats.recordHardware(
                        stage = TimingContext.currentStage(),
                        cpuPercent = cpuPercent,
                        cpuFreqMHz = readLong("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") / 1000L,
                        gpuClkMHz = readLong("/sys/class/kgsl/kgsl-3d0/gpuclk") / 1_000_000L,
                        thermalC = max(maxThermalC(), batteryTempC),
                        pssMb = pssMb,
                        nativeHeapMb = nativeHeapMb,
                    )
                } catch (_: Throwable) {
                }
                Thread.sleep(INTERVAL_MS)
            }
        }, "gsv-perf-sampler").apply { isDaemon = true }.start()
    }

    fun stop() {
        running = false
    }

    private fun readLong(path: String): Long = runCatching { File(path).readText().trim().toLongOrNull() ?: 0L }.getOrDefault(0L)

    private fun readPssMb(pid: Int): Double = runCatching {
        File("/proc/$pid/smaps_rollup").useLines { lines ->
            lines.firstOrNull { it.startsWith("Pss:") }
                ?.substringAfter("Pss:")?.trim()?.split(' ')?.firstOrNull()
                ?.toLongOrNull()?.div(1024.0) ?: 0.0
        }
    }.getOrDefault(0.0)

    private fun maxThermalC(): Double {
        val zones = File("/sys/class/thermal").listFiles()?.filter { it.name.startsWith("thermal_zone") } ?: return 0.0
        return zones.mapNotNull { zone ->
            runCatching { (File(zone, "temp").readText().trim().toDoubleOrNull() ?: 0.0) / 1000.0 }.getOrNull()
        }.maxOrNull() ?: 0.0
    }
}

object GsvPerfConfig {
    @Volatile var t2sThreads: Int = 4
    @Volatile var prefillThreads: Int = 4
    @Volatile var vitsWarmup: Boolean = true

    fun load(root: File) {
        val file = File(root, "perf-config.json")
        if (!file.isFile) return
        runCatching {
            val json = JSONObject(file.readText())
            t2sThreads = json.optInt("t2s_threads", t2sThreads).coerceIn(1, 8)
            prefillThreads = json.optInt("prefill_threads", prefillThreads).coerceIn(1, 8)
            vitsWarmup = json.optBoolean("vits_warmup", vitsWarmup)
        }
    }

    fun snapshot(): JSONObject = JSONObject()
        .put("t2s_threads", t2sThreads)
        .put("prefill_threads", prefillThreads)
        .put("vits_warmup", vitsWarmup)
}
