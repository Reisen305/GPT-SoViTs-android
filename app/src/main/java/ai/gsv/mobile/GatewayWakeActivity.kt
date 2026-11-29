package ai.gsv.mobile

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout

class GatewayWakeActivity : Activity() {
    private val handler = Handler(Looper.getMainLooper())
    private var lastWakeNanos = 0L
    private val finishIfIdle = object : Runnable {
        override fun run() {
            val lastActivity = maxOf(lastWakeNanos, GsvRuntime.lastRequestActivityNanos)
            val idleMillis = (System.nanoTime() - lastActivity) / 1_000_000L
            if (!GsvRuntime.hasActiveRequests && idleMillis >= IDLE_MILLIS) {
                finish()
            } else {
                handler.postDelayed(this, CHECK_MILLIS)
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // ColorOS treats a visible non-focusable window as an input-dispatch ANR.
        window.addFlags(WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE)
        // 1px sentinel keeps ColorOS TransparentWindowDetector from treating this
        // window as "empty" and freezing the process mid-request.
        val sentinel = View(this).apply {
            layoutParams = FrameLayout.LayoutParams(1, 1, Gravity.TOP or Gravity.START)
            setBackgroundColor(0x01000000)
        }
        setContentView(FrameLayout(this).apply { addView(sentinel) })
        val preferences = getSharedPreferences(LOCAL_TTS_GATEWAY_PREFERENCES, MODE_PRIVATE)
        if (GsvRuntime.apiEndpoint == null && preferences.getBoolean(LocalOpenAiService.PREF_ENABLED, false)) {
            startForegroundService(
                Intent(this, LocalOpenAiService::class.java)
                    .setAction(LocalOpenAiService.ACTION_START)
                    .putExtra(LocalOpenAiService.EXTRA_PORT, preferences.getInt(LocalOpenAiService.PREF_PORT, 5000)),
            )
        }
        keepAwake()
    }

    override fun onStart() {
        super.onStart()
        keepAwake()
    }

    override fun onStop() {
        handler.removeCallbacks(finishIfIdle)
        super.onStop()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        keepAwake()
    }

    private fun keepAwake() {
        lastWakeNanos = System.nanoTime()
        handler.removeCallbacks(finishIfIdle)
        handler.post(finishIfIdle)
    }

    override fun onDestroy() {
        handler.removeCallbacks(finishIfIdle)
        super.onDestroy()
    }

    private companion object {
        const val IDLE_MILLIS = 30_000L
        const val CHECK_MILLIS = 1_000L
    }
}
