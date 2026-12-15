package app.steady

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock

// What a session costs the phone: heat, battery used, and the phone's own throttling level.
// shortcut: whole-phone figures, so anything else running at the same time is counted too, and charging hides the drain.
class PowerMeter(private val context: Context) {
    private val battery = context.getSystemService(BatteryManager::class.java)
    private val power = context.getSystemService(PowerManager::class.java)
    private var label = "launch"
    private var startMs = SystemClock.elapsedRealtime()
    private var startTemp = temperature()
    private var startCharge = charge()
    private var frozen: String? = null

    fun start(label: String) {
        this.label = label
        startMs = SystemClock.elapsedRealtime()
        startTemp = temperature()
        startCharge = charge()
        frozen = null
    }

    // Keeps the figures as they are now, until the next start.
    fun stop() {
        if (frozen == null) frozen = measure()
    }

    fun line(): String = frozen ?: measure()

    private fun sticky(): Intent? = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))

    private fun temperature() = (sticky()?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0) / 10f

    // Micro-amp-hours left in the battery; 0 or less when the phone does not say.
    private fun charge() = battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CHARGE_COUNTER)

    private fun measure(): String {
        val secs = (SystemClock.elapsedRealtime() - startMs) / 1000
        val temp = temperature()
        val thermal = listOf("none", "light", "moderate", "severe", "critical", "emergency", "shutdown")
            .getOrElse(power.currentThermalStatus) { "?" }
        var s = "Power since $label (%d:%02d): %.1f°C (%+.1f) | throttling: %s".format(secs / 60, secs % 60, temp, temp - startTemp, thermal)
        if (Build.VERSION.SDK_INT >= 30) {
            val headroom = power.getThermalHeadroom(10)
            if (!headroom.isNaN()) s += " | headroom %.2f (1.0 = throttled)".format(headroom)
        }
        val plugged = (sticky()?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0) != 0
        val used = (startCharge - charge()) / 1000f // mAh
        s += when {
            plugged -> " | charging, battery drain not measured"
            startCharge <= 0 || charge() <= 0 -> " | battery counter not available"
            secs < 30 -> " | used %.1f mAh".format(used)
            else -> " | used %.1f mAh (about %.0f mA)".format(used, used * 3600f / secs)
        }
        return s
    }
}
