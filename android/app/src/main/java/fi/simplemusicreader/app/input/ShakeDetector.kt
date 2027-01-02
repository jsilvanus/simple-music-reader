package fi.simplemusicreader.app.input

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlin.math.sqrt

/**
 * Listens for a deliberate two-peak phone shake while the Activity is resumed and invokes
 * [onShake]. Automatically unregisters the accelerometer whenever the app is paused or [enabled]
 * is false.
 */
@Composable
fun ShakeToReportEffect(
    enabled: Boolean,
    onShake: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val latestOnShake by rememberUpdatedState(onShake)

    DisposableEffect(context, lifecycleOwner, enabled) {
        if (!enabled) {
            return@DisposableEffect onDispose {}
        }

        val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        val accelerometer = sensorManager?.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
            ?: return@DisposableEffect onDispose {}

        val shakeThresholdG = 2.35f
        val shakeWindowMs = 550L
        val shakeCooldownMs = 1800L
        var lastPeakMs = 0L
        var peakCount = 0
        var lastTriggerMs = 0L
        var registered = false

        val listener = object : SensorEventListener {
            override fun onSensorChanged(event: SensorEvent) {
                val gx = event.values[0] / SensorManager.GRAVITY_EARTH
                val gy = event.values[1] / SensorManager.GRAVITY_EARTH
                val gz = event.values[2] / SensorManager.GRAVITY_EARTH
                val gForce = sqrt((gx * gx + gy * gy + gz * gz).toDouble()).toFloat()

                if (gForce < shakeThresholdG) return
                val now = System.currentTimeMillis()
                if (now - lastTriggerMs < shakeCooldownMs) return

                if (now - lastPeakMs > shakeWindowMs) {
                    peakCount = 0
                }
                // Debounce within a single swing
                if (now - lastPeakMs < 110L) return

                lastPeakMs = now
                peakCount += 1
                if (peakCount >= 2) {
                    peakCount = 0
                    lastTriggerMs = now
                    latestOnShake()
                }
            }

            override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
        }

        fun register() {
            if (!registered) {
                registered = sensorManager.registerListener(
                    listener,
                    accelerometer,
                    SensorManager.SENSOR_DELAY_UI,
                )
            }
        }

        fun unregister() {
            if (registered) {
                sensorManager.unregisterListener(listener)
                registered = false
            }
        }

        if (lifecycleOwner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            register()
        }

        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> register()
                Lifecycle.Event.ON_PAUSE, Lifecycle.Event.ON_STOP -> unregister()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)

        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            unregister()
        }
    }
}
