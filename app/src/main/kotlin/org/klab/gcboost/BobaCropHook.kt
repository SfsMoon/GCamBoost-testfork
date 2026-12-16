package org.klab.gcboost

import android.graphics.Rect
import android.hardware.camera2.CaptureResult
import android.opengl.GLES20
import android.os.SystemClock
import android.util.Log
import io.github.libxposed.api.XposedModuleInterface
import java.lang.reflect.Method
import java.lang.reflect.Modifier

/**
 * Pro Res Zoom past the HAL maximum (30x on husky) for the final photo.
 *
 * The viewfinder already crops past 30x in software (camera.enable_boba_jelly_vfe): its shader gets the uniform
 * `croppingZoomFactor` = boba_jelly_threshold / zoom (30 / zoom, 1.0 below 30x).
 *
 * The photo path takes its crop from one method of NativeMetadataConverter's (obfuscated) base class: the one that
 * returns the crop Rect of a capture result. On a Pixel 10 the HAL reports RESULT_POST_PROC_ZOOM_TARGET_ZOOM_RATIO,
 * and that method shrinks SCALER_CROP_REGION by maxZoom / targetZoom. The husky HAL has no such key, so the photo
 * stays at 30x. This hook does the same shrink with the factor the viewfinder is using.
 *
 * Only framework APIs and one unobfuscated class name are used, so it should survive GCam updates.
 */
class BobaCropHook(private val module: MainHook) {
    companion object {
        private const val TAG = "GCamBoost"
        private const val UNIFORM = "croppingZoomFactor"
        // The factor is re-sent every viewfinder frame while the crop pass runs. An older value is stale.
        private const val MAX_AGE_MS = 1500L

        @Volatile private var factor = 1f
        @Volatile private var stampMs = 0L
        private val pendingLocation = ThreadLocal<Int?>()
    }

    private var lastLogMs = 0L
    private var loggedFactor = 1f

    fun install(param: XposedModuleInterface.PackageLoadedParam) {
        hookUniform()
        hookCrop(param)
    }

    private fun hookUniform() {
        try {
            val intT = Int::class.javaPrimitiveType
            val floatT = Float::class.javaPrimitiveType
            val getLoc = GLES20::class.java.getDeclaredMethod("glGetUniformLocation", intT, String::class.java)
            module.hookMethod(getLoc).intercept { chain ->
                val loc = chain.proceed()
                if (chain.args[1] == UNIFORM && loc is Int && loc >= 0) pendingLocation.set(loc)
                loc
            }
            val uniform1f = GLES20::class.java.getDeclaredMethod("glUniform1f", intT, floatT)
            module.hookMethod(uniform1f).intercept { chain ->
                val pending = pendingLocation.get()
                if (pending != null) {
                    pendingLocation.set(null)
                    val v = chain.args[1]
                    if (chain.args[0] == pending && v is Float && v > 0f && v <= 1f) {
                        factor = v
                        stampMs = SystemClock.elapsedRealtime()
                        if (kotlin.math.abs(v - loggedFactor) > 0.02f) {
                            loggedFactor = v
                            module.logMessage(Log.INFO, TAG, "boba crop factor %.3f (zoom %.1fx)".format(v, 30f / v))
                        }
                    }
                }
                chain.proceed()
            }
            module.logMessage(Log.INFO, TAG, "Hooked GL uniform $UNIFORM")
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "GL uniform hook failed: $t")
        }
    }

    private fun hookCrop(param: XposedModuleInterface.PackageLoadedParam) {
        try {
            val conv = param.defaultClassLoader.loadClass("com.google.googlex.gcam.hdrplus.NativeMetadataConverter")
            val base = conv.superclass ?: return
            val candidates = base.declaredMethods.filter {
                !Modifier.isStatic(it.modifiers) && it.returnType == Rect::class.java && it.parameterTypes.size == 1 &&
                    !it.parameterTypes[0].isPrimitive
            }
            if (candidates.size != 1) {
                module.logMessage(Log.ERROR, TAG, "boba crop: ${candidates.size} crop methods in ${base.name}, not hooking")
                return
            }
            val method = candidates[0]
            module.hookMethod(method).intercept { chain ->
                val rect = chain.proceed() as? Rect ?: return@intercept null
                val f = factor
                if (f >= 0.999f || SystemClock.elapsedRealtime() - stampMs > MAX_AGE_MS) return@intercept rect
                // Only when the HAL itself sits at its maximum zoom (otherwise the viewfinder factor is not ours to apply).
                val halZoom = zoomRatioOf(chain.args[0])
                if (halZoom != null && halZoom < 29f) return@intercept rect
                val w = (rect.width() * f).toInt().coerceAtLeast(2)
                val h = (rect.height() * f).toInt().coerceAtLeast(2)
                val left = rect.centerX() - w / 2
                val top = rect.centerY() - h / 2
                val out = Rect(left, top, left + w, top + h)
                val now = SystemClock.elapsedRealtime()
                if (now - lastLogMs > 2000) {
                    lastLogMs = now
                    module.logMessage(Log.INFO, TAG, "boba crop $rect -> $out (factor %.3f, hal zoom $halZoom)".format(f))
                }
                out
            }
            module.logMessage(Log.INFO, TAG, "Hooked crop ${base.name}#${method.name}")
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "boba crop hook failed: $t")
        }
    }

    // The argument wraps a CaptureResult; read CONTROL_ZOOM_RATIO through its (obfuscated) Key getter.
    private var keyGetter: Method? = null
    private fun zoomRatioOf(result: Any?): Float? {
        if (result == null) return null
        return try {
            val m = keyGetter?.takeIf { it.declaringClass.isInstance(result) } ?: result.javaClass.methods.firstOrNull {
                it.parameterTypes.size == 1 && it.parameterTypes[0] == CaptureResult.Key::class.java
            }?.also { keyGetter = it } ?: return null
            m.invoke(result, CaptureResult.CONTROL_ZOOM_RATIO) as? Float
        } catch (t: Throwable) {
            null
        }
    }
}
