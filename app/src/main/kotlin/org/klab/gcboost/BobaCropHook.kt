package org.klab.gcboost

import android.graphics.Rect
import android.hardware.camera2.CaptureRequest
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
        // The factor is re-sent every viewfinder frame while the crop pass runs, but the viewfinder can stall
        // while a shot is captured, so allow a generous age. The requested zoom ratio guards against a factor
        // left over from an earlier zoom past 30x.
        private const val MAX_AGE_MS = 30_000L

        @Volatile private var factor = 1f
        @Volatile private var stampMs = 0L
        // Last CONTROL_ZOOM_RATIO GCam put in a capture request (logical camera), NaN until seen.
        @Volatile private var requestedZoom = Float.NaN
        private val pendingLocation = ThreadLocal<Int?>()
    }

    private val lastLogByCaller = HashMap<String, Long>()
    private var loggedFactor = 1f
    private var lastPayloadLogMs = 0L

    fun install(param: XposedModuleInterface.PackageLoadedParam) {
        hookUniform()
        hookRequestZoom()
        hookCrop(param)
        hookPayloadDiag(param)
    }

    private fun hookRequestZoom() {
        try {
            val set = CaptureRequest.Builder::class.java.getDeclaredMethod("set", CaptureRequest.Key::class.java, Any::class.java)
            module.hookMethod(set).intercept { chain ->
                if (chain.args[0] == CaptureRequest.CONTROL_ZOOM_RATIO) {
                    val z = chain.args[1] as? Float
                    if (z != null) requestedZoom = z
                }
                chain.proceed()
            }
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "request zoom hook failed: $t")
        }
    }

    // Diagnostic: what the HAL hands the native pipeline for every payload frame of a shot.
    private fun hookPayloadDiag(param: XposedModuleInterface.PackageLoadedParam) {
        try {
            val cls = param.defaultClassLoader.loadClass("com.google.googlex.gcam.hdrplus.NativeHdrPlusAndroidInterface")
            val m = cls.declaredMethods.firstOrNull { it.name == "nativeAddPayloadFrame" } ?: return
            val idx = m.parameterTypes.indexOfFirst { CaptureResult::class.java.isAssignableFrom(it) }
            if (idx < 0) return
            module.hookMethod(m).intercept { chain ->
                val now = SystemClock.elapsedRealtime()
                if (now - lastPayloadLogMs > 1000) {
                    lastPayloadLogMs = now
                    (chain.args[idx] as? CaptureResult)?.let { logResult("payload", it) }
                }
                chain.proceed()
            }
            module.logMessage(Log.INFO, TAG, "Hooked ${cls.simpleName}#${m.name}")
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "payload diag hook failed: $t")
        }
        try {
            val jni = param.defaultClassLoader.loadClass("com.google.googlex.gcam.GcamModuleJNI")
            for (name in listOf("ShotParams_final_jpg_extra_digital_zoom_set", "ShotParams_zoom_plus_enabled_set",
                    "ShotParams_crop_merged_output_set")) {
                val m = jni.declaredMethods.firstOrNull { it.name == name } ?: continue
                module.hookMethod(m).intercept { chain ->
                    module.logMessage(Log.INFO, TAG, "boba $name(${chain.args.lastOrNull()})")
                    chain.proceed()
                }
            }
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "shot params diag hook failed: $t")
        }
    }

    private fun fmt(v: Any?): String = when (v) {
        null -> "null"
        is IntArray -> v.contentToString()
        is FloatArray -> v.contentToString()
        is LongArray -> v.contentToString()
        is ByteArray -> "byte[${v.size}]"
        is Array<*> -> v.joinToString(prefix = "[", postfix = "]")
        else -> v.toString()
    }

    private fun logResult(what: String, r: CaptureResult) {
        try {
            val sb = StringBuilder("boba $what: reqZoom=$requestedZoom factor=%.3f".format(factor))
            for (k in r.keys) {
                val n = k.name
                if (n.contains("crop", true) || n.contains("zoom", true) || n == "android.sensor.pixelMode" ||
                    n.contains("MeshWarp", true)) {
                    sb.append(" | ").append(n).append('=').append(fmt(r.get(k)))
                }
            }
            module.logMessage(Log.INFO, TAG, sb.toString())
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "boba $what log failed: $t")
        }
    }

    private fun callerOf(): String {
        val st = Throwable().stackTrace
        return st.asSequence().map { "${it.className}.${it.methodName}" }.filterNot {
            it.startsWith("org.klab.") || it.startsWith("java.") || it.startsWith("android.") || it.startsWith("dalvik.") ||
                it.startsWith("io.github.") || it.startsWith("org.lsposed.") || it.startsWith("de.robv.") ||
                it.startsWith("LSP") || it.startsWith("kotlin.")
        }.take(3).joinToString(" < ")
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
                val age = SystemClock.elapsedRealtime() - stampMs
                // The argument may be a physical camera's result, whose own zoom ratio is not the logical one, so
                // the logical zoom comes from the last capture request.
                val reqZoom = requestedZoom
                val halZoom = zoomRatioOf(chain.args[0])
                val skip = when {
                    f >= 0.999f -> "no factor"
                    age > MAX_AGE_MS -> "stale ${age}ms"
                    !reqZoom.isNaN() && reqZoom < 29f -> "requested zoom $reqZoom"
                    else -> null
                }
                var out = rect
                if (skip == null) {
                    val w = (rect.width() * f).toInt().coerceAtLeast(2)
                    val h = (rect.height() * f).toInt().coerceAtLeast(2)
                    val left = rect.centerX() - w / 2
                    val top = rect.centerY() - h / 2
                    out = Rect(left, top, left + w, top + h)
                }
                if (f < 0.999f) {
                    val caller = callerOf()
                    val now = SystemClock.elapsedRealtime()
                    val last = synchronized(lastLogByCaller) { lastLogByCaller[caller] ?: 0L }
                    if (now - last > 1000) {
                        synchronized(lastLogByCaller) { lastLogByCaller[caller] = now }
                        module.logMessage(
                            Log.INFO, TAG,
                            "boba crop $rect -> $out (factor %.3f, req zoom $reqZoom, arg zoom $halZoom, ${skip ?: "applied"}) from $caller".format(f)
                        )
                    }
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
