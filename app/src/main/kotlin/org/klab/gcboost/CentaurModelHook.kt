package org.klab.gcboost

import android.os.ParcelFileDescriptor
import android.util.Log
import java.io.File

/**
 * Serves our own Pro Res Zoom (centaur) models while leaving MDD's downloaded files untouched.
 *
 * MDD re-checks the sha1 of downloaded files during periodic maintenance. If a file was replaced, it marks the file
 * corrupted and sets the whole `centaur` group back to "not downloaded", which turns 100x off. So the MDD copies must
 * stay original. install_stub.sh puts our models in files/gcamboost_centaur/, under the same names as the MDD files
 * they replace (datadownloadfile_<n>).
 *
 * GCam opens each model for the native pipeline with ParcelFileDescriptor.open(file, MODE_READ_ONLY). This hook swaps
 * in the override file when one exists. MDD's checksum check reads through an InputStream, so it still sees the
 * original. Only a framework API is hooked, so this should survive GCam updates.
 */
class CentaurModelHook(private val module: MainHook) {
    companion object {
        private const val TAG = "GCamBoost"
        private const val MDD_DIR = "/files/datadownload/shared/public/"
        private const val OVERRIDE_DIR = "/files/gcamboost_centaur/"
    }

    private val logged = HashSet<String>()

    fun install() {
        try {
            val open = ParcelFileDescriptor::class.java.getDeclaredMethod("open", File::class.java, Int::class.javaPrimitiveType)
            module.hookMethod(open).intercept { chain ->
                val file = chain.args[0] as? File
                val mode = chain.args[1] as? Int
                val override = if (file != null && mode == ParcelFileDescriptor.MODE_READ_ONLY) overrideFor(file) else null
                if (override == null) chain.proceed() else chain.proceed(arrayOf<Any?>(override, mode))
            }
            module.logMessage(Log.INFO, TAG, "Hooked centaur model open")
        } catch (t: Throwable) {
            module.logMessage(Log.ERROR, TAG, "centaur model hook failed: $t")
        }
    }

    private fun overrideFor(file: File): File? {
        val path = file.path
        val i = path.indexOf(MDD_DIR)
        if (i < 0) return null
        val override = File(path.substring(0, i) + OVERRIDE_DIR + file.name)
        if (!override.isFile) return null
        synchronized(logged) {
            if (logged.add(file.name)) {
                module.logMessage(Log.INFO, TAG, "centaur model ${file.name} <- ${override.path} (${override.length()} B)")
            }
        }
        return override
    }
}
