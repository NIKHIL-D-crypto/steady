// Inside class RawResultCache (hdrphoto.kt lines 419–437)
class RawResultCache {
    private val active = AtomicBoolean(false)
    private val lock = Any()
    private val entries = ArrayDeque<Pair<Long, TotalCaptureResult>>(192) // was 64

    val callback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            if (!active.get()) return
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: return
            synchronized(lock) {
                if (entries.size >= 192) entries.removeFirst() // was 64
                entries.addLast(ts to result)
            }
        }
    }