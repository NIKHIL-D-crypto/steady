#include <jni.h>
#include <cstdint>
#include <cstdio>
#include <unistd.h>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define STEADY_HAS_NEON 1
#else
#define STEADY_HAS_NEON 0
#endif

namespace {

inline const char* compiledAbi() {
#if defined(__aarch64__)
    return "arm64-v8a";
#elif defined(__arm__)
    return "armeabi-v7a";
#elif defined(__x86_64__)
    return "x86_64";
#elif defined(__i386__)
    return "x86";
#else
    return "unknown";
#endif
}

// Converts packed little-endian ARGB (0xAARRGGBB -> bytes B, G, R, A) to Rec.709 luma:
// (R * 54 + G * 183 + B * 19) >> 8, matching hdrmerge.kt bit-for-bit.
void argbToGreyImpl(const int32_t* src, uint8_t* dst, int32_t count) {
    int32_t i = 0;
#if STEADY_HAS_NEON
    const uint8x8_t wB = vdup_n_u8(19);
    const uint8x8_t wG = vdup_n_u8(183);
    const uint8x8_t wR = vdup_n_u8(54);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(src);
    for (; i + 8 <= count; i += 8) {
        uint8x8x4_t px = vld4_u8(bytes + i * 4);
        uint16x8_t acc = vmull_u8(px.val[2], wR);
        acc = vmlal_u8(acc, px.val[1], wG);
        acc = vmlal_u8(acc, px.val[0], wB);
        vst1_u8(dst + i, vshrn_n_u16(acc, 8));
    }
#endif
    for (; i < count; ++i) {
        const uint32_t c = static_cast<uint32_t>(src[i]);
        const uint32_t r = (c >> 16) & 255u;
        const uint32_t g = (c >> 8) & 255u;
        const uint32_t b = c & 255u;
        dst[i] = static_cast<uint8_t>((r * 54u + g * 183u + b * 19u) >> 8);
    }
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_app_steady_NativeCore_nativeInfo(JNIEnv* env, jobject /* thiz */) {
    const long pageKb = sysconf(_SC_PAGESIZE) / 1024;
    char buf[96];
    std::snprintf(
        buf,
        sizeof(buf),
        "%s, NEON=%s, page=%ldKB",
        compiledAbi(),
        STEADY_HAS_NEON ? "yes" : "no",
        pageKb
    );
    return env->NewStringUTF(buf);
}

extern "C" JNIEXPORT void JNICALL
Java_app_steady_NativeCore_nativeArgbToGrey(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray argb,
    jbyteArray out,
    jint outOffset,
    jint count
) {
    if (argb == nullptr || out == nullptr || count <= 0 || outOffset < 0) return;
    const jsize srcLen = env->GetArrayLength(argb);
    const jsize dstLen = env->GetArrayLength(out);
    if (count > srcLen || outOffset > dstLen - count) return;

    jint* srcPtr = static_cast<jint*>(env->GetPrimitiveArrayCritical(argb, nullptr));
    if (srcPtr == nullptr) return;
    jbyte* dstPtr = static_cast<jbyte*>(env->GetPrimitiveArrayCritical(out, nullptr));
    if (dstPtr == nullptr) {
        env->ReleasePrimitiveArrayCritical(argb, srcPtr, JNI_ABORT);
        return;
    }

    argbToGreyImpl(
        reinterpret_cast<const int32_t*>(srcPtr),
        reinterpret_cast<uint8_t*>(dstPtr) + outOffset,
        count
    );

    env->ReleasePrimitiveArrayCritical(out, dstPtr, 0);
    env->ReleasePrimitiveArrayCritical(argb, srcPtr, JNI_ABORT);
}
