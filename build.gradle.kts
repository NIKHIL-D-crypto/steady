plugins {
    // AGP 9 compiles Kotlin itself, so no Kotlin plugin is declared.
    id("com.android.application") version "9.0.1"
}

android {
    namespace = "app.steady"
    compileSdk = 36
    // Matches the preinstalled NDK r29 on GitHub Actions (16 KB page-aligned by default).
    ndkVersion = "29.0.14206865"
    defaultConfig {
        applicationId = "app.steady"
        // shortcut: Android 10+ only (saves videos without a storage permission), upgrade if you must support older phones.
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        ndk {
            abiFilters += listOf("arm64-v8a", "armeabi-v7a")
        }
    }
    androidResources {
        // Keep bundled .tflite models uncompressed so LiteRT can memory-map them directly.
        noCompress += "tflite"
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.5"
        }
    }
    // Same key every build, so a new APK installs over the old one. Debug only: never use it for Google Play.
    signingConfigs.getByName("debug").storeFile = file("debug.keystore")
}

dependencies {
    val camerax = "1.6.2"
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-video:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    implementation("androidx.camera:camera-extensions:$camerax")
    implementation("androidx.activity:activity:1.10.1")
    // Decodes and re-encodes imported videos (also brings Media3's effects and Guava).
    implementation("androidx.media3:media3-transformer:1.11.1")
    // On-device subject segmentation (people, pets, objects) for Portrait mode bokeh (~200 KB; model via Play Services).
    implementation("com.google.android.gms:play-services-mlkit-subject-segmentation:16.0.0-beta1")
    // LiteRT runtime + GPU delegate for Portrait 2.0 monocular depth estimation (MiDaS Small).
    val litert = "1.4.0"
    implementation("com.google.ai.edge.litert:litert:$litert")
    implementation("com.google.ai.edge.litert:litert-gpu:$litert")
    implementation("com.google.ai.edge.litert:litert-gpu-api:$litert")
}
