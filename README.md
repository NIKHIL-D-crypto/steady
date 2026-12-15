Steady

A native Android video stabilizer.

Steady is an experimental Android application designed to reduce unwanted camera shake in live video recordings and existing videos.

It combines Android's available camera stabilization capabilities with a custom image-based stabilization pipeline. For imported videos, it analyzes camera movement and applies frame-by-frame corrections before exporting a stabilized copy.

Features

Live Camera Stabilization

- Live camera preview with stabilization.
- Video recording with the stabilized preview output.
- Uses the phone's built-in stabilization when supported.
- Includes a custom image-based stabilization fallback.
- Toggle Steady's own stabilization on and off.
- Adjustable stabilization crop, from 2% to 30%.
- Exposure compensation control.
- Pinch-to-zoom and camera gestures.

Imported Video Stabilization

- Import existing videos using Android's Photo Picker.
- Analyze movement across video frames.
- Calculate camera movement and rotation.
- Apply frame-by-frame stabilization corrections.
- Adjustable crop amount.
- Export the stabilized video as an MP4.
- Preserve the original video's audio.
- Save processed videos to "Movies/Steady".

Performance Monitoring

Steady includes an information panel with runtime diagnostics:

- Processing-stage frame rate.
- Measured camera movement.
- Applied stabilization displacement.
- Rotation correction.
- Battery consumption estimates.
- Battery temperature.
- Thermal throttling status.
- Thermal headroom, when supported by the device.

These measurements help evaluate the application's processing behaviour on different Android devices.

How It Works

Steady uses different processing approaches for live camera footage and imported videos.

1. Live stabilization

The application processes camera frames using CameraX and OpenGL ES 2.0.

A lightweight image-analysis pipeline:

- Creates a reduced-resolution grayscale representation of the camera image.
- Divides the image into smaller regions.
- Estimates movement between consecutive frames.
- Estimates horizontal movement, vertical movement and rotational movement.
- Applies compensating transformations to the displayed and recorded output.

The stabilization uses a crop/zoom margin to compensate for camera movement without exposing empty image edges.

2. Imported video stabilization

Imported videos go through a two-stage process:

1. Motion analysis: Media3 processes the video frames and measures movement using the same "ShiftEstimator" used by the live stabilization pipeline.
2. Video rendering: A smoothing algorithm calculates correction paths and applies frame-specific transformations. Media3 then encodes the stabilized output.

Unlike live stabilization, imported-video processing can consider movement before and after a particular frame when calculating its correction.

Technology Stack

Technology| Purpose
Kotlin| Application development
Android SDK| Native Android platform
CameraX| Camera preview and recording
OpenGL ES 2.0| Live frame processing
EGL| Graphics rendering
Android Media3 Transformer| Video analysis and rendering
Android Photo Picker| Video selection
MediaStore| Exporting videos
Gradle| Build system
GitHub Actions| Automated APK builds

Requirements

- Android 10 (API 29) or newer.
- Camera permission.
- Microphone permission for audio recording.
- Sufficient storage for imported and exported videos.

Development requirements

- JDK 17
- Android Gradle Plugin 9.0.1
- Gradle 9.9.3
- Android SDK 36

Building from Source

Clone the repository:

git clone https://github.com/YOUR_USERNAME/steady.git

Open the project in Android Studio and allow Gradle to synchronize.

Build the debug APK:

gradle assembleDebug

The generated APK is located at:

build/outputs/apk/debug/

Automated Builds

Steady includes a GitHub Actions workflow.

The workflow:

- Runs when changes are pushed to the "main" branch.
- Supports manual execution through GitHub Actions.
- Sets up Java 17 and Gradle.
- Builds the debug APK.
- Uploads the APK as a workflow artifact.
- Publishes the latest debug build as a GitHub Release named "latest".

The automated release is a debug build, not a production-signed release.

Project Structure

steady/
├── .github/
│   └── workflows/
│       └── build.yml
├── src/
│   └── main/
│       ├── java/
│       │   └── app/
│       │       └── steady/
│       │           ├── MainActivity.kt
│       │           ├── PowerMeter.kt
│       │           ├── Stabilizer.kt
│       │           └── VideoImport.kt
│       └── AndroidManifest.xml
├── build.gradle.kts
└── settings.gradle.kts

Core Components

- MainActivity.kt — Application interface, camera lifecycle, recording controls, video importing and processing coordination.
- Stabilizer.kt — Motion estimation and real-time image stabilization using OpenGL ES.
- VideoImport.kt — Imported-video analysis, stabilization planning, rendering and export.
- PowerMeter.kt — Battery, temperature and thermal performance monitoring.

Current Version

0.1.0

Steady is an early-stage project. Its stabilization behaviour and performance may vary depending on the device, camera hardware, video characteristics and available processing resources.

License

No open-source license is currently specified. All rights reserved unless a license is added to this repository.
