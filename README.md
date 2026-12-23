Steady

A native Android video stabilizer with GPU-accelerated processing and computational photography.

Steady is an experimental Android camera application built around custom motion estimation, real-time video stabilization and offline video processing.

Features

- Live Stabilization: Real-time camera stabilization using custom motion estimation and OpenGL ES.
- Video Processing: Stabilize existing videos with offline motion analysis and trajectory smoothing.
- GPU Acceleration: OpenGL ES compute shaders with CPU fallback.
- Video Enhancement: Denoising, sharpening and colour grading.
- Computational Photography: HDR, burst merging, super-resolution, portrait blur and RAW stacking.
- Performance Diagnostics: Frame-rate, battery, thermal and hardware monitoring.

Technology Stack

Kotlin · C++17 · Android SDK · CameraX · Camera2 · OpenGL ES · EGL · Media3 · CMake · ARM NEON

Requirements

- Android 10 (API 29) or newer.
- Compatible camera hardware for advanced capture features.
- GPU capabilities vary by device.

Build

git clone https://github.com/NIKHIL-D-crypto/steady.git
cd steady
gradle assembleDebug

Automated builds: GitHub Actions builds and publishes debug APKs through GitHub Releases.

Project Status

Version 0.2.0 — Experimental

Steady is under active development. Stabilization quality, processing performance and feature availability may vary across devices.

License

No open-source license has been specified. All rights reserved.
