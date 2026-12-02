plugins {
    id("com.android.application")
    kotlin("android")
}

android {
    namespace = "ai.xybrid.smoke"
    compileSdk = 34

    defaultConfig {
        applicationId = "ai.xybrid.smoke"
        minSdk = 29
        targetSdk = 34
        versionCode = 1
        versionName = "0.0.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        // Shrunk with R8, as a release app usually is, so the AAR's keep rules
        // (its proguard.txt) are what keeps the names libxybrid_bolt.so
        // resolves through JNI. build-android.yml's dlopen gate assembles it
        // and checks the APK with tools/scripts/verify_android_r8.py. The
        // instrumented tests keep running against the unshrunk debug build.
        release {
            isMinifyEnabled = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // The Bazel-built AAR, copied here by the smoke step (gitignored).
    implementation(files("libs/xybrid-kotlin.aar"))
    // The AAR's transitive runtime dep. A Maven consumer gets this from the
    // POM; a local-file AAR carries no metadata, so declare it explicitly.
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.7.3")
    // Match the binding's existing Android test framework/version.
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test:runner:1.5.2")
}
