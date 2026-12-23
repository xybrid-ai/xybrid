import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// No Xybrid API key or trace endpoint is built into the app: a value compiled
// into BuildConfig ships inside the APK, to everyone who installs it. The app
// reads both at run time from its own private storage (see README, "Set your
// API key"). Builds that still pass the old build-time settings get a warning
// instead of a key in the APK. Nothing below reads the environment.
val localProperties = Properties().apply {
    val f = rootProject.file("local.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}
val ignoredBuildTimeSettings = buildList {
    for (key in listOf("xybrid.apiKey", "xybrid.tracesEndpoint")) {
        if (localProperties.containsKey(key)) add("$key in local.properties")
    }
    for (name in listOf("XYBRID_API_KEY", "XYBRID_TRACES_ENDPOINT")) {
        if (project.hasProperty(name)) add("-P$name")
    }
}
if (ignoredBuildTimeSettings.isNotEmpty()) {
    logger.warn(
        "Ignoring ${ignoredBuildTimeSettings.joinToString()}: the example no longer builds " +
            "a Xybrid API key into the APK. Set it in the app instead (examples/android/README.md)."
    )
}

android {
    namespace = "ai.xybrid.example"
    compileSdk = 34

    defaultConfig {
        applicationId = "ai.xybrid.example"
        minSdk = 29
        targetSdk = 34
        versionCode = 1
        versionName = "1.0.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        vectorDrawables {
            useSupportLibrary = true
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    kotlinOptions {
        jvmTarget = "11"
    }

    buildFeatures {
        compose = true
        // For BuildConfig.VERSION_NAME only. Never add a key or label here.
        buildConfig = true
    }

    composeOptions {
        // Bumped from 1.4.8 → 1.5.10 to match Kotlin 1.9.22 (the version
        // bolt-generated bindings require for the `enum entries` API).
        // Compose Compiler/Kotlin compatibility table:
        // https://developer.android.com/jetpack/androidx/releases/compose-kotlin
        kotlinCompilerExtensionVersion = "1.5.10"
    }

    packagingOptions {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

val xybridLocal = providers.gradleProperty("xybridLocal").orNull?.toBoolean() ?: false

dependencies {
    // Xybrid SDK: by default the signed release from the Xybrid Maven
    // repository; -PxybridLocal=true uses the local bindings/kotlin module.
    if (xybridLocal) {
        implementation(project(":xybrid"))
    } else {
        implementation("ai.xybrid:xybrid-kotlin:0.25.0")
    }

    // Kotlin coroutines
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.7.3")

    // AndroidX Core
    implementation("androidx.core:core-ktx:1.10.1")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.6.1")
    implementation("androidx.activity:activity-compose:1.7.2")

    // Compose BOM (Bill of Materials) for consistent versioning
    implementation(platform("androidx.compose:compose-bom:2023.06.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")

    // Testing
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
    androidTestImplementation(platform("androidx.compose:compose-bom:2023.06.01"))
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    debugImplementation("androidx.compose.ui:ui-tooling")
    debugImplementation("androidx.compose.ui:ui-test-manifest")
}
