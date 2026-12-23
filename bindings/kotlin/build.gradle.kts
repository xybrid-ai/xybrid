plugins {
    id("com.android.library")
    kotlin("android")
    id("com.vanniktech.maven.publish")
}

group = "ai.xybrid"
version = "0.24.0"

// Preview publications pass an exact, unique version without editing the
// committed version line above. The format matches the preview workflow:
// <workspace-version>-dev.<12-character commit sha>.<workflow run id>.
val previewVersion = providers.gradleProperty("xybridPreviewVersion").orNull
if (previewVersion != null) {
    val pattern = Regex("^[0-9]+\\.[0-9]+\\.[0-9]+-dev\\.[0-9a-f]{12}\\.[0-9]+$")
    if (!pattern.matches(previewVersion)) {
        throw GradleException(
            "xybridPreviewVersion must match <major>.<minor>.<patch>-dev.<12 lowercase hex commit>.<run-id>, got '$previewVersion'"
        )
    }
    version = previewVersion
}
val isPreview = previewVersion != null

android {
    namespace = "ai.xybrid"
    compileSdk = 34

    defaultConfig {
        // Android 10: the arm64 natives are built for API 29
        // (//bazel/toolchains/android). Keep bazel/AndroidManifest.xml in sync.
        minSdk = 29

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        consumerProguardFiles("consumer-rules.pro")

        ndk {
            abiFilters += setOf("armeabi-v7a", "arm64-v8a", "x86_64")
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
        sourceCompatibility = JavaVersion.VERSION_1_8
        targetCompatibility = JavaVersion.VERSION_1_8
    }

    kotlinOptions {
        jvmTarget = "1.8"
    }

    sourceSets {
        getByName("main") {
            jniLibs.srcDirs("libs")
        }
    }

}

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.7.3")
    implementation("net.java.dev.jna:jna:5.13.0@aar")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
}

// Local staging repository: `./gradlew publishAllPublicationsToStagingRepository`
// writes a standard Maven repository under build/maven-staging. Stable
// publications are signed when a signing key is present; previews are never
// signed. Release publication (tools/scripts/maven.py) uploads these bytes to
// the channel's immutable repository prefix.
publishing {
    repositories {
        maven {
            name = "staging"
            url = uri(layout.buildDirectory.dir("maven-staging"))
        }
    }
}

val cleanMavenStaging = tasks.register("cleanMavenStaging") {
    doLast {
        delete(layout.buildDirectory.dir("maven-staging"))
    }
}

tasks.matching { it.name.endsWith("ToStagingRepository") }.configureEach {
    dependsOn(cleanMavenStaging)
    mustRunAfter(cleanMavenStaging)
}

mavenPublishing {
    // Sign only when a GPG key is present (stable releases and any local
    // publish configured with signingInMemoryKey). Previews and local
    // publishToMavenLocal have no key configured and stay unsigned.
    val signingKey = providers.gradleProperty("signingInMemoryKey").orNull
    if (!isPreview && signingKey != null) {
        signAllPublications()
    }
    if (!isPreview && providers.gradleProperty("xybridRequireSigning").map { it.toBoolean() }.orElse(false).get() && signingKey == null) {
        throw GradleException("Stable publication requires signingInMemoryKey (and signingInMemoryKeyPassword when the key is protected)")
    }

    coordinates("ai.xybrid", "xybrid-kotlin", version.toString())

    pom {
        name.set("Xybrid Kotlin SDK")
        description.set("On-device ML inference for Android")
        url.set("https://github.com/xybrid-ai/xybrid")

        licenses {
            license {
                name.set("Apache-2.0")
                url.set("https://www.apache.org/licenses/LICENSE-2.0")
            }
        }
        scm {
            url.set("https://github.com/xybrid-ai/xybrid")
            connection.set("scm:git:git://github.com/xybrid-ai/xybrid.git")
            developerConnection.set("scm:git:ssh://git@github.com/xybrid-ai/xybrid.git")
        }
        developers {
            developer {
                id.set("xybrid-ai")
                name.set("Xybrid AI")
            }
        }
    }
}
