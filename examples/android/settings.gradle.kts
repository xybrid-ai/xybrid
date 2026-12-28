pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

val xybridLocal = providers.gradleProperty("xybridLocal").orNull?.toBoolean() ?: false

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "XybridExample"

// Include the app module
include(":app")

// With -PxybridLocal=true, build the Kotlin SDK from this working tree as a
// local project module instead of resolving the one on Maven Central.
if (xybridLocal) {
    include(":xybrid")
    project(":xybrid").projectDir = file("../../bindings/kotlin")
}
