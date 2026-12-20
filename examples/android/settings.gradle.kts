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
        if (!xybridLocal) {
            maven {
                url = uri("https://maven.xybrid.dev/releases")
                content { includeGroup("ai.xybrid") }
            }
        }
    }
}

rootProject.name = "XybridExample"

// Include the app module
include(":app")

// With -PxybridLocal=true, build the Kotlin SDK from this working tree as a
// local project module instead of resolving the published Maven artifact.
if (xybridLocal) {
    include(":xybrid")
    project(":xybrid").projectDir = file("../../bindings/kotlin")
}
