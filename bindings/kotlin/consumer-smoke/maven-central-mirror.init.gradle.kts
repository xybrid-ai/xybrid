// CI only: build-android.yml's emulator jobs pass this with --init-script, so
// this consumer resolves Maven Central's modules from Google's mirror of it.
// Central answers bursts of CI traffic with 429 Too Many Requests, and the
// retries in gradle.properties do not always outlast them: on 2026-12-12 two
// runs spent about half an hour retrying ':app:classpath' and failed. The
// committed settings stay a plain Maven consumer's, and bindings/kotlin's own
// build, which publishes the AAR, still gets no mirror (#855).
//
// Nothing pins these artifacts (no dependency verification), so the mirror is
// trusted as Central is. What it serves includes the Android and Kotlin Gradle
// plugins and the Kotlin compiler, which run in these jobs, and on master the
// jobs save the downloads to the Gradle cache every branch restores. Those
// jobs hold no secrets and an AAR without the private speech engine.
// bazel.yml's consumer smoke (its job has the BuildBuddy key in the
// environment) and test-zzz-android.yml (the engine's AAR) stay on Central.
//
// The mirror takes mavenCentral()'s place, so google() still serves AGP and
// AndroidX first. For a module's metadata (its POM or .module file), Gradle
// moves on to mavenCentral() after a 404 or 403 (a module the mirror has not
// synced) and after a 429 once the retries run out. Its jars and AARs then
// come only from the repository that served the metadata: once the mirror has
// served a POM, a 404, 429 or 5xx on that module's artifact fails the build,
// and a 5xx or timeout on metadata fails the module, as the same answers from
// Central would. Recheck on a Gradle wrapper bump: this relies on
// settingsEvaluated and on a RepositoryHandler being a list (Gradle 8.5).
val mirror = "https://maven-central.storage-download.googleapis.com/maven2/"
val central = "https://repo.maven.apache.org/maven2/"

settingsEvaluated {
    for (repositories in listOf(pluginManagement.repositories, dependencyResolutionManagement.repositories)) {
        val index = repositories.indexOfFirst { it is MavenArtifactRepository && it.url.toString() == central }
        check(index >= 0) { "maven-central-mirror.init.gradle.kts: no mavenCentral() in ${repositories.names}" }
        // maven {} appends; move the mirror to mavenCentral()'s place.
        val repository = repositories.maven {
            name = "MavenCentralMirror"
            url = uri(mirror)
        }
        repositories.remove(repository)
        repositories.add(index, repository)
    }
}
