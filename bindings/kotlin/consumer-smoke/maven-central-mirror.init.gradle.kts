// CI only: build-android.yml's emulator jobs pass this with --init-script, so
// this consumer resolves Maven Central's modules from Google's mirror of it.
// Central answers bursts of CI traffic with 429 Too Many Requests, and the
// retries in gradle.properties do not always outlast them: on 2026-12-12 two
// runs spent about half an hour retrying ':app:classpath' and failed. The
// committed settings stay a plain Maven consumer's, and bindings/kotlin's own
// build, which publishes the AAR, still gets no mirror (#855): nothing pins
// these artifacts, so the mirror is trusted with what this test app resolves,
// and only that.
//
// The mirror takes mavenCentral()'s place, so google() still serves AGP and
// AndroidX first. Gradle moves on to the next repository after a 404 (a module
// the mirror has not synced yet) and after a 429 once the retries run out, so
// mavenCentral() still serves what the mirror lacks or throttles. A 5xx or a
// timeout that outlasts the retries fails the module without asking Central,
// as Central's own 5xx would. Recheck on a Gradle wrapper bump: this relies on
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
