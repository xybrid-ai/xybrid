// Xybrid SDK - Editor Native Library Build Hook
// Ensures the active build target's native libraries are downloaded and
// verified before a player build, so a project that installed the managed-only
// package via OpenUPM/UPM never ships without its natives.

using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.Build;

namespace Xybrid.Editor
{
    /// <summary>
    /// Build preprocessor that resolves the Xybrid natives for the target
    /// platform before the player build proceeds. Fails the build with an
    /// actionable message if they can't be installed (e.g. offline), rather than
    /// producing a player that crashes on the first P/Invoke.
    /// </summary>
    internal sealed class NativeLibraryBuildHook : BuildPlayerProcessor
    {
        public override void PrepareForBuild(BuildPlayerContext context)
        {
            var target = context.BuildPlayerOptions.target;
            var platform = NativeLibraryResolver.PlatformForBuildTarget(target);
            if (platform == null)
            {
                // Not a platform we ship natives for — nothing to do.
                return;
            }

            if (target == BuildTarget.Android)
                CheckAndroidVersion((int)PlayerSettings.Android.minSdkVersion);

            var version = NativeLibraryResolver.ResolveVersion();
            if (version == null)
            {
                throw new BuildFailedException(
                    "[Xybrid] Could not determine the package version, so native " +
                    "libraries can't be resolved for the build.");
            }

            // No modal progress bar during batch/CI builds (-batchmode).
            var ok = NativeLibraryResolver.EnsurePlatform(
                platform, version, out var speech, interactive: !UnityEngine.Application.isBatchMode,
                force: false, throwOnError: true);
            if (!ok)
            {
                throw new BuildFailedException(
                    $"[Xybrid] Native libraries for '{platform}' (v{version}) are not " +
                    "available; the build would ship without them.");
            }

            if (target == BuildTarget.iOS)
            {
                EnsureIosFrameworkDependencies("Assets/Xybrid/Plugins/iOS/libxybrid_bolt.a");
            }

            AddNativeNotices("Assets/Xybrid/Plugins", platform, speech, context.AddAdditionalPathToStreamingAssets);
        }

        internal static void CheckAndroidVersion(int minimum)
        {
            if (minimum < 29)
                throw new BuildFailedException(
                    "[Xybrid] Set Android Minimum API Level to Android 10 (API 29) or later. " +
                    "The arm64 speech engine requires native thread-local storage.");
        }

        // Include only this target's terms, without changing the project's
        // StreamingAssets or copying Unity's .meta files.
        internal static void AddNativeNotices(string plugins, string platform, bool speech,
            System.Action<string, string> add)
        {
            var directory = platform switch
            {
                "android" => "Android",
                "ios" => "iOS",
                "macos" => "macOS",
                "linux" => "Linux",
                "windows" => "Windows",
                _ => null
            };
            if (directory == null) return;
            var root = Path.Combine(plugins, directory, "Notices");
            var files = new List<string>();
            var zzz = Path.Combine(root, "zzz");
            // A locally staged library may have a version-only marker.
            // Always copy its notices if present.
            if (platform != "windows" && (speech || Directory.Exists(zzz)))
            {
                files.Add(Path.Combine(zzz, "RUNTIME_TERMS.md"));
                files.Add(Path.Combine(zzz, "THIRD_PARTY_NOTICES.md"));
                var licenses = Path.Combine(zzz, "LICENSES");
                if (Directory.Exists(licenses)) files.AddRange(Directory.GetFiles(licenses, "*.txt"));
                // Check the speech inventory before adding any other licenses.
                if (files.Count != 14 || !files.TrueForAll(path => File.Exists(path) && new FileInfo(path).Length > 0))
                    throw new BuildFailedException(
                        "[Xybrid] Incomplete speech notices. Download the target again from Xybrid > Native Libraries.");
            }

            // Older and locally staged libraries may lack this directory.
            var ort = Path.Combine(root, "onnxruntime");
            if (Directory.Exists(ort))
            {
                foreach (var name in new[] { "LICENSE", "ThirdPartyNotices.txt" })
                {
                    var path = Path.Combine(ort, name);
                    if (!File.Exists(path) || new FileInfo(path).Length == 0)
                        throw new BuildFailedException(
                            "[Xybrid] Incomplete ONNX Runtime notices. Download the target again from Xybrid > Native Libraries.");
                    files.Add(path);
                }
            }
            foreach (var path in files)
            {
                var relative = path.Substring(root.Length + 1).Replace('\\', '/');
                add(path, "Xybrid/Notices/" + relative);
            }
        }

        /// <summary>Adds the archive's required frameworks before Unity collects plugins.</summary>
        internal static bool EnsureIosFrameworkDependencies(string assetPath)
        {
            var importer = AssetImporter.GetAtPath(assetPath) as PluginImporter;
            if (importer == null)
            {
                throw new BuildFailedException(
                    $"[Xybrid] Could not import the iOS native archive at '{assetPath}'. " +
                    "Download the iOS natives again from Xybrid > Native Libraries.");
            }

            // v0.14.0 bundles have no framework dependencies. Apply this even
            // when the resolver's version marker says they are already current.
            var existing = importer.GetPlatformData(BuildTarget.iOS, "FrameworkDependencies") ?? "";
            var frameworks = new List<string>();
            foreach (var framework in existing.Split(';'))
            {
                var name = framework.Trim();
                if (name.Length != 0) frameworks.Add(name);
            }
            if (frameworks.Contains("Accelerate")) return false;

            // ggml uses Accelerate's vDSP symbols. Unity places these declared
            // system frameworks on the UnityFramework target, not the launcher.
            frameworks.Add("Accelerate");
            importer.SetPlatformData(BuildTarget.iOS, "FrameworkDependencies", string.Join(";", frameworks));
            importer.SaveAndReimport();
            return true;
        }
    }
}
