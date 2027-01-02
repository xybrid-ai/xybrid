using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static class NativeImportCheck
{
    private static void Synthesize(Xybrid.ModelLoader loader, bool checkParity = false)
    {
        using (loader)
        using (var model = loader.Load())
        using (var audio = new MemoryStream())
        {
            const string text = "Hello from the installed Xybrid package.";
            int packets = 0;
            var summary = model.RunTtsStreaming(Xybrid.Envelope.Text(text), packet =>
            {
                if (packet.SampleRate != 24000 || packet.Channels != 1 ||
                    packet.FirstSample != (ulong)audio.Length / 2 ||
                    packet.Pcm.Length == 0 || packet.Pcm.Length % 2 != 0)
                    throw new InvalidOperationException("Unexpected audio format or discontinuity.");
                packets++;
                audio.Write(packet.Pcm);
            });
            if (summary.Status != Xybrid.TtsStatus.Completed || summary.Samples != (ulong)audio.Length / 2)
                throw new InvalidOperationException(summary.Error ?? "Incomplete speech stream.");
            var streamed = audio.ToArray();
            CheckAudio(streamed);
            var batch = model.Run(Xybrid.Envelope.Text(text));
            batch.ThrowIfFailed();
            if (!batch.HasAudio || batch.SpeechStatus != Xybrid.TtsStatus.Completed)
                throw new InvalidOperationException("Incomplete batch synthesis.");
            var pcm = batch.AudioBytes;
            CheckAudio(pcm);
            if (checkParity && (packets < 2 || !streamed.AsSpan().SequenceEqual(pcm)))
                throw new InvalidOperationException("Expected multiple packets matching batch PCM.");
            Console.WriteLine($"Unity speech: {packets} contiguous packets.");
        }
    }

    private static void CheckAudio(byte[] pcm)
    {
        if (pcm.Length < 4800 || pcm.Length % 2 != 0)
            throw new InvalidOperationException("Expected at least 100 ms of 24 kHz PCM16.");
        int peak = 0;
        for (int i = 0; i < pcm.Length; i += 2)
        {
            int sample = (short)(pcm[i] | (pcm[i + 1] << 8));
            peak = Math.Max(peak, Math.Abs(sample));
        }
        if (peak <= 327) throw new InvalidOperationException("Speech is silent or below -40 dBFS.");
        Console.WriteLine($"Unity speech: {pcm.Length / 2} samples, peak {peak}");
    }

    private static int Main(string[] args)
    {
        // Windows passes the pinned public bundle. Linux also checks registry resolution.
        if ((args.Length == 1 || args.Length == 2) && args[0] == "--speech")
        {
            if (args.Length == 2)
                Synthesize(Xybrid.ModelLoader.FromDirectory(args[1]), checkParity: true);
            else
                Synthesize(Xybrid.ModelLoader.FromRegistry("phonon-31m-en"));
            var kitten = Environment.GetEnvironmentVariable("XYBRID_KITTEN_DIR");
            if (!string.IsNullOrEmpty(kitten))
            {
                using var metadata = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(kitten, "model_metadata.json")));
                if (metadata.RootElement.GetProperty("execution_template").GetProperty("type").GetString() != "ZzzEmbed")
                    throw new InvalidOperationException("XYBRID_KITTEN_DIR must hold a Kitten TTS 2 bundle.");
                Synthesize(Xybrid.ModelLoader.FromDirectory(kitten));
            }
            return 0;
        }

        if (args.Length != 1)
        {
            Console.Error.WriteLine("Usage: NativeImportCheck <expected native library> | --speech [phonon-directory]");
            return 2;
        }

        int imports = 0;
        int failures = 0;
        foreach (var type in typeof(XybridBolt.XybridBolt).Assembly.GetTypes())
        {
            foreach (var method in type.GetMethods(
                BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                var import = method.GetCustomAttribute<DllImportAttribute>();
                if (import == null)
                    continue;

                imports++;
                if (!string.Equals(import.Value, args[0], StringComparison.Ordinal))
                {
                    Console.Error.WriteLine(
                        $"{type.FullName}.{method.Name}: expected '{args[0]}', got '{import.Value}'");
                    failures++;
                }
            }
        }

        if (imports == 0)
        {
            Console.Error.WriteLine("No native imports were found; the binding sources must be compiled into this check.");
            return 1;
        }

        Console.WriteLine($"Checked {imports} native imports: {failures} failures (expected '{args[0]}').");
        return failures == 0 ? 0 : 1;
    }
}
