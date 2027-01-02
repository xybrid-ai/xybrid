# Run the Unity API against the supplied DLLs in a fresh .NET output directory.
# The native SDK test on master consumes the same verified public GGUF.
param([Parameter(Mandatory)][string]$PluginDir)

$ErrorActionPreference = 'Stop'
$env:XYBRID_CI = '1'
$env:DOTNET_ROLL_FORWARD = 'Major'
$bundle = New-Item -ItemType Directory "$env:RUNNER_TEMP/phonon-31m-en"
$file = Join-Path $bundle 'Phonon-31m-en.gguf'
$url = 'https://huggingface.co/xybrid-ai/Phonon-31M-EN/resolve/6cee2abde9d77efa2453e053b3e212c8e1b7fd56/Phonon-31m-en.gguf'
curl.exe --fail --silent --show-error --location --retry 3 $url -o $file
if ($LASTEXITCODE -or (Get-FileHash $file -Algorithm SHA256).Hash -ne '749244c33060d81af3ea5b66bef627bf9fdd05d6f2a2c86dfcb943dc4b63e2e6') {
    throw 'Public Phonon 31M download or checksum failed'
}

@{
    model_id = 'phonon-31m-en'
    version = '1.0'
    execution_template = @{ type = 'ZzzPhonon'; model_file = 'Phonon-31m-en.gguf' }
    files = @('Phonon-31m-en.gguf')
    metadata = @{ task = 'text-to-speech' }
} | ConvertTo-Json | Set-Content "$bundle/model_metadata.json" -Encoding utf8NoBOM

$out = New-Item -ItemType Directory "$env:RUNNER_TEMP/unity-consumer"
dotnet build tools/unity-bolt-compile-check -c Release -f net8.0 -o $out
if ($LASTEXITCODE) { throw 'Unity C# build failed' }
Copy-Item "$PluginDir/xybrid_bolt.dll" $out
Copy-Item "$PluginDir/onnxruntime.dll" $out
dotnet "$out/UnityBoltCompileCheck.dll" --speech $bundle
if ($LASTEXITCODE) { throw 'Windows Unity synthesis failed' }
