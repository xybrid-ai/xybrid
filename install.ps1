# Xybrid CLI installer for Windows
# Usage: irm https://raw.githubusercontent.com/xybrid-ai/xybrid/master/install.ps1 | iex
$ErrorActionPreference = "Stop"

$Repo = "xybrid-ai/xybrid"
$BinaryName = "xybrid"

# --- Detect architecture ---

$Arch = [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture
switch ($Arch) {
    "X64"   { $Platform = "windows-x86_64" }
    default { Write-Error "Unsupported architecture: $Arch. Install from source: cargo install --git https://github.com/$Repo xybrid-cli"; exit 1 }
}

# --- Get latest version ---

Write-Host "==> Xybrid CLI installer" -ForegroundColor Blue
Write-Host ""

# Can't use /releases/latest — it may return cargokit precompiled_* releases.
# Instead, find the first release whose tag starts with "v".
$Releases = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases" -Headers @{ "User-Agent" = "xybrid-installer" }
$Version = ($Releases | Where-Object { $_.tag_name -match "^v" } | Select-Object -First 1).tag_name

if (-not $Version) {
    Write-Error "Could not determine latest version. Check https://github.com/$Repo/releases"
    exit 1
}

# --- Download ---

$Artifact = "$BinaryName-$Version-$Platform.exe"
$Url = "https://github.com/$Repo/releases/download/$Version/$Artifact"

$InstallDir = "$env:USERPROFILE\.xybrid\bin"
if (-not (Test-Path $InstallDir)) {
    New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
}

$Dest = Join-Path $InstallDir "$BinaryName.exe"

Write-Host "==> Downloading xybrid $Version for $Platform..." -ForegroundColor Blue

# Installed name and release asset of each file. ONNX models need ONNX Runtime
# beside the executable.
$Files = [ordered]@{
    "$BinaryName.exe"    = $Url
    "$BinaryName.NOTICE" = "$Url.NOTICE"
    "onnxruntime.dll"    = $Url -replace '\.exe$', '.onnxruntime.dll'
}

# Download every file before replacing an existing installation.
$Staging = Join-Path $InstallDir ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $Staging | Out-Null
$Previous = @()
$Installed = @()
$KeepStaging = $false
try {
    foreach ($Name in $Files.Keys) {
        Invoke-WebRequest -Uri $Files[$Name] -OutFile (Join-Path $Staging $Name) -UseBasicParsing
    }

    # Move the old files aside on the same volume, the executable first. If
    # Windows blocks its rename, nothing else has changed.
    foreach ($Name in $Files.Keys) {
        $Path = Join-Path $InstallDir $Name
        if ([IO.File]::Exists($Path)) {
            [IO.File]::Move($Path, (Join-Path $Staging "previous-$Name"))
            $Previous += $Name
        }
    }
    foreach ($Name in $Files.Keys) {
        [IO.File]::Move((Join-Path $Staging $Name), (Join-Path $InstallDir $Name))
        $Installed += $Name
    }
} catch {
    $InstallError = $_.Exception.Message
    try {
        foreach ($Name in $Installed) { [IO.File]::Delete((Join-Path $InstallDir $Name)) }
        foreach ($Name in $Previous) {
            [IO.File]::Move((Join-Path $Staging "previous-$Name"), (Join-Path $InstallDir $Name))
        }
    } catch {
        $KeepStaging = $true
        Write-Warning "Could not restore the previous installation. Recover the backups from $Staging. $($_.Exception.Message)"
    }
    Write-Error "Could not install the CLI and the files it needs. $InstallError`nTry: cargo install --git https://github.com/$Repo xybrid-cli"
    exit 1
} finally {
    # Windows can allow renaming a running executable but block its deletion.
    if (-not $KeepStaging) {
        Remove-Item -LiteralPath $Staging -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# ONNX Runtime needs the Visual C++ runtime 14.40 or newer and crashes with an
# older one. The CLI itself does not need it.
$System = if ([Environment]::Is64BitProcess) { "System32" } else { "Sysnative" }
if ((Get-Item "$env:SystemRoot\$System\msvcp140_1.dll" -ErrorAction SilentlyContinue).VersionInfo.FileMinorPart -lt 40) {
    Write-Warning "ONNX models such as kokoro-82m also need the latest Microsoft Visual C++ Redistributable: https://aka.ms/vs/17/release/vc_redist.x64.exe"
}

# --- Add to PATH ---

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath -notlike "*$InstallDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$InstallDir;$UserPath", "User")
    Write-Host ""
    Write-Host "==> Added $InstallDir to your PATH." -ForegroundColor Blue
    Write-Host "    Restart your terminal for PATH changes to take effect." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "==> Installed xybrid $Version to $Dest" -ForegroundColor Blue
Write-Host ""
Write-Host "  Get started:"
Write-Host "    xybrid --help"
Write-Host "    xybrid models list"
Write-Host '    xybrid run --model kokoro-82m --input-text "Hello world" -o output.wav'
Write-Host ""
Write-Host "  To connect a project to the Xybrid console (optional, no sign-up), run in its directory:"
Write-Host "    xybrid connect --write-env .env"
Write-Host ""
