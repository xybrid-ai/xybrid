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
$NoticeDest = Join-Path $InstallDir "$BinaryName.NOTICE"

Write-Host "==> Downloading xybrid $Version for $Platform..." -ForegroundColor Blue

# Download both files before replacing an existing installation. The release
# asset ends in .exe.NOTICE, but the installed sidecar is xybrid.NOTICE.
$Staging = Join-Path $InstallDir ([IO.Path]::GetRandomFileName())
New-Item -ItemType Directory -Path $Staging | Out-Null
$PreviousExe = Join-Path $Staging "previous.exe"
$PreviousNotice = Join-Path $Staging "previous.NOTICE"
$NoticeInstalled = $false
$KeepStaging = $false
try {
    $Exe = Join-Path $Staging "$BinaryName.exe"
    $Notice = Join-Path $Staging "$BinaryName.NOTICE"
    Invoke-WebRequest -Uri $Url -OutFile $Exe -UseBasicParsing
    Invoke-WebRequest -Uri "$Url.NOTICE" -OutFile $Notice -UseBasicParsing

    # Move the old pair aside on the same volume. If Windows blocks the
    # rename, fail before touching the notice.
    if ([IO.File]::Exists($Dest)) { [IO.File]::Move($Dest, $PreviousExe) }
    if ([IO.File]::Exists($NoticeDest)) { [IO.File]::Move($NoticeDest, $PreviousNotice) }
    [IO.File]::Move($Notice, $NoticeDest)
    $NoticeInstalled = $true
    [IO.File]::Move($Exe, $Dest)
} catch {
    $InstallError = $_.Exception.Message
    try {
        if ($NoticeInstalled) { [IO.File]::Delete($NoticeDest) }
        if ([IO.File]::Exists($PreviousNotice)) { [IO.File]::Move($PreviousNotice, $NoticeDest) }
        if ([IO.File]::Exists($PreviousExe)) { [IO.File]::Move($PreviousExe, $Dest) }
    } catch {
        $KeepStaging = $true
        Write-Warning "Could not restore the previous installation. Recover the backups from $Staging. $($_.Exception.Message)"
    }
    Write-Error "Could not install the CLI and its license notice. $InstallError`nTry: cargo install --git https://github.com/$Repo xybrid-cli"
    exit 1
} finally {
    # Windows can allow renaming a running executable but block its deletion.
    if (-not $KeepStaging) {
        Remove-Item -LiteralPath $Staging -Recurse -Force -ErrorAction SilentlyContinue
    }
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
