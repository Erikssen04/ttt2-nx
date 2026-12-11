<#
.SYNOPSIS
    ttt2-nx local builder (Windows).
.DESCRIPTION
    Builds ttt2-nx.nro, the shader cache and the H.265 movies from YOUR OWN extracted copy of Tekken Tag
    Tournament 2 Wii U Edition, and puts everything in a folder ready to copy to the root of the Switch's
    microSD card. Nothing derived from the game is downloaded or shipped: it is all made here, from your files.
    Keep this file pure ASCII (PowerShell 5.1 reads BOM-less scripts in ANSI).
.EXAMPLE
    .\builder\build.ps1 -GameDir "D:\WiiU\TTT2"
#>
param(
    [string]$GameDir = "",
    [string]$OutDir = "",
    [string]$WorkDir = "",
    [string]$Icon = "",
    [ValidateSet("auto", "host", "docker", "skip")][string]$Videos = "auto",
    [ValidateSet("copy", "link", "skip")][string]$GameCopy = "copy",
    [int]$Jobs = 0,
    [switch]$InstallTools,
    [switch]$Clean,
    [switch]$DeleteCache,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"
$TOOLS_IMAGE = "ttt2-nx-tools:1"
$DEVKIT_IMAGE = "ttt2-nx-devkit:1"
$EXPECTED_RPX_SHA256 = "fc0270465d384386f67804e48716e30bfbe85a5a1004e3a6bfe3ac75f9de5019"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "build\sd" }
if (-not $WorkDir) {
    $LocalApp = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { [System.IO.Path]::GetTempPath() }
    $WorkDir = Join-Path $LocalApp "ttt2-nx-builder"
}
$DockerBin = Join-Path $env:ProgramFiles "Docker\Docker\resources\bin"
if (Test-Path $DockerBin) { $env:PATH = "$DockerBin;$env:PATH" }

function Fail([string]$msg) {
    Write-Host "ERROR: $msg"
    exit 1
}

# Runs a native command with stderr not turned into PowerShell errors; returns its exit code.
function Invoke-Native([scriptblock]$cmd) {
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $cmd 2>&1 | ForEach-Object { Write-Host $_ } } finally { $ErrorActionPreference = $prev }
    return $LASTEXITCODE
}

function Test-Quiet([string[]]$argv) {
    # docker called directly: "cmd" may be another program on this PATH (devkitPro's MSYS2 ships one)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $argv[0] $argv[1..($argv.Count - 1)] *> $null } catch {}
    $ok = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $prev
    return $ok
}

Write-Host "ttt2-nx builder - unofficial fan project; needs your own copy of the game."
Write-Host ""

# ---------------------------------------------------------------------------------------------------------------
# -DeleteCache: wipe the build cache and stop (no game, no Docker). Asks first unless -Yes.
# Keeps the GUI's own files in the same folder (its settings, last log and task runner).
# ---------------------------------------------------------------------------------------------------------------
if ($DeleteCache) {
    $full = [System.IO.Path]::GetFullPath($WorkDir).TrimEnd('\')
    $home1 = if ($env:USERPROFILE) { $env:USERPROFILE.TrimEnd('\') } else { "" }
    if (-not [System.IO.Path]::GetFileName($full) -or [System.IO.Path]::GetPathRoot($full).TrimEnd('\') -eq $full -or $full -eq $home1 -or $full -eq $RepoRoot.TrimEnd('\')) {
        Fail "refusing to delete '$full': it is not a build cache folder. Use -WorkDir with a folder made for the cache."
    }
    if (-not (Test-Path -LiteralPath $full -PathType Container)) { Write-Host "There is no build cache at $full. Nothing to delete."; exit 0 }
    $keep = @("gui-settings.json", "gui-last-run.log", "run_task.ps1")
    $items = @(Get-ChildItem -LiteralPath $full -Force | Where-Object { $keep -notcontains $_.Name })
    if ($items.Count -eq 0) { Write-Host "The build cache at $full is already empty."; exit 0 }
    Write-Host "Measuring the build cache ($full)..."
    $bytes = 0
    foreach ($it in $items) {
        if ($it.PSIsContainer) { $bytes += (Get-ChildItem -LiteralPath $it.FullName -Recurse -Force -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum }
        else { $bytes += $it.Length }
    }
    $gb = [math]::Round($bytes / 1GB, 1)
    Write-Host ""
    Write-Host "WARNING: this deletes the build cache: $full ($gb GB)."
    Write-Host "  The next build starts from scratch (compiled code, shaders and converted movies): 1-2 hours or more."
    Write-Host "  Not deleted: your game files, the output folder, the SD card and the Docker images (docker rmi ttt2-nx-tools:1 ttt2-nx-devkit:1)."
    if (-not $Yes) {
        $ans = ""
        try { $ans = Read-Host "Type YES to delete it" } catch {}
        if ($ans -cne "YES") { Write-Host "Cancelled. Nothing was deleted."; exit 1 }
    }
    Write-Host "Deleting..."
    $failed = 0
    foreach ($it in $items) {
        try { Remove-Item -LiteralPath $it.FullName -Recurse -Force -ErrorAction Stop }
        catch { $failed++; Write-Host "  could not delete $($it.Name): $($_.Exception.Message)" }
    }
    if ($failed -gt 0) { Fail "$failed item(s) could not be deleted (is a build or Docker still using them?). Close them and try again." }
    Write-Host "Build cache deleted ($gb GB freed)."
    exit 0
}
if (-not $GameDir) { Fail "-GameDir is required (the extracted game folder). To only wipe the build cache, use -DeleteCache." }

# ---------------------------------------------------------------------------------------------------------------
# 1. The game files
# ---------------------------------------------------------------------------------------------------------------
if (-not (Test-Path -LiteralPath $GameDir -PathType Container)) { Fail "game folder not found: $GameDir" }
$GamePath = (Resolve-Path -LiteralPath $GameDir).Path
$RpxPath = Join-Path $GamePath "code\Tekken.rpx"
if (-not (Test-Path -LiteralPath $RpxPath -PathType Leaf)) {
    Fail "no code\Tekken.rpx in '$GamePath'. Choose the extracted game folder (the one with code\, content\ and meta\)."
}
foreach ($rel in @("meta\meta.xml", "content\hdd\data002.bin", "content\hdd\data002.ofs", "content\hdd\data003.bin", "content\hdd\data003.ofs")) {
    if (-not (Test-Path -LiteralPath (Join-Path $GamePath $rel) -PathType Leaf)) { Fail "$rel is missing in '$GamePath' (incomplete extraction?)" }
}
Write-Host "[1/6] Checking code\Tekken.rpx..."
$sha = (Get-FileHash -LiteralPath $RpxPath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($sha -ne $EXPECTED_RPX_SHA256) {
    Fail "Tekken.rpx SHA-256 is $sha. Only Tekken Tag Tournament 2 Wii U Edition (EUR, title 000500001010F800, update v16) is supported: $EXPECTED_RPX_SHA256"
}
Write-Host "  SHA-256 OK"

# ---------------------------------------------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------------------------------------------
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Fail "Docker Desktop is not installed. Install it (https://www.docker.com/products/docker-desktop/), or use 'ttt2-nx Builder.bat', which can install it for you."
}
if (-not (Test-Quiet @("docker", "info"))) {
    $dd = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"
    if (Test-Path -LiteralPath $dd) {
        Write-Host "Starting Docker Desktop..."
        Start-Process -FilePath $dd
        for ($i = 0; $i -lt 60 -and -not (Test-Quiet @("docker", "info")); $i++) { Start-Sleep -Seconds 2 }
    }
    if (-not (Test-Quiet @("docker", "info"))) { Fail "Docker Desktop is not running. Start it, wait until it says 'Engine running', and run this again." }
}

# ---------------------------------------------------------------------------------------------------------------
# Folders and free space
# ---------------------------------------------------------------------------------------------------------------
if ($Clean -and (Test-Path -LiteralPath $WorkDir)) {
    Write-Host "Cleaning the build cache ($WorkDir)..."
    Remove-Item -LiteralPath $WorkDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$WorkDir = (Resolve-Path -LiteralPath $WorkDir).Path
$OutDir = (Resolve-Path -LiteralPath $OutDir).Path
$SdDir = Join-Path $OutDir "switch\ttt2-nx"
New-Item -ItemType Directory -Force -Path $SdDir | Out-Null

function Get-FreeGB([string]$path) {
    $root = [System.IO.Path]::GetPathRoot($path)
    try { return [math]::Floor((New-Object System.IO.DriveInfo($root)).AvailableFreeSpace / 1GB) } catch { return 9999 }
}
if ((Get-FreeGB $WorkDir) -lt 12) { Write-Host "WARNING: less than 12 GB free for the build cache ($WorkDir)." }
if ($GameCopy -eq "copy" -and (Get-FreeGB $OutDir) -lt 10) { Write-Host "WARNING: less than 10 GB free in $OutDir for the game files." }

$envArgs = @()
if ($Jobs -gt 0) { $envArgs = @("-e", "TTT2_JOBS=$Jobs") }
$SrcV = "${RepoRoot}:/src:ro"
$GameV = "${GamePath}:/game:ro"
$WorkV = "${WorkDir}:/work"

function Ensure-Image([string]$tag, [string]$file) {
    # "docker image ls -q": "docker image inspect name:tag" misses locally built images on some Docker 28 setups
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $id = & docker image ls -q $tag 2>$null
    $ErrorActionPreference = $prev
    if (-not $id) {
        Write-Host "  Preparing the Docker image $tag (first run only; downloads ~1-2 GB)..."
        $code = Invoke-Native { docker build -q -t $tag -f (Join-Path $PSScriptRoot "docker\$file") (Join-Path $PSScriptRoot "docker") }
        if ($code -ne 0) { Fail "could not prepare the Docker image $tag (exit $code)." }
    }
}

function Run-Inner([string]$image, [string]$script) {
    $code = Invoke-Native {
        docker run --rm @envArgs -v $SrcV -v $GameV -v $WorkV -w /work $image `
            sh -c "tr -d '\r' < /src/builder/inner/$script > /tmp/step && exec bash /tmp/step"
    }
    if ($code -ne 0) { Fail "step $script failed (exit $code). See the messages above." }
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()
Ensure-Image $TOOLS_IMAGE "tools.Dockerfile"
Ensure-Image $DEVKIT_IMAGE "devkit.Dockerfile"

# Icon (optional): any .jpg/.png made into the 256x256 JPEG the .nro wants
$iconJpg = Join-Path $WorkDir "icon.jpg"
$iconIn = Join-Path $WorkDir "icon.in"
Remove-Item -LiteralPath $iconJpg, $iconIn -Force -ErrorAction SilentlyContinue
if ($Icon) {
    if (-not (Test-Path -LiteralPath $Icon -PathType Leaf)) { Fail "icon not found: $Icon" }
    Copy-Item -LiteralPath $Icon -Destination $iconIn -Force
    $code = Invoke-Native { docker run --rm -v $WorkV $TOOLS_IMAGE ffmpeg -v error -y -i /work/icon.in -vf "scale=256:256:force_original_aspect_ratio=increase,crop=256:256" -q:v 2 /work/icon.jpg }
    Remove-Item -LiteralPath $iconIn -Force -ErrorAction SilentlyContinue
    if ($code -ne 0) { Fail "could not read the icon (use a .jpg or .png)." }
    Write-Host "  Icon: $(Split-Path -Leaf $Icon) (256x256)"
}

# ---------------------------------------------------------------------------------------------------------------
# 2-4. Code, .nro and shaders (Docker)
# ---------------------------------------------------------------------------------------------------------------
Run-Inner $TOOLS_IMAGE "gen.sh"
Run-Inner $DEVKIT_IMAGE "nro.sh"
Run-Inner $DEVKIT_IMAGE "shaders.sh"

# ---------------------------------------------------------------------------------------------------------------
# 5. Movies: USM (MPEG-1) -> dataNNN.hevc (H.265, decoded by the Switch's NVDEC)
# ---------------------------------------------------------------------------------------------------------------
$HevcDir = Join-Path $WorkDir "hevc"
New-Item -ItemType Directory -Force -Path $HevcDir | Out-Null

function Update-PathFromRegistry {
    $m = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $u = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:PATH = "$m;$u"
    if (Test-Path $DockerBin) { $env:PATH = "$DockerBin;$env:PATH" }
}

# A Python 3.8+ that really runs (the Microsoft Store "python.exe" alias does not).
function Find-Python {
    foreach ($c in @(@("py", "-3"), @("python"), @("python3"))) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
        $args1 = @()
        if ($c.Count -gt 1) { $args1 = $c[1..($c.Count - 1)] }
        $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        $null = & $c[0] @args1 -c "import sys; sys.exit(sys.version_info < (3, 8))" 2>$null
        $ok = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $prev
        if ($ok) { return , $c }
    }
    return $null
}

function Find-FFmpeg {
    $c = Get-Command ffmpeg -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    $pk = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path -LiteralPath $pk) {
        $f = Get-ChildItem -LiteralPath $pk -Directory -Filter "Gyan.FFmpeg*" -ErrorAction SilentlyContinue |
            ForEach-Object { Get-ChildItem -LiteralPath $_.FullName -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue } |
            Select-Object -First 1
        if ($f) { return $f.FullName }
    }
    return $null
}

function Test-NvidiaGpu {
    try {
        $g = Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop | Where-Object { $_.Name -match "NVIDIA" }
        return [bool]$g
    } catch { return $false }
}

$mode = $Videos
$python = $null
$ffmpeg = $null
if ($mode -eq "auto" -or $mode -eq "host") {
    $python = Find-Python
    $ffmpeg = Find-FFmpeg
    $nvidia = Test-NvidiaGpu
    if ($mode -eq "auto") {
        # NVENC (NVIDIA GPU) is many times faster than libx265 on the CPU: worth installing Python and FFmpeg.
        if ($python -and $ffmpeg) { $mode = "host" }
        elseif ($nvidia -and $InstallTools) { $mode = "host" }
        else { $mode = "docker" }
        if ($nvidia) { Write-Host "  NVIDIA GPU found: the movies can be encoded with NVENC." }
    }
    if ($mode -eq "host" -and (-not $python -or -not $ffmpeg)) {
        if (-not $InstallTools) { Fail "-Videos host needs Python 3 and FFmpeg (add -InstallTools to install them with winget)." }
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { Fail "winget is not available to install Python/FFmpeg. Install them by hand, or use -Videos docker." }
        if (-not $python) {
            Write-Host "  Installing Python 3 with winget..."
            $null = Invoke-Native { winget install -e --id Python.Python.3.12 --scope user --silent --accept-source-agreements --accept-package-agreements }
        }
        if (-not $ffmpeg) {
            Write-Host "  Installing FFmpeg with winget (Gyan.FFmpeg)..."
            $null = Invoke-Native { winget install -e --id Gyan.FFmpeg --silent --accept-source-agreements --accept-package-agreements }
        }
        Update-PathFromRegistry
        $python = Find-Python
        $ffmpeg = Find-FFmpeg
        if (-not $python) {
            $p = Get-ChildItem -LiteralPath (Join-Path $env:LOCALAPPDATA "Programs\Python") -Recurse -Filter python.exe -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($p) { $python = @($p.FullName) }
        }
        if (-not $python -or -not $ffmpeg) { Fail "Python or FFmpeg is still missing after winget. Restart the builder, or use -Videos docker." }
    }
}

switch ($mode) {
    "skip" {
        Write-Host "[5/6] Movies: skipped (the original MPEG-1 movies are used; converted ones stay in the cache)"
    }
    "host" {
        Write-Host "[5/6] Converting the movies to H.265 with FFmpeg on this PC (NVENC if the GPU allows it, else libx265)..."
        $pyArgs = @()
        if ($python.Count -gt 1) { $pyArgs = $python[1..($python.Count - 1)] }
        $script = Join-Path $RepoRoot "nx\tools\video\build_pc_videos.py"
        $code = Invoke-Native { & $python[0] @pyArgs -I $script $GamePath $HevcDir --encoder auto --ffmpeg $ffmpeg }
        if ($code -ne 0) { Fail "the movie conversion failed (exit $code)." }
    }
    "docker" {
        Write-Host "[5/6] Converting the movies to H.265 in Docker (libx265 on the CPU; this is the long step: 1-3 hours)..."
        $code = Invoke-Native { docker run --rm -v $SrcV -v $GameV -v $WorkV $TOOLS_IMAGE python3 -I /src/nx/tools/video/build_pc_videos.py /game /work/hevc --encoder libx265 --ffmpeg ffmpeg }
        if ($code -ne 0) { Fail "the movie conversion failed (exit $code)." }
    }
}

# ---------------------------------------------------------------------------------------------------------------
# 6. The SD card folder
# ---------------------------------------------------------------------------------------------------------------
Write-Host "[6/6] Putting the SD card folder together ($SdDir)..."
Copy-Item -LiteralPath (Join-Path $WorkDir "build-nro\ttt2-nx.nro") -Destination (Join-Path $SdDir "ttt2-nx.nro") -Force
Copy-Item -LiteralPath (Join-Path $WorkDir "shaders\shaders.dkc") -Destination (Join-Path $SdDir "shaders.dkc") -Force
Copy-Item -LiteralPath (Join-Path $WorkDir "shaders\shadercache.bin") -Destination (Join-Path $SdDir "shadercache.bin") -Force
# settings.ini: the .nro writes its defaults on the first start (and never overwrites yours)
New-Item -ItemType Directory -Force -Path (Join-Path $SdDir "logs") | Out-Null

# Copy or hard-link, skipped when already there with the same size.
function Place-File([string]$src, [string]$dst) {
    if (Test-Path -LiteralPath $dst -PathType Leaf) {
        if ((Get-Item -LiteralPath $dst).Length -eq (Get-Item -LiteralPath $src).Length) { return }
        Remove-Item -LiteralPath $dst -Force
    }
    $dir = Split-Path -Parent $dst
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    if ($GameCopy -eq "link") {
        try { New-Item -ItemType HardLink -Path $dst -Target $src -ErrorAction Stop | Out-Null; return } catch {}
    }
    Copy-Item -LiteralPath $src -Destination $dst -Force
}

$hddOut = Join-Path $SdDir "game\content\hdd"
$hevcNames = @{}
foreach ($h in (Get-ChildItem -LiteralPath $HevcDir -Filter "*.hevc" -File -ErrorAction SilentlyContinue)) {
    if ($mode -eq "skip") { break }
    Place-File $h.FullName (Join-Path $hddOut $h.Name)
    Remove-Item -LiteralPath (Join-Path $hddOut ($h.BaseName + ".bin")) -Force -ErrorAction SilentlyContinue # the .hevc stands in for it
    $hevcNames[$h.BaseName] = $true
}
if ($mode -eq "skip") { Remove-Item -Path (Join-Path $hddOut "*.hevc") -Force -ErrorAction SilentlyContinue }
Write-Host "  Movies: $($hevcNames.Count) dataNNN.hevc"

if ($GameCopy -ne "skip") {
    Write-Host "  Game files ($GameCopy; only new or changed files; ~9 GB the first time)..."
    $n = 0
    foreach ($top in @("code", "content", "meta")) {
        $base = Join-Path $GamePath $top
        foreach ($f in (Get-ChildItem -LiteralPath $base -Recurse -File)) {
            $rel = $f.FullName.Substring($GamePath.Length).TrimStart('\')
            if ($rel -match '^content\\hdd\\(data\d+)\.bin$' -and $hevcNames.ContainsKey($matches[1])) { continue }
            Place-File $f.FullName (Join-Path (Join-Path $SdDir "game") $rel)
            $n++
            if ($n % 20 -eq 0) { Write-Host "    $n files..." }
        }
    }
    Write-Host "    $n files in place"
}

$sw.Stop()
$min = [math]::Floor($sw.Elapsed.TotalMinutes)
Write-Host ""
Write-Host "Done in $min min $($sw.Elapsed.Seconds) s."
Write-Host "SD card folder: $SdDir"
Write-Host "Copy the 'switch' folder in $OutDir to the root of your microSD card (sdmc:/switch/ttt2-nx/)."
if ($GameCopy -eq "skip") {
    Write-Host "You chose not to copy the game: put your game's code\, content\ and meta\ in sdmc:/switch/ttt2-nx/game/,"
    Write-Host "leaving out every content\hdd\dataNNN.bin that has a dataNNN.hevc (see builder\README.md)."
}
exit 0
