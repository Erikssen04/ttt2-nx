# ttt2-nx Builder (Windows PowerShell 5.1 WinForms GUI), launched by "ttt2-nx Builder.bat" in the repository root.
# It runs builder\build.ps1 in the background and shows its log. Keep this file pure ASCII.

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$DOCKER_URL = "https://desktop.docker.com/win/main/amd64/Docker%20Desktop%20Installer.exe"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$LocalApp = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { [System.IO.Path]::GetTempPath() }
$WorkDir = Join-Path $LocalApp "ttt2-nx-builder"
New-Item -ItemType Directory -Force -Path $WorkDir | Out-Null
$SettingsFile = Join-Path $WorkDir "gui-settings.json"
$LogFile = Join-Path $WorkDir "gui-last-run.log"
$DefaultOut = Join-Path $RepoRoot "build\sd"

$DockerBin = Join-Path $env:ProgramFiles "Docker\Docker\resources\bin"
$DockerDesktop = Join-Path $env:ProgramFiles "Docker\Docker\Docker Desktop.exe"
if (Test-Path $DockerBin) { $env:PATH = "$DockerBin;$env:PATH" }

# Palette
$C_BG = [System.Drawing.Color]::FromArgb(244, 241, 238)
$C_CARD = [System.Drawing.Color]::White
$C_HDR = [System.Drawing.Color]::FromArgb(110, 20, 28)
$C_ACCENT = [System.Drawing.Color]::FromArgb(176, 32, 44)
$C_SEC_BG = [System.Drawing.Color]::FromArgb(250, 228, 228)
$C_SEC_FG = [System.Drawing.Color]::FromArgb(110, 20, 28)
$C_LOG_BG = [System.Drawing.Color]::FromArgb(24, 24, 27)
$C_LOG_FG = [System.Drawing.Color]::FromArgb(228, 228, 231)
$C_OK = [System.Drawing.Color]::FromArgb(22, 128, 61)
$C_WARN = [System.Drawing.Color]::FromArgb(180, 83, 9)

$VideoModes = @(
    @{ Label = "Automatic (recommended)"; Value = "auto" },
    @{ Label = "This PC's FFmpeg (NVIDIA GPU: fast)"; Value = "host" },
    @{ Label = "Docker, CPU only (slow: 1-3 hours)"; Value = "docker" },
    @{ Label = "Don't convert (keeps the ~6 GB larger MPEG-1 movies)"; Value = "skip" }
)
$CopyModes = @(
    @{ Label = "Copy the game into the output folder"; Value = "copy" },
    @{ Label = "Hard links (same disk only, no extra space)"; Value = "link" },
    @{ Label = "Don't copy the game (I will copy it myself)"; Value = "skip" }
)

$script:ActiveProc = $null
$script:LogPos = 0

function Load-Settings {
    $d = @{ game = ""; icon = ""; out = $DefaultOut; videos = "auto"; copy = "copy"; install = $true }
    if (Test-Path -LiteralPath $SettingsFile) {
        try {
            $j = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json
            foreach ($k in @("game", "icon", "out", "videos", "copy")) { if ($j.$k) { $d[$k] = [string]$j.$k } }
            if ($null -ne $j.install) { $d.install = [bool]$j.install }
        } catch {}
    }
    return $d
}

function Save-Settings {
    [ordered]@{
        game = $tbGame.Text.Trim(); icon = $tbIcon.Text.Trim(); out = $tbOut.Text.Trim()
        videos = $VideoModes[$cbVideos.SelectedIndex].Value; copy = $CopyModes[$cbCopy.SelectedIndex].Value
        install = $chkInstall.Checked
    } | ConvertTo-Json | Set-Content -LiteralPath $SettingsFile -Encoding UTF8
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
function Test-DockerReady { return (Test-Quiet @("docker", "info")) }

function Test-Nvidia {
    try { return [bool](Get-CimInstance -ClassName Win32_VideoController -ErrorAction Stop | Where-Object { $_.Name -match "NVIDIA" }) } catch { return $false }
}

function Log-Line([string]$msg) { $tbLog.AppendText($msg + [Environment]::NewLine) }
function Show-Err([string]$msg) { [System.Windows.Forms.MessageBox]::Show($msg, "ttt2-nx Builder", "OK", "Error") | Out-Null }

function New-Btn([string]$text, [int]$x, [int]$y, [int]$w, [int]$h, [bool]$primary) {
    $b = New-Object System.Windows.Forms.Button
    $b.Text = $text
    $b.Location = New-Object System.Drawing.Point($x, $y)
    $b.Size = New-Object System.Drawing.Size($w, $h)
    $b.FlatStyle = "Flat"
    if ($primary) {
        $b.FlatAppearance.BorderSize = 0
        $b.BackColor = $C_ACCENT
        $b.ForeColor = [System.Drawing.Color]::White
        $b.Font = New-Object System.Drawing.Font("Segoe UI", 9.5, [System.Drawing.FontStyle]::Bold)
    } else {
        $b.FlatAppearance.BorderColor = [System.Drawing.Color]::FromArgb(220, 160, 160)
        $b.BackColor = $C_SEC_BG
        $b.ForeColor = $C_SEC_FG
    }
    return $b
}

function New-Group([string]$text, [int]$y, [int]$h) {
    $g = New-Object System.Windows.Forms.GroupBox
    $g.Text = $text
    $g.BackColor = $C_CARD
    $g.ForeColor = $C_HDR
    $g.Location = New-Object System.Drawing.Point(14, $y)
    $g.Size = New-Object System.Drawing.Size(736, $h)
    $g.Anchor = "Top,Left,Right"
    $form.Controls.Add($g)
    return $g
}

function Add-PathRow($parent, [int]$y, [string]$label, [string]$btnText) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $label
    $l.ForeColor = [System.Drawing.Color]::Black
    $l.Location = New-Object System.Drawing.Point(12, ($y + 4))
    $l.Size = New-Object System.Drawing.Size(120, 20)
    $parent.Controls.Add($l)
    $t = New-Object System.Windows.Forms.TextBox
    $t.Location = New-Object System.Drawing.Point(134, $y)
    $t.Size = New-Object System.Drawing.Size(490, 24)
    $t.Anchor = "Top,Left,Right"
    $parent.Controls.Add($t)
    $b = New-Btn $btnText 632 ($y - 1) 92 26 $false
    $b.Anchor = "Top,Right"
    $parent.Controls.Add($b)
    return @($t, $b)
}

function Add-ComboRow($parent, [int]$y, [string]$label, $items) {
    $l = New-Object System.Windows.Forms.Label
    $l.Text = $label
    $l.ForeColor = [System.Drawing.Color]::Black
    $l.Location = New-Object System.Drawing.Point(12, ($y + 4))
    $l.Size = New-Object System.Drawing.Size(120, 20)
    $parent.Controls.Add($l)
    $c = New-Object System.Windows.Forms.ComboBox
    $c.DropDownStyle = "DropDownList"
    $c.Location = New-Object System.Drawing.Point(134, $y)
    $c.Size = New-Object System.Drawing.Size(380, 24)
    foreach ($i in $items) { [void]$c.Items.Add($i.Label) }
    $parent.Controls.Add($c)
    return $c
}

function Select-Value($combo, $items, [string]$value) {
    for ($i = 0; $i -lt $items.Count; $i++) { if ($items[$i].Value -eq $value) { $combo.SelectedIndex = $i; return } }
    $combo.SelectedIndex = 0
}

function Refresh-Drives {
    $cbDrive.Items.Clear()
    foreach ($v in (Get-CimInstance -ClassName Win32_LogicalDisk -Filter "DriveType=2" -ErrorAction SilentlyContinue)) {
        $name = if ($v.VolumeName) { $v.VolumeName } else { "Removable" }
        [void]$cbDrive.Items.Add("$($v.DeviceID) ($name)")
    }
    if ($cbDrive.Items.Count -gt 0) { $cbDrive.SelectedIndex = 0 }
}

function Get-SdDir {
    $o = $tbOut.Text.Trim()
    if (-not $o) { $o = $DefaultOut }
    return (Join-Path $o "switch\ttt2-nx")
}

function Update-Status {
    if (Test-DockerReady) {
        $lblDocker.Text = "Docker Desktop: running"
        $lblDocker.ForeColor = $C_OK
        $btnDocker.Text = "Check Docker"
    } elseif (Test-Path -LiteralPath $DockerDesktop) {
        $lblDocker.Text = "Docker Desktop: installed, not running"
        $lblDocker.ForeColor = $C_WARN
        $btnDocker.Text = "Start Docker"
    } else {
        $lblDocker.Text = "Docker Desktop: not installed"
        $lblDocker.ForeColor = $C_WARN
        $btnDocker.Text = "Install Docker"
    }
    if ($script:Nvidia) {
        $lblGpu.Text = "NVIDIA GPU found: movies are encoded with NVENC (minutes, not hours)."
        $lblGpu.ForeColor = $C_OK
    } else {
        $lblGpu.Text = "No NVIDIA GPU: movies are encoded on the CPU (libx265, 1-3 hours, once)."
        $lblGpu.ForeColor = [System.Drawing.Color]::DimGray
    }
    $sd = Get-SdDir
    $btnOpenOut.Enabled = (Test-Path -LiteralPath $sd)
    $btnCopySd.Enabled = ($null -eq $script:ActiveProc) -and (Test-Path -LiteralPath (Join-Path $sd "ttt2-nx.nro")) -and ($cbDrive.Items.Count -gt 0)
}

function Set-Busy([bool]$busy) {
    $btnBuild.Enabled = -not $busy
    $btnClean.Enabled = -not $busy
    $btnDelCache.Enabled = -not $busy
    $btnDocker.Enabled = -not $busy
    $btnStop.Enabled = $busy
    if (-not $busy) { Update-Status } else { $btnCopySd.Enabled = $false }
}

function Ensure-Docker {
    if (Test-DockerReady) { return $true }
    if (Test-Path -LiteralPath $DockerDesktop) {
        $lblStep.Text = "Starting Docker Desktop..."
        Log-Line "Docker Desktop is not running: starting it..."
        Start-Process -FilePath $DockerDesktop
        for ($i = 0; $i -lt 60; $i++) {
            [System.Windows.Forms.Application]::DoEvents()
            Start-Sleep -Seconds 2
            if (Test-DockerReady) { Update-Status; Log-Line "Docker Desktop is ready."; return $true }
        }
        Update-Status
        Show-Err "Docker Desktop took too long to start. Wait until it says 'Engine running', then click Build again."
        return $false
    }
    Show-Err "Docker Desktop is not installed. Click 'Install Docker' first."
    return $false
}

function Validate-Inputs {
    $game = $tbGame.Text.Trim()
    if (-not $game -or -not (Test-Path -LiteralPath $game -PathType Container)) { Show-Err "Choose your extracted game folder (the one with code, content and meta)."; return $false }
    if (-not (Test-Path -LiteralPath (Join-Path $game "code\Tekken.rpx") -PathType Leaf)) {
        Show-Err "There is no code\Tekken.rpx in that folder. Choose the folder that contains code, content and meta."
        return $false
    }
    $icon = $tbIcon.Text.Trim()
    if ($icon -and -not (Test-Path -LiteralPath $icon -PathType Leaf)) { Show-Err "The icon file was not found."; return $false }
    return (Ensure-Docker)
}

function Process-Chunk([string]$chunk) {
    foreach ($ln in ($chunk -split "`r?`n")) {
        if (-not $ln) { continue }
        $tbLog.AppendText($ln + [Environment]::NewLine)
        if ($ln -match "^\[1/6\]") { $pb.Value = 3; $lblStep.Text = "1/6 Checking the game files..." }
        elseif ($ln -match "^\[2/6\]") { $pb.Value = 6; $lblStep.Text = "2/6 Recompiling the game code..." }
        elseif ($ln -match "^\[3/6\]") { $pb.Value = 10; $lblStep.Text = "3/6 Compiling ttt2-nx.nro (30-60 min the first time)..." }
        elseif ($ln -match "^\[4/6\]") { $pb.Value = 60; $lblStep.Text = "4/6 Building the shader cache..." }
        elseif ($ln -match "^\[5/6\]") { $pb.Value = 70; $lblStep.Text = "5/6 Converting the movies to H.265..." }
        elseif ($ln -match "^\[6/6\]") { $pb.Value = 95; $lblStep.Text = "6/6 Putting the SD card folder together..." }
    }
}

# The .nro step writes ninja's progress to build-nro.log in the cache, not to the console: follow it there.
function Poll-NinjaProgress {
    if ($pb.Value -lt 10 -or $pb.Value -ge 60) { return }
    $nl = Join-Path $WorkDir "build-nro.log"
    if (-not (Test-Path -LiteralPath $nl)) { return }
    try {
        $fs = [System.IO.File]::Open($nl, "Open", "Read", "ReadWrite")
        try {
            $len = $fs.Length
            $fs.Seek([math]::Max(0, $len - 4096), "Begin") | Out-Null
            $tail = (New-Object System.IO.StreamReader($fs)).ReadToEnd()
        } finally { $fs.Dispose() }
        $m = [regex]::Matches($tail, "\[(\d+)/(\d+)\]")
        if ($m.Count -gt 0) {
            $cur = [int]$m[$m.Count - 1].Groups[1].Value; $tot = [int]$m[$m.Count - 1].Groups[2].Value
            if ($tot -gt 0) {
                $pct = 10 + [int](($cur / $tot) * 50)
                if ($pct -gt $pb.Value -and $pct -lt 60) { $pb.Value = $pct }
                $lblStep.Text = "3/6 Compiling ttt2-nx.nro ($cur/$tot)..."
            }
        }
    } catch {}
}

function Start-Task([string]$psCommand, [string]$what) {
    if ($script:ActiveProc) { return }
    Save-Settings
    $tbLog.Clear()
    $pb.Value = 1
    $lblStep.Text = "$what..."
    Remove-Item -LiteralPath $LogFile -Force -ErrorAction SilentlyContinue
    $script:LogPos = 0
    $runner = Join-Path $WorkDir "run_task.ps1"
    $body = "`$ErrorActionPreference = 'Continue'`r`nSet-Location -LiteralPath '$($RepoRoot.Replace("'", "''"))'`r`n$psCommand`r`nexit `$LASTEXITCODE`r`n"
    [IO.File]::WriteAllText($runner, $body, [System.Text.Encoding]::ASCII)
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $env:ComSpec
    $psi.Arguments = "/c powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$runner`" > `"$LogFile`" 2>&1"
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $script:ActiveProc = [System.Diagnostics.Process]::Start($psi)
    Set-Busy $true
    $timer.Start()
}

function Quote([string]$s) { return "'" + $s.Replace("'", "''") + "'" }

function Start-Build([bool]$clean) {
    if (-not (Validate-Inputs)) { return }
    $cmd = "& '.\builder\build.ps1' -GameDir $(Quote $tbGame.Text.Trim())"
    $out = $tbOut.Text.Trim()
    if ($out) { $cmd += " -OutDir $(Quote $out)" }
    $icon = $tbIcon.Text.Trim()
    if ($icon) { $cmd += " -Icon $(Quote $icon)" }
    $cmd += " -Videos $($VideoModes[$cbVideos.SelectedIndex].Value) -GameCopy $($CopyModes[$cbCopy.SelectedIndex].Value)"
    if ($chkInstall.Checked) { $cmd += " -InstallTools" }
    if ($clean) { $cmd += " -Clean" }
    Start-Task $cmd "Starting the build"
}

# ---------------------------------------------------------------------------------------------------------------
# Form
# ---------------------------------------------------------------------------------------------------------------
$form = New-Object System.Windows.Forms.Form
$form.Text = "ttt2-nx Builder"
$form.Size = New-Object System.Drawing.Size(780, 760)
$form.MinimumSize = New-Object System.Drawing.Size(740, 700)
$form.StartPosition = "CenterScreen"
$form.BackColor = $C_BG
$form.Font = New-Object System.Drawing.Font("Segoe UI", 9)

$pnlHdr = New-Object System.Windows.Forms.Panel
$pnlHdr.BackColor = $C_HDR
$pnlHdr.Location = New-Object System.Drawing.Point(0, 0)
$pnlHdr.Size = New-Object System.Drawing.Size(780, 56)
$pnlHdr.Anchor = "Top,Left,Right"
$lblTitle = New-Object System.Windows.Forms.Label
$lblTitle.Text = "ttt2-nx Builder"
$lblTitle.Font = New-Object System.Drawing.Font("Segoe UI", 14, [System.Drawing.FontStyle]::Bold)
$lblTitle.ForeColor = [System.Drawing.Color]::White
$lblTitle.Location = New-Object System.Drawing.Point(16, 6)
$lblTitle.Size = New-Object System.Drawing.Size(400, 26)
$pnlHdr.Controls.Add($lblTitle)
$lblSub = New-Object System.Windows.Forms.Label
$lblSub.Text = "Builds your own Switch package from your own copy of the Wii U game."
$lblSub.ForeColor = [System.Drawing.Color]::FromArgb(250, 210, 210)
$lblSub.Location = New-Object System.Drawing.Point(17, 33)
$lblSub.Size = New-Object System.Drawing.Size(600, 18)
$pnlHdr.Controls.Add($lblSub)
$form.Controls.Add($pnlHdr)

# 1. Environment
$grpEnv = New-Group "1. Environment" 64 76
$lblDocker = New-Object System.Windows.Forms.Label
$lblDocker.Location = New-Object System.Drawing.Point(12, 24)
$lblDocker.Size = New-Object System.Drawing.Size(500, 20)
$grpEnv.Controls.Add($lblDocker)
$lblGpu = New-Object System.Windows.Forms.Label
$lblGpu.Location = New-Object System.Drawing.Point(12, 48)
$lblGpu.Size = New-Object System.Drawing.Size(580, 20)
$grpEnv.Controls.Add($lblGpu)
$btnDocker = New-Btn "Check Docker" 600 20 124 28 $false
$btnDocker.Anchor = "Top,Right"
$grpEnv.Controls.Add($btnDocker)

# 2. Game
$grpGame = New-Group "2. Your game (Tekken Tag Tournament 2 Wii U Edition, EUR, update v16, extracted)" 148 92
$r = Add-PathRow $grpGame 24 "Game folder:" "Browse..."
$tbGame = $r[0]; $btnGame = $r[1]
$r = Add-PathRow $grpGame 56 "Icon (optional):" "Browse..."
$tbIcon = $r[0]; $btnIcon = $r[1]

# 3. Options
$grpOpt = New-Group "3. Options" 248 150
$cbVideos = Add-ComboRow $grpOpt 24 "Movies:" $VideoModes
$cbCopy = Add-ComboRow $grpOpt 56 "Game files:" $CopyModes
$r = Add-PathRow $grpOpt 88 "Output folder:" "Browse..."
$tbOut = $r[0]; $btnOut = $r[1]
$chkInstall = New-Object System.Windows.Forms.CheckBox
$chkInstall.Text = "If needed, install Python and FFmpeg with winget (for NVENC on NVIDIA GPUs)"
$chkInstall.ForeColor = [System.Drawing.Color]::Black
$chkInstall.Location = New-Object System.Drawing.Point(134, 120)
$chkInstall.Size = New-Object System.Drawing.Size(560, 22)
$grpOpt.Controls.Add($chkInstall)

# 4. Build
$grpRun = New-Group "4. Build" 406 98
$btnBuild = New-Btn "Build" 12 24 150 34 $true
$grpRun.Controls.Add($btnBuild)
$btnClean = New-Btn "Clean build" 170 24 110 34 $false
$grpRun.Controls.Add($btnClean)
$btnStop = New-Btn "Stop" 288 24 70 34 $false
$grpRun.Controls.Add($btnStop)
$btnOpenOut = New-Btn "Open output folder" 366 24 140 34 $false
$grpRun.Controls.Add($btnOpenOut)
$btnDelCache = New-Btn "Delete cache..." 514 24 120 34 $false
$grpRun.Controls.Add($btnDelCache)
$cbDrive = New-Object System.Windows.Forms.ComboBox
$cbDrive.DropDownStyle = "DropDownList"
$cbDrive.Location = New-Object System.Drawing.Point(12, 66)
$cbDrive.Size = New-Object System.Drawing.Size(200, 24)
$grpRun.Controls.Add($cbDrive)
$btnDrives = New-Btn "Refresh" 218 64 70 27 $false
$grpRun.Controls.Add($btnDrives)
$btnCopySd = New-Btn "Copy to SD card" 296 64 140 27 $false
$grpRun.Controls.Add($btnCopySd)

$pb = New-Object System.Windows.Forms.ProgressBar
$pb.Location = New-Object System.Drawing.Point(14, 512)
$pb.Size = New-Object System.Drawing.Size(736, 16)
$pb.Anchor = "Top,Left,Right"
$form.Controls.Add($pb)
$lblStep = New-Object System.Windows.Forms.Label
$lblStep.Location = New-Object System.Drawing.Point(14, 532)
$lblStep.Size = New-Object System.Drawing.Size(736, 20)
$lblStep.Anchor = "Top,Left,Right"
$form.Controls.Add($lblStep)
$tbLog = New-Object System.Windows.Forms.TextBox
$tbLog.Multiline = $true
$tbLog.ScrollBars = "Vertical"
$tbLog.ReadOnly = $true
$tbLog.BackColor = $C_LOG_BG
$tbLog.ForeColor = $C_LOG_FG
$tbLog.Font = New-Object System.Drawing.Font("Consolas", 9)
$tbLog.Location = New-Object System.Drawing.Point(14, 556)
$tbLog.Size = New-Object System.Drawing.Size(736, 150)
$tbLog.Anchor = "Top,Bottom,Left,Right"
$form.Controls.Add($tbLog)

# ---------------------------------------------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------------------------------------------
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 300
$timer.Add_Tick({
    if (Test-Path -LiteralPath $LogFile) {
        try {
            $fs = [System.IO.File]::Open($LogFile, "Open", "Read", "ReadWrite")
            try {
                if ($fs.Length -gt $script:LogPos) {
                    $fs.Seek($script:LogPos, "Begin") | Out-Null
                    $chunk = (New-Object System.IO.StreamReader($fs)).ReadToEnd()
                    $script:LogPos = $fs.Length
                    if ($chunk) { Process-Chunk $chunk }
                }
            } finally { $fs.Dispose() }
        } catch {}
    }
    Poll-NinjaProgress
    if ($script:ActiveProc -and $script:ActiveProc.HasExited) {
        $code = $script:ActiveProc.ExitCode
        $script:ActiveProc.Dispose()
        $script:ActiveProc = $null
        $timer.Stop()
        Set-Busy $false
        if ($code -eq 0) {
            $pb.Value = 100
            $lblStep.Text = "Done."
            Log-Line "[GUI] Finished."
            $doneMsg = if ($script:DoneMsg) { $script:DoneMsg } else { "Finished. The SD card folder is in:`r`n$(Get-SdDir)" }
            $script:DoneMsg = $null
            [System.Windows.Forms.MessageBox]::Show($doneMsg, "ttt2-nx Builder", "OK", "Information") | Out-Null
        } else {
            $script:DoneMsg = $null
            $lblStep.Text = "Failed (exit code $code). See the log."
            Log-Line "[GUI] Failed with exit code $code. Full log: $LogFile"
            Show-Err "It failed (exit code $code). The log window says why; the full log is $LogFile"
        }
    }
})

$btnGame.Add_Click({
    $d = New-Object System.Windows.Forms.FolderBrowserDialog
    $d.Description = "Choose the extracted game folder (the one with code, content and meta)"
    if ($tbGame.Text -and (Test-Path -LiteralPath $tbGame.Text)) { $d.SelectedPath = $tbGame.Text }
    if ($d.ShowDialog() -eq "OK") { $tbGame.Text = $d.SelectedPath; Save-Settings }
})
$btnIcon.Add_Click({
    $d = New-Object System.Windows.Forms.OpenFileDialog
    $d.Filter = "Images (*.jpg;*.jpeg;*.png)|*.jpg;*.jpeg;*.png"
    if ($d.ShowDialog() -eq "OK") { $tbIcon.Text = $d.FileName; Save-Settings }
})
$btnOut.Add_Click({
    $d = New-Object System.Windows.Forms.FolderBrowserDialog
    $d.Description = "Choose the output folder (the SD card folder goes in switch\ttt2-nx inside it)"
    if ($d.ShowDialog() -eq "OK") { $tbOut.Text = $d.SelectedPath; Save-Settings; Update-Status }
})
$btnDrives.Add_Click({ Refresh-Drives; Update-Status })
$btnOpenOut.Add_Click({ $sd = Get-SdDir; if (Test-Path -LiteralPath $sd) { Start-Process explorer.exe "`"$sd`"" } })

$btnDocker.Add_Click({
    if (Test-DockerReady) { Update-Status; Log-Line "Docker Desktop is running."; return }
    if (Test-Path -LiteralPath $DockerDesktop) { [void](Ensure-Docker); return }
    $res = [System.Windows.Forms.MessageBox]::Show("Docker Desktop is not installed. Download and run the official installer now (~600 MB)? Restart Windows if it asks, then open this builder again.", "Install Docker Desktop", "YesNo", "Question")
    if ($res -ne "Yes") { return }
    $inst = Join-Path $WorkDir "DockerDesktopInstaller.exe"
    Log-Line "Downloading the Docker Desktop installer..."
    [System.Windows.Forms.Application]::DoEvents()
    try {
        $ProgressPreference = "SilentlyContinue"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri $DOCKER_URL -OutFile $inst
        Log-Line "Running the Docker Desktop installer..."
        Start-Process -FilePath $inst
    } catch { Show-Err "Download failed: $($_.Exception.Message)" }
})

$btnBuild.Add_Click({ Start-Build $false })
$btnClean.Add_Click({
    $res = [System.Windows.Forms.MessageBox]::Show("Wipe the build cache and build everything again (code, .nro, shaders and movies)? It takes as long as the first build.", "Clean build", "YesNo", "Question")
    if ($res -eq "Yes") { Start-Build $true }
})
$btnDelCache.Add_Click({
    $cachePath = $WorkDir
    $msg = "Delete the build cache?`r`n`r`n$cachePath`r`n`r`n" +
        "This cannot be undone. The next build starts from scratch (compiled code, shaders and converted movies) and takes 1-2 hours or more.`r`n`r`n" +
        "Not deleted: your game files, the output folder, the SD card, the Docker images and this window's settings."
    $res = [System.Windows.Forms.MessageBox]::Show($msg, "Delete the build cache", "YesNo", "Warning", "Button2")
    if ($res -ne "Yes") { return }
    $script:DoneMsg = "The build cache was deleted."
    Start-Task "& '.\builder\build.ps1' -DeleteCache -Yes" "Deleting the build cache"
})
$btnStop.Add_Click({
    if (-not $script:ActiveProc) { return }
    $null = & "$env:SystemRoot\System32\taskkill.exe" /T /F /PID $script:ActiveProc.Id 2>$null
    Log-Line "[GUI] Stopped. (A Docker step may need a moment to end; the cache keeps what was done.)"
})
$btnCopySd.Add_Click({
    if (-not $cbDrive.SelectedItem) { return }
    $drv = $cbDrive.SelectedItem.ToString().Substring(0, 2)
    $src = Get-SdDir
    $dst = "$drv\switch\ttt2-nx"
    $res = [System.Windows.Forms.MessageBox]::Show("Copy $src to $dst ? New and changed files are copied; your settings.ini on the card is kept.", "Copy to SD card", "YesNo", "Question")
    if ($res -ne "Yes") { return }
    $cmd = "Write-Host '[6/6] Copying to $dst ...'; robocopy $(Quote $src) $(Quote $dst) /E /XF settings.ini /NFL /NDL /NJH /NP; if (`$LASTEXITCODE -le 7) { Write-Host 'Copy complete.'; exit 0 } else { exit `$LASTEXITCODE }"
    Start-Task $cmd "Copying to the SD card"
})

$form.Add_FormClosing({
    if ($script:ActiveProc) {
        $res = [System.Windows.Forms.MessageBox]::Show("A build is running. Stop it and close?", "ttt2-nx Builder", "YesNo", "Warning")
        if ($res -ne "Yes") { $_.Cancel = $true; return }
        $null = & "$env:SystemRoot\System32\taskkill.exe" /T /F /PID $script:ActiveProc.Id 2>$null
    }
    Save-Settings
})

# ---------------------------------------------------------------------------------------------------------------
$init = Load-Settings
$tbGame.Text = $init.game
$tbIcon.Text = $init.icon
$tbOut.Text = $init.out
Select-Value $cbVideos $VideoModes $init.videos
Select-Value $cbCopy $CopyModes $init.copy
$chkInstall.Checked = $init.install
$script:Nvidia = Test-Nvidia
$btnStop.Enabled = $false
Refresh-Drives
Update-Status
Log-Line "Ready. Choose your extracted game folder and click Build."
Log-Line "The first build takes about 1-2 hours (most of it compiling); later builds reuse the cache."
[void]$form.ShowDialog()
