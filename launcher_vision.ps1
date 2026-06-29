# llama.cpp Vision Model Launcher (PowerShell)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host ""
Write-Host "  ============================================"
Write-Host "    llama.cpp Vision Model Launcher"
Write-Host "  ============================================"
Write-Host ""

# ── Read API Key from config ──────────────────
$apiKey = 'sk-no-key-required'
$configPath = Join-Path $ScriptDir 'launcher_config.json'
if (Test-Path $configPath) {
    try {
        $config = Get-Content $configPath -Encoding UTF8 | ConvertFrom-Json
        if ($config.api_key) { $apiKey = $config.api_key }
    } catch {}
}
Write-Host "  API Key: $apiKey"

# ── Scan ──────────────────────────────────────
$modelsDir = Join-Path $ScriptDir 'models'
if (-not (Test-Path $modelsDir)) {
    Write-Host ""
    Write-Host "  [X] models\ folder not found"
    exit 0
}

$allGguf = @(Get-ChildItem -Path $modelsDir -Recurse -Filter '*.gguf' | ForEach-Object { $_.FullName })

# Separate vision models from projectors
$visionModels = @()
$projectors   = @()

foreach ($f in $allGguf) {
    $name = (Split-Path $f -Leaf).ToLower()
    $dir  = (Split-Path (Split-Path $f -Parent) -Leaf).ToLower()

    if ($name -match 'mmproj') {
        $projectors += $f
    }
    elseif ($name -match 'vl|vision|llava|mtmd|minicpm|gemini' -or
            $dir  -match 'shijue|tuxiang|vision|vl|mtmd|minicpm') {
        $visionModels += $f
    }
}

if ($visionModels.Count -eq 0) {
    Write-Host ""
    Write-Host "  [X] No vision models found."
    Write-Host "  Put vision .gguf in models\shijue, models\tuxiang*, or models\duotai"
    exit 0
}

if ($projectors.Count -eq 0) {
    Write-Host ""
    Write-Host "  [!] No projector (mmproj) files found."
    Write-Host "  Vision models need a projector. Put mmproj .gguf in models\shijue"
}

# ── Display vision models ─────────────────────
Write-Host ""
Write-Host "  --- Vision Models ---"

for ($i = 0; $i -lt $visionModels.Count; $i++) {
    $name = Split-Path $visionModels[$i] -Leaf
    $dir  = Split-Path (Split-Path $visionModels[$i] -Parent) -Leaf
    Write-Host ("    [{0}] {1}  [{2}]" -f ($i + 1), $name, $dir)
}

# ── Select vision model ───────────────────────
Write-Host ""
$sel = Read-Host "Select vision model [1-$($visionModels.Count)]"
if (-not $sel) { exit 0 }

$idx = [int]$sel - 1
if ($idx -lt 0 -or $idx -ge $visionModels.Count) {
    Write-Host "  Invalid selection"
    exit 0
}

$modelPath = $visionModels[$idx]
$modelName = Split-Path $modelPath -Leaf
Write-Host ""
Write-Host "  Selected: $modelName"

# ── Projector pairing ─────────────────────────
$projPath = $null

if ($projectors.Count -gt 0) {
    Write-Host ""
    Write-Host "  --- Projectors ---"
    for ($i = 0; $i -lt $projectors.Count; $i++) {
        $pname = Split-Path $projectors[$i] -Leaf
        Write-Host ("    [{0}] {1}" -f ($i + 1), $pname)
    }

    # auto-match by family name
    $modelStem = [System.IO.Path]::GetFileNameWithoutExtension($modelName)
    $family = ($modelStem -split '-')[0].ToLower()
    $autoIdx = -1

    for ($i = 0; $i -lt $projectors.Count; $i++) {
        $pname = (Split-Path $projectors[$i] -Leaf).ToLower()
        if ($pname -match $family) {
            $autoIdx = $i + 1
            break
        }
    }
    # try broader match (e.g. "qwen3vl" matches "qwen3")
    if ($autoIdx -lt 0 -and $family.Length -gt 3) {
        $broad = $family.Substring(0, [Math]::Min(5, $family.Length))
        for ($i = 0; $i -lt $projectors.Count; $i++) {
            $pname = (Split-Path $projectors[$i] -Leaf).ToLower()
            if ($pname -match $broad) {
                $autoIdx = $i + 1
                break
            }
        }
    }

    Write-Host ""
    if ($autoIdx -gt 0) {
        $autoName = Split-Path $projectors[$autoIdx - 1] -Leaf
        Write-Host "  -> Auto-matched: [$autoIdx] $autoName"
        $ps = Read-Host "Select projector [1-$($projectors.Count)] (Enter=confirm, 0=skip)"
    } else {
        $ps = Read-Host "Select projector [1-$($projectors.Count)] (0=skip)"
    }

    if (($ps -eq '') -and ($autoIdx -gt 0)) { $ps = "$autoIdx" }

    if (($ps -ne '') -and ($ps -ne '0')) {
        $pidx = [int]$ps - 1
        if ($pidx -ge 0 -and $pidx -lt $projectors.Count) {
            $projPath = $projectors[$pidx]
            $projName = Split-Path $projPath -Leaf
            Write-Host "  [OK] Projector: $projName"
        }
    } else {
        Write-Host "  [!] No projector selected, will load as text-only"
    }
}

# ── NGL ───────────────────────────────────────
Write-Host ""
Write-Host "  --- GPU Layers (NGL) ---"
Write-Host "  0 = CPU only    99 = All GPU    or any number"

$ngl_in = Read-Host "NGL [99] (Enter = default)"
if ($ngl_in -eq '') {
    $ngl = 99
} else {
    $ngl = [int]$ngl_in
}

# ── CTX ───────────────────────────────────────
Write-Host ""
Write-Host "  --- Context Size ---"
Write-Host "  Vision models need more VRAM. Recommended: 4096 ~ 16384"

$ctx_in = Read-Host "CTX [8192] (Enter = default)"
if ($ctx_in -eq '') {
    $ctx = 8192
} else {
    $ctx = [int]$ctx_in
    if ($ctx -lt 512) {
        Write-Host "  [!] Minimum is 512, using 8192"
        $ctx = 8192
    }
}

# ── Port ──────────────────────────────────────
Write-Host ""
$port_in = Read-Host "Port [8080] (Enter = default)"
if ($port_in -eq '') {
    $port = 8080
} else {
    $port = [int]$port_in
}

# ── Confirm ───────────────────────────────────
Write-Host ""
Write-Host "  ============================================"
Write-Host "    Ready to launch:"
Write-Host "  ============================================"
Write-Host "  Model    : $modelName"
if ($projPath) { Write-Host "  Projector: $(Split-Path $projPath -Leaf)" }
else           { Write-Host "  Projector: (none - text only)" }
Write-Host "  NGL      : $ngl"
Write-Host "  CTX      : $ctx"
Write-Host "  Port     : $port"
Write-Host "  API Key  : $apiKey"
Write-Host "  ============================================"
Write-Host ""
Read-Host "Press Enter to launch (Ctrl+C to cancel)"

# ── Firewall ──────────────────────────────────
& netsh advfirewall firewall add rule name="LLaMA Vision $port" dir=in action=allow protocol=TCP localport=$port 2>$null

# ── Build args & Launch ───────────────────────
Write-Host ""
Write-Host "  Starting on http://localhost:$port ..."
Write-Host "  ============================================"
Write-Host ""

$args = @(
    '-m', $modelPath,
    '-c', $ctx,
    '-ngl', $ngl,
    '--host', '0.0.0.0',
    '--port', $port,
    '--metrics',
    '--api-key', $apiKey
)

if ($projPath) {
    $args += '--mmproj'
    $args += $projPath
}

$proc = Start-Process -FilePath '.\llama-server.exe' -ArgumentList $args -NoNewWindow -Wait -PassThru
exit $proc.ExitCode
