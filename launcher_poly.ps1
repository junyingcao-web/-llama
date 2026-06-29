# llama.cpp Poly Launcher - auto-detect text / vision / embedding
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host ""
Write-Host "  ============================================"
Write-Host "    llama.cpp Poly (Multi-Type) Launcher"
Write-Host "  ============================================"
Write-Host ""

# ── Read API Key ──────────────────────────────
$apiKey = 'sk-no-key-required'
$configPath = Join-Path $ScriptDir 'launcher_config.json'
if (Test-Path $configPath) {
    try {
        $config = Get-Content $configPath -Encoding UTF8 | ConvertFrom-Json
        if ($config.api_key) { $apiKey = $config.api_key }
    } catch {}
}
Write-Host "  API Key: $apiKey"

# ── Scan & classify ───────────────────────────
$modelsDir = Join-Path $ScriptDir 'models'
if (-not (Test-Path $modelsDir)) {
    Write-Host ""
    Write-Host "  [X] models\ folder not found"
    exit 0
}

$allGguf = @(Get-ChildItem -Path $modelsDir -Recurse -Filter '*.gguf' | ForEach-Object { $_.FullName })

$textModels      = @()
$visionModels    = @()   # need --mmproj projector
$polyModels      = @()   # native multi-modal, no projector needed
$embeddingModels = @()
$projectors      = @()

$visionKeywords   = @('vl', 'vision', 'llava', 'mtmd', 'minicpm', 'gemini')
$embedKeywords    = @('embed')

foreach ($f in $allGguf) {
    $name = (Split-Path $f -Leaf).ToLower()
    $dir  = (Split-Path (Split-Path $f -Parent) -Leaf).ToLower()

    if ($name -match 'mmproj') {
        $projectors += $f
        continue
    }

    # Poly: duotai directory = native multi-modal, no projector needed
    if ($dir -match 'duotai') {
        $polyModels += $f
        continue
    }

    # Vision: needs --mmproj projector
    if ($dir -match 'shijue|tuxiang|vision|vl|mtmd|minicpm') {
        $visionModels += $f
        continue
    }

    $isEmbed = $false
    foreach ($kw in $embedKeywords) {
        if ($name -match $kw) { $isEmbed = $true; break }
    }
    if ($isEmbed) {
        $embeddingModels += $f
        continue
    }

    $isVision = $false
    foreach ($kw in $visionKeywords) {
        if ($name -match $kw) { $isVision = $true; break }
    }
    if ($isVision) {
        $visionModels += $f
        continue
    }

    $textModels += $f
}

$allRunnable = @()
foreach ($m in $textModels)      { $allRunnable += @{ Path=$m; Type='Text';    Icon='[Text]   ' } }
foreach ($m in $visionModels)    { $allRunnable += @{ Path=$m; Type='Vision';  Icon='[Vision]  ' } }
foreach ($m in $polyModels)      { $allRunnable += @{ Path=$m; Type='Poly';    Icon='[Poly]   ' } }
foreach ($m in $embeddingModels) { $allRunnable += @{ Path=$m; Type='Embed';   Icon='[Embed]  ' } }

if ($allRunnable.Count -eq 0) {
    Write-Host ""
    Write-Host "  [X] No .gguf files found in models\"
    exit 0
}

# ── Display ───────────────────────────────────
Write-Host ""
Write-Host "  --- Available Models ---"

for ($i = 0; $i -lt $allRunnable.Count; $i++) {
    $name = Split-Path $allRunnable[$i].Path -Leaf
    $dir  = Split-Path (Split-Path $allRunnable[$i].Path -Parent) -Leaf
    Write-Host ("    [{0}] {1} {2}  [{3}]" -f ($i + 1), $allRunnable[$i].Icon, $name, $dir)
}

Write-Host ""
Write-Host "  Types: [Text] [Vision] [Poly] [Embed]"
Write-Host "  Vision = needs projector    Poly = native multi-modal"
Write-Host "  Embed = --embeddings flag auto-added."

# ── Select ────────────────────────────────────
Write-Host ""
$sel = Read-Host "Select model [1-$($allRunnable.Count)]"
if (-not $sel) { exit 0 }

$idx = [int]$sel - 1
if ($idx -lt 0 -or $idx -ge $allRunnable.Count) {
    Write-Host "  Invalid selection"
    exit 0
}

$selected  = $allRunnable[$idx]
$modelPath = $selected.Path
$modelType = $selected.Type
$modelName = Split-Path $modelPath -Leaf

Write-Host ""
Write-Host "  Selected: $($selected.Icon) $modelName  [$modelType]"

# ── Vision: Projector pairing ─────────────────
$projPath = $null

if ($modelType -eq 'Vision' -and $projectors.Count -gt 0) {
    # Vision needs projector — show pairing UI
    Write-Host ""
    Write-Host "  --- Projectors ---"
    for ($i = 0; $i -lt $projectors.Count; $i++) {
        $pname = Split-Path $projectors[$i] -Leaf
        Write-Host ("    [{0}] {1}" -f ($i + 1), $pname)
    }

    # auto-match
    $modelStem = [System.IO.Path]::GetFileNameWithoutExtension($modelName)
    $family = ($modelStem -split '-')[0].ToLower()
    $autoIdx = -1

    for ($i = 0; $i -lt $projectors.Count; $i++) {
        $pname = (Split-Path $projectors[$i] -Leaf).ToLower()
        if ($pname -match $family) { $autoIdx = $i + 1; break }
    }
    if ($autoIdx -lt 0 -and $family.Length -gt 3) {
        $broad = $family.Substring(0, [Math]::Min(5, $family.Length))
        for ($i = 0; $i -lt $projectors.Count; $i++) {
            $pname = (Split-Path $projectors[$i] -Leaf).ToLower()
            if ($pname -match $broad) { $autoIdx = $i + 1; break }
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
            Write-Host "  [OK] Projector: $(Split-Path $projPath -Leaf)"
        }
    } else {
        Write-Host "  [!] No projector, text-only mode"
    }
}
elseif ($modelType -eq 'Vision' -and $projectors.Count -eq 0) {
    Write-Host ""
    Write-Host "  [!] No projector found. Will load as text-only."
}
elseif ($modelType -eq 'Poly') {
    Write-Host ""
    Write-Host "  [OK] Poly model - native multi-modal, no projector needed"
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
Write-Host "  Recommended: 4096 / 8192 / 16384 / 32768"

$defaultCtx = if (($modelType -eq 'Vision') -or ($modelType -eq 'Poly')) { 8192 } else { 16384 }
$ctx_in = Read-Host "CTX [$defaultCtx] (Enter = default)"
if ($ctx_in -eq '') {
    $ctx = $defaultCtx
} else {
    $ctx = [int]$ctx_in
    if ($ctx -lt 512) {
        Write-Host "  [!] Minimum is 512, using $defaultCtx"
        $ctx = $defaultCtx
    }
}

# ── Port ──────────────────────────────────────
Write-Host ""
$defaultPort = if ($modelType -eq 'Embed') { 8082 } else { 8080 }
$port_in = Read-Host "Port [$defaultPort] (Enter = default)"
if ($port_in -eq '') {
    $port = $defaultPort
} else {
    $port = [int]$port_in
}

# ── Confirm ───────────────────────────────────
Write-Host ""
Write-Host "  ============================================"
Write-Host "    Launch Configuration:"
Write-Host "  ============================================"
Write-Host "  Model    : $modelName"
Write-Host "  Type     : $modelType"
if ($projPath) {
    Write-Host "  Projector: $(Split-Path $projPath -Leaf)"
}
if ($modelType -eq 'Embed') {
    Write-Host "  Mode     : --embeddings"
}
Write-Host "  NGL      : $ngl"
Write-Host "  CTX      : $ctx"
Write-Host "  Port     : $port"
Write-Host "  API Key  : $apiKey"
Write-Host "  ============================================"
Write-Host ""
Read-Host "Press Enter to launch (Ctrl+C to cancel)"

# ── Firewall ──────────────────────────────────
& netsh advfirewall firewall add rule name="LLaMA Poly $port" dir=in action=allow protocol=TCP localport=$port 2>$null

# ── Build args ────────────────────────────────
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

if ($modelType -eq 'Embed') {
    $args += '--embeddings'
}

# ── Launch ────────────────────────────────────
Write-Host ""
Write-Host "  Starting llama-server on http://localhost:$port ..."
if ($modelType -eq 'Embed') {
    Write-Host "  Embedding API -> http://localhost:$port/v1/embeddings"
}
Write-Host "  ============================================"
Write-Host ""

$proc = Start-Process -FilePath '.\llama-server.exe' -ArgumentList $args -NoNewWindow -Wait -PassThru
exit $proc.ExitCode
