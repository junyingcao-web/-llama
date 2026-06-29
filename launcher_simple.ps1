# llama.cpp Simple Launcher (PowerShell)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host ""
Write-Host "  ============================================"
Write-Host "    llama.cpp Simple Launcher"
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

# ── Scan models ───────────────────────────────
$modelsDir = Join-Path $ScriptDir 'models'
if (-not (Test-Path $modelsDir)) {
    Write-Host ""
    Write-Host "  [X] models\ folder not found"
    exit 0
}

$models = @(Get-ChildItem -Path $modelsDir -Recurse -Filter '*.gguf' | ForEach-Object { $_.FullName })

if ($models.Count -eq 0) {
    Write-Host ""
    Write-Host "  [X] No .gguf files found in models\"
    exit 0
}

Write-Host ""
Write-Host "  Available models:"
for ($i = 0; $i -lt $models.Count; $i++) {
    $name = Split-Path $models[$i] -Leaf
    $dir  = Split-Path (Split-Path $models[$i] -Parent) -Leaf
    Write-Host ("    [{0}] {1}  [{2}]" -f ($i + 1), $name, $dir)
}

# ── Select model ──────────────────────────────
Write-Host ""
$sel = Read-Host "Select model [1-$($models.Count)]"
if (-not $sel) { exit 0 }

$idx = [int]$sel - 1
if ($idx -lt 0 -or $idx -ge $models.Count) {
    Write-Host "  Invalid selection"
    exit 0
}

$modelPath = $models[$idx]
$modelName = Split-Path $modelPath -Leaf
Write-Host ""
Write-Host "  Selected: $modelName"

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
Write-Host "  Recommended: 4096 / 8192 / 16384 / 32768 / 65536"

$ctx_in = Read-Host "CTX [16384] (Enter = default)"
if ($ctx_in -eq '') {
    $ctx = 16384
} else {
    $ctx = [int]$ctx_in
    if ($ctx -lt 512) {
        Write-Host "  [!] Minimum is 512, using 16384"
        $ctx = 16384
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
Write-Host "  Model  : $modelName"
Write-Host "  NGL    : $ngl"
Write-Host "  CTX    : $ctx"
Write-Host "  Port   : $port"
Write-Host "  API Key: $apiKey"
Write-Host "  ============================================"
Write-Host ""
Read-Host "Press Enter to start (Ctrl+C to cancel)"

# ── Firewall ──────────────────────────────────
& netsh advfirewall firewall add rule name="LLaMA Server $port" dir=in action=allow protocol=TCP localport=$port 2>$null

# ── Launch ────────────────────────────────────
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

$proc = Start-Process -FilePath '.\llama-server.exe' -ArgumentList $args -NoNewWindow -Wait -PassThru
exit $proc.ExitCode
