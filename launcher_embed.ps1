# llama.cpp Embedding Model Launcher
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

Write-Host ""
Write-Host "  ============================================"
Write-Host "    llama.cpp Embedding Model Launcher"
Write-Host "  ============================================"
Write-Host ""

# ── Read API Key from config ──
$apiKey = 'sk-no-key-required'
$configPath = Join-Path $PSScriptRoot 'launcher_config.json'
if (Test-Path $configPath) {
    try {
        $config = Get-Content $configPath | ConvertFrom-Json
        if ($config.api_key) {
            $apiKey = $config.api_key
        }
    } catch {}
}
Write-Host "  API Key: $apiKey"
Write-Host ""

# Scan for embedding models
$models = @(Get-ChildItem -Path "models" -Recurse -Filter "*embed*.gguf" | ForEach-Object { $_.FullName })

if ($models.Count -eq 0) {
    Write-Host '  No embedding .gguf files found.'
    Write-Host '  Put embedding model in models\ with "embed" in filename.'
    exit 1
}

Write-Host "  Found $($models.Count) embedding model(s):"
for ($i = 0; $i -lt $models.Count; $i++) {
    $name = Split-Path $models[$i] -Leaf
    Write-Host "    [$($i+1)] $name"
}

Write-Host ""
$sel = Read-Host "  Select model [1-$($models.Count)]"
if (-not $sel) { exit 0 }

$idx = [int]$sel - 1
if ($idx -lt 0 -or $idx -ge $models.Count) {
    Write-Host "  Invalid selection"
    exit 1
}

$model = $models[$idx]
Write-Host ""
Write-Host "  Selected: $(Split-Path $model -Leaf)"

Write-Host ""
Write-Host "  GPU 层数 (NGL): 0=纯CPU, 99=全部GPU, 也可输入任意数字"
$ngl_in = Read-Host "  输入 NGL [99] (回车默认)"
if ($ngl_in -eq '') {
    $ngl = 99
} else {
    $ngl = [int]$ngl_in
}

$ctx_in = Read-Host "  CTX size [16384]"
$ctx = if ($ctx_in) { [int]$ctx_in } else { 16384 }

$port_in = Read-Host "  Port [8082]"
$port = if ($port_in) { [int]$port_in } else { 8082 }

# Firewall
& netsh advfirewall firewall add rule name="LLaMA Embedding $port" dir=in action=allow protocol=TCP localport=$port 2>$null

Write-Host ""
Write-Host "  Embedding API -> http://localhost:$port/v1/embeddings"
Write-Host "  Health Check -> http://localhost:$port/health"
Write-Host "  NGL=$ngl  CTX=$ctx"
Write-Host "  ============================================"
Write-Host ""

# Launch
$proc = Start-Process -FilePath ".\llama-server.exe" -ArgumentList @(
    '-m', $model,
    '-c', $ctx,
    '-ngl', $ngl,
    '--host', '0.0.0.0',
    '--port', $port,
    '--embeddings',
    '--metrics',
    '--api-key', $apiKey
) -NoNewWindow -Wait -PassThru

exit $proc.ExitCode