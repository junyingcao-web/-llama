# llama.cpp MTP Model Launcher (PowerShell)
# 手动选择主模型 + MTP Draft 模型，启用推测解码加速
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host ""
Write-Host "  ============================================"
Write-Host "    llama.cpp MTP Model Launcher"
Write-Host "    主模型 + MTP Draft  推测解码加速"
Write-Host "  ============================================"
Write-Host ""

# ── Read config ───────────────────────────────
$apiKey = 'sk-no-key-required'
$configPath = Join-Path $ScriptDir 'launcher_config.json'
$defaultNgl = 99
$defaultCtx = 16384
$defaultPort = 8080

if (Test-Path $configPath) {
    try {
        $config = Get-Content $configPath -Encoding UTF8 | ConvertFrom-Json
        if ($config.api_key)    { $apiKey = $config.api_key }
        if ($config.ngl)        { $defaultNgl = $config.ngl }
        if ($config.ctx)        { $defaultCtx = $config.ctx }
        if ($config.public_port) { $defaultPort = $config.public_port }
    } catch {}
}
Write-Host "  API Key: $apiKey"

# ── Scan all models ────────────────────────────
$modelsDir = Join-Path $ScriptDir 'models'
if (-not (Test-Path $modelsDir)) {
    Write-Host ""
    Write-Host "  [X] models\ folder not found"
    Read-Host "Press Enter to exit"
    exit 1
}

$allModels = @(Get-ChildItem -Path $modelsDir -Recurse -Filter '*.gguf' | ForEach-Object { $_.FullName })

if ($allModels.Count -eq 0) {
    Write-Host ""
    Write-Host "  [X] No .gguf files found"
    Read-Host "Press Enter to exit"
    exit 1
}

# ── Separate into main models and MTP drafts ───
$mainModels  = @()
$mtpDrafts   = @()

foreach ($f in $allModels) {
    $name = (Split-Path $f -Leaf).ToLower()
    if ($name -match '-mtp\b') {
        $mtpDrafts += $f
    } else {
        $mainModels += $f
    }
}

if ($mainModels.Count -eq 0) {
    Write-Host ""
    Write-Host "  [X] No main models found"
    Read-Host "Press Enter to exit"
    exit 1
}

# ── Step 1: Select main model ──────────────────
Write-Host ""
Write-Host "  ═══ Step 1: 选择主模型 ═══"
Write-Host ""

for ($i = 0; $i -lt $mainModels.Count; $i++) {
    $name = Split-Path $mainModels[$i] -Leaf
    $dir  = Split-Path (Split-Path $mainModels[$i] -Parent) -Leaf
    Write-Host ("    [{0}] {1}  [{2}]" -f ($i + 1), $name, $dir)
}

Write-Host ""
$sel = Read-Host "选择主模型 [1-$($mainModels.Count)]"
if (-not $sel) {
    Write-Host "  Cancelled"
    exit 0
}

$idx = [int]$sel - 1
if ($idx -lt 0 -or $idx -ge $mainModels.Count) {
    Write-Host "  Invalid selection"
    exit 1
}

$mainModel = $mainModels[$idx]
$mainName  = Split-Path $mainModel -Leaf
Write-Host ""
Write-Host "  主模型: $mainName"

# ── Step 2: Select MTP draft model ─────────────
$mtpModel = $null

if ($mtpDrafts.Count -gt 0) {
    Write-Host ""
    Write-Host "  ═══ Step 2: 选择 MTP Draft 模型 ═══"
    Write-Host ""

    for ($i = 0; $i -lt $mtpDrafts.Count; $i++) {
        $name = Split-Path $mtpDrafts[$i] -Leaf
        $dir  = Split-Path (Split-Path $mtpDrafts[$i] -Parent) -Leaf
        Write-Host ("    [{0}] {1}  [{2}]" -f ($i + 1), $name, $dir)
    }

    Write-Host ""
    Write-Host "    0 = 不使用 MTP Draft (纯主模型运行)"
    $sel2 = Read-Host "选择 MTP Draft 模型 [0-$($mtpDrafts.Count)]"

    if ($sel2 -and $sel2 -ne '0') {
        $idx2 = [int]$sel2 - 1
        if ($idx2 -ge 0 -and $idx2 -lt $mtpDrafts.Count) {
            $mtpModel = $mtpDrafts[$idx2]
            $mtpName  = Split-Path $mtpModel -Leaf
            Write-Host ""
            Write-Host "  MTP Draft: $mtpName"
        } else {
            Write-Host "  Invalid selection, no MTP draft will be used"
        }
    } else {
        Write-Host ""
        Write-Host "  [i] 不使用 MTP Draft，纯主模型运行"
    }
} else {
    Write-Host ""
    Write-Host "  [i] 未找到 MTP Draft 模型 (.gguf 含 -mtp)，纯主模型运行"
}

# ── NGL ───────────────────────────────────────
Write-Host ""
Write-Host "  --- GPU Layers (NGL) ---"
Write-Host "  0 = CPU only    99 = All GPU"
if ($mtpModel) {
    Write-Host "  注意: 主模型 + Draft 共用 GPU 显存"
}
$ngl_in = Read-Host "NGL [$defaultNgl]"
if ($ngl_in -eq '') { $ngl = $defaultNgl } else { $ngl = [int]$ngl_in }

# ── CTX ───────────────────────────────────────
Write-Host ""
Write-Host "  --- Context Size ---"
$ctx_in = Read-Host "CTX [$defaultCtx]"
if ($ctx_in -eq '') { $ctx = $defaultCtx } else { $ctx = [int]$ctx_in }

# ── Draft tokens (only if MTP selected) ────────
$draftN = 3
if ($mtpModel) {
    Write-Host ""
    Write-Host "  --- MTP Draft Tokens ---"
    Write-Host "  每次推测生成的 token 数 (1-10)"
    $draft_in = Read-Host "Draft N [3]"
    if ($draft_in -ne '') { $draftN = [int]$draft_in }
}

# ── Port ──────────────────────────────────────
Write-Host ""
$port_in = Read-Host "Port [$defaultPort]"
if ($port_in -eq '') { $port = $defaultPort } else { $port = [int]$port_in }

# ── Confirm ───────────────────────────────────
Write-Host ""
Write-Host "  ============================================"
Write-Host "    Ready to launch:"
Write-Host "  ============================================"
Write-Host "  主模型    : $mainName"
if ($mtpModel) {
    Write-Host "  MTP Draft : $(Split-Path $mtpModel -Leaf)"
    Write-Host "  Spec Type : draft-mtp"
    Write-Host "  Draft N   : $draftN"
} else {
    Write-Host "  MTP Draft : (无)"
}
Write-Host "  NGL       : $ngl"
Write-Host "  CTX       : $ctx"
Write-Host "  Port      : $port"
Write-Host "  API Key   : $apiKey"
Write-Host "  ============================================"
Write-Host ""
Read-Host "Press Enter to launch (Ctrl+C to cancel)"

# ── Firewall ──────────────────────────────────
& netsh advfirewall firewall add rule name="LLaMA MTP $port" dir=in action=allow protocol=TCP localport=$port 2>$null

# ── Build args ────────────────────────────────
Write-Host ""
Write-Host "  Starting on http://localhost:$port ..."
Write-Host "  ============================================"
Write-Host ""

$serverArgs = @(
    '-m', $mainModel,
    '-c', $ctx,
    '-ngl', $ngl,
    '--host', '0.0.0.0',
    '--port', $port,
    '--metrics',
    '--api-key', $apiKey
)

if ($mtpModel) {
    $serverArgs += '--spec-draft-model'
    $serverArgs += $mtpModel
    $serverArgs += '--spec-type'
    $serverArgs += 'draft-mtp'
    $serverArgs += '-ngld'
    $serverArgs += $ngl
    $serverArgs += '--spec-draft-n-max'
    $serverArgs += $draftN
}

$proc = Start-Process -FilePath '.\llama-server.exe' -ArgumentList $serverArgs -NoNewWindow -Wait -PassThru
exit $proc.ExitCode
