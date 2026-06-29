#!/usr/bin/env python3
"""
Llama AI Multi-Model Launcher + Unified Proxy
==============================================
一键扫描全部模型 → 多选 → 全部跑在一个端口下。

架构:
  用户 → :8080 (统一代理) → :10001 llama-server (模型1)
                            → :10002 llama-server (模型2)
                            → :10003 llama-server (模型3)

用法:
    python launcher.py                 # 交互模式
    python launcher.py --list          # 仅列出模型
"""

import os
import sys
import re
import json
import time
import socket
import threading
import subprocess
import http.server
import urllib.request
import urllib.error
from pathlib import Path
from collections import OrderedDict
from api_tools import parse_tool_call, execute, list_tools

# ── 编码 ───────────────────────────────────────────
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# ── 路径常量 ───────────────────────────────────────
BASE_DIR = Path(__file__).parent.resolve()
MODELS_DIR = BASE_DIR / 'models'
CONFIG_JSON = BASE_DIR / 'launcher_config.json'
SERVER_EXE = BASE_DIR / 'llama-server.exe'

# ── 默认配置 ───────────────────────────────────────
DEFAULT_CONFIG = {
    'ngl': 99,
    'ctx': 16384,
    'kv_cache_k': 'q8_0',
    'kv_cache_v': 'q8_0',
    'flash_attn': 1,
    'api_key': 'sk-no-key-required',
    'host': '127.0.0.1',
    'public_port': 8080,
    'backend_base_port': 10001,
    'last_models': [],
    'last_projectors': {},
    'last_drafts': {},
}

# ── 模型类型识别 ───────────────────────────────────
MODEL_TYPE_RULES = [
    ('shijue',       r'mmproj',                         'projector',  ''),
    ('qianru',       r'embedding|embed',                 'embedding',  '--embeddings'),
    ('',             r'mtp',                             'draft',      ''),         # MTP draft — 优先匹配
    ('duotai',       r'gemma',                           'vision',     '--mmproj'),
    ('tuxiang',      r'vl|vision|minicpm|llava|mtmd|gemini|gemma', 'vision', '--mmproj'),
    ('wenzi',        r'.',                               'text',       ''),
]

FILENAME_TYPE_HINTS = [
    (r'embedding|embed',   'embedding'),
    (r'mmproj',            'projector'),
    (r'vl|vision|llava|mtmd|minicpm|gemma', 'vision'),
]

TYPE_META = {
    'vision':    ('🎨', 'Vision'),
    'text':      ('💬', 'Text'),
    'embedding': ('📊', 'Embedding'),
    'projector': ('📷', 'Projector'),
    'draft':     ('⚡', 'MTP Draft'),
}

# ── 模型发现 ────────────────────────────────────────

def classify_model(filepath: Path) -> str:
    rel = str(filepath).lower()
    fname = filepath.name.lower()
    for dir_key, fname_re, mtype, _ in MODEL_TYPE_RULES:
        if dir_key in rel and re.search(fname_re, fname):
            return mtype
    for fname_re, mtype in FILENAME_TYPE_HINTS:
        if re.search(fname_re, fname):
            return mtype
    return 'text'


def scan_models() -> OrderedDict:
    results = OrderedDict()
    for k in ['vision', 'text', 'embedding', 'projector', 'draft']:
        results[k] = []
    if not MODELS_DIR.exists():
        return results
    for gguf_path in sorted(MODELS_DIR.rglob('*.gguf'), key=lambda p: p.name.lower()):
        mtype = classify_model(gguf_path)
        rel_path = str(gguf_path.relative_to(BASE_DIR))
        label = f"{gguf_path.name}  [{gguf_path.parent.name}]"
        results[mtype].append((label, rel_path))
    return results


def scan_runnable() -> list:
    """返回可运行的模型 (text + vision + embedding)"""
    by_type = scan_models()
    flat = []
    for mtype in ['vision', 'text', 'embedding']:
        for label, path in by_type.get(mtype, []):
            flat.append((mtype, label, path))
    return flat


def get_available_drafts() -> list:
    """返回所有可用的 MTP draft 模型列表"""
    by_type = scan_models()
    return by_type.get('draft', [])


def _detect_model_arch(model_path: str) -> str | None:
    """快速读取 GGUF 头获取模型架构"""
    try:
        with open(BASE_DIR / model_path, 'rb') as f:
            header = f.read(512)
        key = b'general.architecture'
        idx = header.find(key)
        if idx < 0 or idx < 8:
            return None
        # GGUF metadata: [uint64 key_len][key][uint32 val_type][uint64 val_len][val]
        key_len = int.from_bytes(header[idx - 8:idx], 'little')
        if key_len != len(key):
            return None
        # 跳过 key + value_type(4B) → 读 value_len
        pos = idx + key_len + 4
        if pos + 8 > len(header):
            return None
        val_len = int.from_bytes(header[pos:pos + 8], 'little')
        pos += 8
        if pos + val_len > len(header):
            return None
        return header[pos:pos + val_len].decode('utf-8', errors='replace')
    except Exception:
        return None


# ── 配置持久化 ─────────────────────────────────────

def load_config() -> dict:
    config = DEFAULT_CONFIG.copy()
    if CONFIG_JSON.exists():
        try:
            with open(CONFIG_JSON, 'r', encoding='utf-8') as f:
                config.update(json.load(f))
        except Exception:
            pass
    return config


def save_config(config: dict):
    with open(CONFIG_JSON, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


# ════════════════════════════════════════════════════
#  统一多模型代理 (Unified Multi-Model Proxy)
# ════════════════════════════════════════════════════

CORS_HEADERS = [
    ('Access-Control-Allow-Origin', '*'),
    ('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS, PATCH'),
    ('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With, Accept, Origin'),
    ('Access-Control-Allow-Credentials', 'true'),
    ('Access-Control-Max-Age', '86400'),
]


class UnifiedProxy(http.server.ThreadingHTTPServer):
    """多模型统一代理 — 一个端口，多个后端"""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, handler_class, registry: dict, api_key: str = ''):
        self.registry = registry    # {model_name: {url, type, ...}}
        self.api_key = api_key      # 自动注入给后端的 API key
        super().__init__(addr, handler_class)


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    """处理请求，根据 model 字段路由到对应后端"""

    @property
    def registry(self):
        return self.server.registry

    @property
    def api_key(self):
        return getattr(self.server, 'api_key', '')

    def _cors(self):
        for k, v in CORS_HEADERS:
            self.send_header(k, v)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/v1/models':
            self._handle_list_models()
        elif path == '/health':
            self._handle_health()
        else:
            self._proxy_to_first('GET')

    def do_POST(self):
        path = self.path.split('?')[0]
        body = self._read_body()

        # OpenAI 兼容端点
        if path in ('/v1/chat/completions', '/v1/completions', '/v1/embeddings'):
            self._route_by_model(body, path)
        else:
            self._proxy_to_first('POST', body)

    def _read_body(self) -> bytes:
        length = int(self.headers.get('Content-Length', 0))
        return self.rfile.read(length) if length else b''

    def _handle_list_models(self):
        """GET /v1/models — 列出所有可用模型"""
        models = []
        for name, info in self.registry.items():
            models.append({
                'id': name,
                'object': 'model',
                'owned_by': 'local',
                'type': info.get('type', 'text'),
            })
        resp = json.dumps({'object': 'list', 'data': models}, ensure_ascii=False)
        self._respond(200, resp)

    def _handle_health(self):
        """健康检查"""
        resp = json.dumps({
            'status': 'ok',
            'models': len(self.registry),
            'backends': {n: i['url'] for n, i in self.registry.items()},
        })
        self._respond(200, resp)

    def _route_by_model(self, body: bytes, endpoint: str):
        """根据请求中的 model 字段路由到对应后端"""
        try:
            req = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self._respond(400, json.dumps({'error': 'Invalid JSON'}))
            return

        model_name = req.get('model', '')

        # 查找匹配的后端
        target = None
        if model_name in self.registry:
            target = self.registry[model_name]
        else:
            # 模糊匹配
            for name, info in self.registry.items():
                if model_name.lower() in name.lower() or name.lower() in model_name.lower():
                    target = info
                    break
            # 按类型匹配
            if not target:
                if endpoint == '/v1/embeddings':
                    for name, info in self.registry.items():
                        if info.get('type') == 'embedding':
                            target = info
                            break
                if not target:
                    # 回退到第一个非 embedding 模型
                    for name, info in self.registry.items():
                        if info.get('type') != 'embedding':
                            target = info
                            break

        if not target:
            self._respond(404, json.dumps({
                'error': f'No model found for: {model_name}',
                'available': list(self.registry.keys()),
            }))
            return

        # ── 工具调用循环：chat/completions 时检测 tool_call 并执行 ──
        if endpoint == '/v1/chat/completions':
            self._chat_with_tools(req, target, body)
            return

        # 转发请求（非 chat 端点）
        try:
            url = f"{target['url']}{endpoint}"
            fwd_req = urllib.request.Request(url, data=body, method='POST')
            fwd_req.add_header('Content-Type', 'application/json')

            client_auth = self.headers.get('Authorization', '')
            if client_auth:
                fwd_req.add_header('Authorization', client_auth)
            elif self.api_key:
                fwd_req.add_header('Authorization', f'Bearer {self.api_key}')

            fwd_req.add_header('Accept', self.headers.get('Accept', 'application/json'))

            with urllib.request.urlopen(fwd_req, timeout=300) as resp:
                self.send_response(resp.status)
                self._cors()
                for k, v in resp.headers.items():
                    if k.lower() not in ('server', 'date', 'transfer-encoding'):
                        self.send_header(k, v)
                self.end_headers()
                chunked = resp.headers.get('Transfer-Encoding', '').lower() == 'chunked'
                if chunked:
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    self.wfile.write(resp.read())

        except urllib.error.HTTPError as e:
            self.send_response(e.code)
            self._cors()
            self.end_headers()
            try:
                self.wfile.write(e.read())
            except Exception:
                pass
        except Exception as e:
            self._respond(502, json.dumps({
                'error': 'Backend unavailable',
                'message': str(e),
                'target': target['url'],
            }))

    def _forward(self, target: dict, body: bytes) -> bytes:
        """发送请求到后端，返回响应体"""
        url = target['url'] + '/v1/chat/completions'
        fwd_req = urllib.request.Request(url, data=body, method='POST')
        fwd_req.add_header('Content-Type', 'application/json')
        client_auth = self.headers.get('Authorization', '')
        if client_auth:
            fwd_req.add_header('Authorization', client_auth)
        elif self.api_key:
            fwd_req.add_header('Authorization', f'Bearer {self.api_key}')
        fwd_req.add_header('Accept', 'application/json')
        with urllib.request.urlopen(fwd_req, timeout=300) as resp:
            return resp.read()

    def _chat_with_tools(self, req: dict, target: dict, body: bytes):
        """带工具调用循环的 chat/completions 处理"""
        tools = list_tools()
        if tools and not req.get('stream'):
            # 注入工具定义到请求
            req['tools'] = tools
            body = json.dumps(req, ensure_ascii=False).encode('utf-8')

        max_loops = 5
        for loop in range(max_loops):
            try:
                resp_bytes = self._forward(target, body)
                resp_json = json.loads(resp_bytes)
            except Exception as e:
                self._respond(502, json.dumps({'error': f'Backend error: {e}'}, ensure_ascii=False))
                return

            # 提取模型回复文本
            choices = resp_json.get('choices', [])
            if not choices:
                self._respond(200, resp_bytes)
                return

            msg = choices[0].get('message', {})
            content = msg.get('content', '')
            tool_calls = msg.get('tool_calls', [])

            # 优先用原生 tool_calls，否则从 content 里解析 Gemma4 格式
            if not tool_calls and content:
                name, args = parse_tool_call(content)
                if name:
                    tool_calls = [{'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False)}}]

            if not tool_calls:
                # 没有工具调用，直接返回
                self.send_response(200)
                self._cors()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(resp_bytes)
                return

            # 执行工具调用
            for tc in tool_calls:
                fn = tc.get('function', {})
                tn = fn.get('name', '')
                ta = fn.get('arguments', '{}')
                if isinstance(ta, str):
                    try:
                        ta = json.loads(ta)
                    except json.JSONDecodeError:
                        ta = {}

                result = execute(tn, ta)
                print(f"\n  🔧 [tool] {tn}({json.dumps(ta, ensure_ascii=False)}) → {result[:200]}")

                # 追加到消息历史
                req.setdefault('messages', []).append({
                    'role': 'assistant',
                    'content': None,
                    'tool_calls': [{'id': f'call_{loop}', 'type': 'function',
                                    'function': {'name': tn, 'arguments': json.dumps(ta, ensure_ascii=False)}}],
                })
                req['messages'].append({
                    'role': 'tool',
                    'tool_call_id': f'call_{loop}',
                    'name': tn,
                    'content': result,
                })

            body = json.dumps(req, ensure_ascii=False).encode('utf-8')
            print(f"  🔄 [tool] loop {loop + 1}/{max_loops}")

        # 超过最大循环
        self._respond(200, json.dumps({
            'choices': [{'message': {'role': 'assistant',
                         'content': '⚠️ 工具调用超过最大次数，请手动处理。'}}]
        }, ensure_ascii=False))

    def _proxy_to_first(self, method: str, body: bytes = None):
        """没有 model 字段时，转发到第一个可用后端"""
        if not self.registry:
            self._respond(503, json.dumps({'error': 'No backends available'}))
            return

        # 优先用第一个非 embedding 模型
        target = None
        for name, info in self.registry.items():
            if info.get('type') != 'embedding':
                target = info
                break
        if not target:
            target = list(self.registry.values())[0]

        try:
            url = target['url'] + self.path
            fwd_req = urllib.request.Request(url, data=body, method=method)
            fwd_req.add_header('Content-Type', self.headers.get('Content-Type', 'application/json'))

            client_auth = self.headers.get('Authorization', '')
            if client_auth:
                fwd_req.add_header('Authorization', client_auth)
            elif self.api_key:
                fwd_req.add_header('Authorization', f'Bearer {self.api_key}')

            with urllib.request.urlopen(fwd_req, timeout=300) as resp:
                self.send_response(resp.status)
                self._cors()
                for k, v in resp.headers.items():
                    if k.lower() not in ('server', 'date', 'transfer-encoding'):
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(resp.read())
        except Exception as e:
            self._respond(502, json.dumps({'error': str(e)}))

    def _respond(self, code: int, body: str):
        self.send_response(code)
        self._cors()
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(body.encode('utf-8'))

    def log_message(self, format, *args):
        print(f"  [{self.command}] {args[0]} {args[1]} {args[2]}")


# ════════════════════════════════════════════════════
#  后端管理
# ════════════════════════════════════════════════════

class BackendManager:
    """管理多个 llama-server 后端进程"""

    def __init__(self, config: dict):
        self.config = config
        self.processes = []          # [(model_name, mtype, port, process)]
        self.registry = OrderedDict()  # {model_name: {url, type, path}}

    def launch(self, selections: list, projectors: dict, draft_pairs: dict = None):
        """
        并行启动所有后端 — 全部同时加载，不等前一个完成。
        selections: [(mtype, label, path), ...]
        projectors: {model_path: projector_path}
        draft_pairs: {model_path: draft_model_path}
        """
        if draft_pairs is None:
            draft_pairs = {}
        port = self.config['backend_base_port']

        # ── 第一步：同时启动所有后端进程 ──
        pending = []  # [(model_name, mtype, port, proc)]
        for mtype, label, path in selections:
            model_name = Path(path).stem
            model_name = re.sub(r'[-.][QI][Q0-9][-_]\w+$', '', model_name)
            model_name = re.sub(r'[-.]f16$|[-.]f32$|[-.]Q\d[_K]_[\w.]+$', '', model_name)

            proj = projectors.get(path, '')
            if mtype == 'vision' and not proj:
                print(f"  ⚠️  {model_name}: 视觉模型缺少投影仪，按纯文本加载")

            # 自动检测模型架构，启用对应功能
            arch = _detect_model_arch(path)
            if arch:
                print(f"  🔍 {model_name}: 检测到架构 {arch}")

            # KV cache: 关 FA 时必须用 f16，否则量化会报错
            kv_k = self.config['kv_cache_k']
            kv_v = self.config['kv_cache_v']
            if not self.config['flash_attn'] and kv_v != 'f16':
                print(f"  ⚠️  关 FA 不能用量化 KV cache，{kv_k}/{kv_v} → f16/f16")
                kv_k = 'f16'
                kv_v = 'f16'

            cmd = [
                str(SERVER_EXE),
                '-m', path,
                '-c', str(self.config['ctx']),
                '-ngl', str(self.config['ngl']),
                '--host', self.config['host'],
                '--port', str(port),
                '-ctk', kv_k,
                '-ctv', kv_v,
                '--flash-attn', 'on' if self.config['flash_attn'] else 'off',
                '--metrics',
                '--api-key', self.config['api_key'],
            ]

            # Gemma4 assistant 系列自动启用 reasoning (thinking) 模式
            if arch and 'gemma4-assistant' in arch:
                cmd += ['--reasoning', 'on']
                print(f"  🧠 {model_name}: 自动启用 reasoning 模式")
            if proj:
                cmd += ['--mmproj', proj]
            draft = draft_pairs.get(path, '')
            if draft:
                cmd += ['--spec-draft-model', draft, '--spec-type', 'draft-mtp',
                        '-ngld', '0']  # draft 跑 CPU，避免 CUDA fattn crash
            if mtype == 'embedding':
                cmd.append('--embeddings')

            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(BASE_DIR),
                    stdout=None,
                    stderr=None,
                )
                pending.append((model_name, mtype, port, proc, cmd))
                self.registry[model_name] = {
                    'url': f'http://127.0.0.1:{port}',
                    'type': mtype,
                    'path': path,
                }
                port += 1
            except Exception as e:
                print(f"  ❌ 启动失败 [{model_name}]: {e}")

        if not pending:
            return self.registry

        # ── 第二步：等待就绪，崩溃自动重试（关 FA）──
        n = len(pending)
        print(f"\n  ⏳ 加载 {n} 个模型...")
        print()

        for attempt in range(2):
            ready = {name: False for name, _, _, _, _ in pending}
            crashed = {name: False for name, _, _, _, _ in pending}
            lock = threading.Lock()
            start_time = time.time()

            def wait_one(name, url, mtype, proc):
                for i in range(600):
                    rc = proc.poll()
                    if rc is not None and rc != 0:
                        with lock:
                            crashed[name] = True
                        return
                    try:
                        r = urllib.request.urlopen(url, timeout=3)
                        if r.status == 200:
                            d = json.loads(r.read())
                            if d.get('status') in ('ok', 'ready'):
                                elapsed = int(time.time() - start_time)
                                icon = TYPE_META.get(mtype, ('❓', ''))[0]
                                with lock:
                                    ready[name] = True
                                    print(f"\n  {icon} {name} ✓ 就绪 ({elapsed}s)")
                                return
                    except Exception:
                        pass
                    if i % 15 == 0 and i > 0:
                        with lock:
                            print(f"    . 加载中... ({i}s)", end='\r')
                    time.sleep(1)
                with lock:
                    print(f"\n  {TYPE_META.get(mtype, ('❓', ''))[0]} {name} 超时")

            threads = []
            for name, mtype, port, proc, _cmd in pending:
                url = f'http://{self.config["host"]}:{port}/health'
                t = threading.Thread(target=wait_one, args=(name, url, mtype, proc), daemon=True)
                t.start()
                threads.append(t)

            for t in threads:
                while t.is_alive():
                    t.join(timeout=1)

            ready_count = sum(1 for v in ready.values() if v)
            crash_count = sum(1 for v in crashed.values() if v)
            print(f"\n  ✅ {ready_count}/{n} 就绪" + (f"  💥 {crash_count} 崩溃" if crash_count else ""))

            if crash_count == 0 or attempt > 0 or not self.config['flash_attn']:
                break

            # 崩溃 + FA 开着 → 自动关 FA 重试
            print(f"\n  🔄 CUDA 崩溃，自动关 FA 重试...")
            self.config['flash_attn'] = 0
            new_pending = []
            for name, mtype, port, proc, cmd in pending:
                if crashed.get(name):
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                    new_cmd = []
                    skip_next = False
                    for arg in cmd:
                        if arg == '--flash-attn':
                            skip_next = True  # 跳过 --flash-attn 和它的值
                            continue
                        if skip_next:
                            skip_next = False
                            continue
                        if arg in ('-ctk', '-ctv'):
                            new_cmd.append(arg)
                            new_cmd.append('f16')
                            skip_next = True
                            continue
                        new_cmd.append(arg)
                    print(f"  🔄 重启 {name} (FA=off, KV=f16)...")
                    try:
                        new_proc = subprocess.Popen(new_cmd, cwd=str(BASE_DIR),
                                                    stdout=None, stderr=None)
                        new_pending.append((name, mtype, port, new_proc, new_cmd))
                    except Exception as e:
                        print(f"  ❌ 重试 [{name}]: {e}")
                else:
                    new_pending.append((name, mtype, port, proc, cmd))
            pending = new_pending
            if not pending:
                break

        # 注册存活进程，清理死进程的 registry
        dead_names = []
        for name, mtype, port, proc, _cmd in pending:
            if proc.poll() is None:
                self.processes.append((name, mtype, port, proc))
            else:
                dead_names.append(name)
        for name in dead_names:
            self.registry.pop(name, None)

        if not self.processes:
            print("  ❌ 所有模型加载失败")
            self.registry.clear()
        elif dead_names:
            print(f"  ⚠️  {', '.join(dead_names)} 加载失败")
        return self.registry

    def shutdown(self):
        """停止所有后端"""
        for name, mtype, port, proc in self.processes:
            try:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
            except Exception:
                pass
        self.processes.clear()
        self.registry.clear()

    def check_alive(self) -> dict:
        """检查后端存活状态"""
        status = {}
        for name, mtype, port, proc in self.processes:
            poll = proc.poll()
            status[name] = {
                'alive': poll is None,
                'port': port,
                'type': mtype,
                'exit_code': poll,
            }
        return status


# ════════════════════════════════════════════════════
#  UI / 交互
# ════════════════════════════════════════════════════

def print_banner():
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║    🦙  Llama Multi-Model Unified Launcher    ║")
    print("  ║         all models → one port :8080          ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()


def show_models(config: dict):
    """显示模型列表，返回 (index_map, projectors, draft_list)"""
    by_type = scan_models()
    runnable = scan_runnable()
    projectors = by_type.get('projector', [])
    draft_list = get_available_drafts()

    # 预计算 MTP 候选匹配（仅用于显示提示，不做强制绑定）
    mtp_hints = set()
    for _dlbl, dpath in draft_list:
        dstem = Path(dpath).stem.lower().strip()
        base_stem = re.sub(r'-mtp\b', '', dstem)
        for _blbl, bpath in [(l, p) for t, l, p in runnable if t in ('vision', 'text', 'embedding')]:
            if Path(bpath).stem.lower() == base_stem:
                mtp_hints.add(bpath)
                break

    idx = 0
    index_map = {}
    last_models = config.get('last_models', [])
    last_drafts = config.get('last_drafts', {})

    if draft_list:
        cnt = len(draft_list)
        draft_names = ", ".join(Path(p).name[:30] for _, p in draft_list)
        print(f"  ⚡ MTP Draft 模型: {cnt} 个 ({draft_names})")
        print()

    type_order = [
        ('vision',    '🎨 多模态视觉模型 (Vision) — 需配投影仪'),
        ('text',      '💬 纯文本模型 (Text/Chat)'),
        ('embedding', '📊 嵌入模型 (Embedding)'),
    ]

    for mtype, desc in type_order:
        items = [(l, p) for t, l, p in runnable if t == mtype]
        if not items:
            continue
        print(f"  {desc}:")
        for label, path in items:
            idx += 1
            index_map[idx] = (mtype, path)
            markers = []
            if path in last_models:
                markers.append("◆")
            if path in last_drafts:
                markers.append("⚡")
            elif path in mtp_hints:
                markers.append("⚡?")
            marker = " " + " ".join(markers) if markers else ""
            print(f"    [{idx:2d}] {label}{marker}")
        print()

    return index_map, projectors, draft_list


def interactive():
    config = load_config()
    print_banner()

    # ── 扫描 ──
    runnable = scan_runnable()
    index_map, projectors, draft_list = show_models(config)
    total = len(index_map)

    if total == 0:
        print(f"  ❌ 未找到任何模型！请将 .gguf 放入 {MODELS_DIR}")
        input("\n  按回车退出...")
        return

    # 模型变化检测
    current = set(p for _, p in index_map.values())
    known = set(config.get('last_models', []))
    if current - known:
        print(f"  🆕 新模型: {len(current - known)} 个")
    if known - current:
        print(f"  🗑  已移除: {len(known - current)} 个")

    # ── 选择 ──
    last_nums = []
    for lm in config.get('last_models', []):
        for n, (_, p) in index_map.items():
            if p == lm:
                last_nums.append(str(n))
                break
    if last_nums:
        print(f"  上次: [{','.join(last_nums)}]  (回车=复用)")

    print(f"  多选: 1,3,5  范围: 1-3  all=全部")
    sel = input(f"\n  选择模型 [1-{total}]: ").strip()

    if not sel and last_nums:
        selected_nums = [int(x) for x in last_nums]
    elif sel.lower() == 'all':
        selected_nums = list(range(1, total + 1))
    else:
        selected_nums = []
        for part in re.split(r'[,，\s]+', sel):
            part = part.strip()
            if '-' in part:
                try:
                    a, b = part.split('-', 1)
                    selected_nums.extend(range(int(a), int(b) + 1))
                except Exception:
                    pass
            elif part.isdigit():
                n = int(part)
                if 1 <= n <= total:
                    selected_nums.append(n)

    selected_nums = sorted(set(selected_nums))
    if not selected_nums:
        print("  未选择任何模型。")
        return

    selections = [(index_map[n][0], '', index_map[n][1]) for n in selected_nums]
    # 补 label
    for i, n in enumerate(selected_nums):
        mtype, path = index_map[n]
        name = Path(path).name
        selections[i] = (mtype, f"{name} [{Path(path).parent.name}]", path)

    print(f"\n  ✅ 已选 {len(selections)} 个模型:")
    for mtype, label, path in selections:
        icon = TYPE_META.get(mtype, ('❓', ''))[0]
        print(f"    {icon} {label}")

    # ── 投影仪配对 ──
    selected_projectors = {}
    for mtype, label, path in selections:
        if mtype == 'vision' and projectors:
            print(f"\n  🎨 视觉模型需要投影仪: {Path(path).name}")
            # 显示投影仪列表
            pmap = {}
            for pi, (plabel, ppath) in enumerate(projectors, 1):
                pmap[pi] = ppath
                print(f"    [{pi}] {plabel}")
            # 智能匹配
            auto_pi = None
            model_stem = Path(path).stem.lower()
            for pi, ppath in pmap.items():
                proj_stem = Path(ppath).stem.lower()
                # 提取模型族名 (如 Qwen3VL)
                family = model_stem.split('-')[0].lower()
                if family and family in proj_stem:
                    auto_pi = pi
                    break
            if auto_pi:
                print(f"    → 自动匹配: [{auto_pi}]")
                ps = input(f"    选投影仪 [1-{len(pmap)}] (回车确认/0跳过): ").strip()
                if not ps:
                    selected_projectors[path] = pmap[auto_pi]
                elif ps.isdigit() and 1 <= int(ps) <= len(pmap):
                    selected_projectors[path] = pmap[int(ps)]
            else:
                ps = input(f"    选投影仪 [1-{len(pmap)}] (0跳过): ").strip()
                if ps.isdigit() and 1 <= int(ps) <= len(pmap):
                    selected_projectors[path] = pmap[int(ps)]

    # ── MTP Draft 配对 ──
    selected_drafts = {}
    if draft_list:
        # 检测 Gemma4 + MTP 组合的已知 CUDA bug
        for mtype, label, path in selections:
            arch = _detect_model_arch(path)
            if arch and 'gemma4' in arch:
                print(f"\n  ⚠️  警告: Gemma4 + MTP Draft 在 b9803 上有 CUDA crash 风险")
                print(f"     (Flash Attention 与推测解码内核冲突)")
                print(f"     建议跳过 MTP Draft，模型本身加载不受影响")
                break
        for mtype, label, path in selections:
            print(f"\n  ⚡ 配 MTP Draft? → {Path(path).name}")
            dmap = {}
            for di, (dlbl, dpath) in enumerate(draft_list, 1):
                dmap[di] = dpath
                print(f"    [{di}] {dlbl}")
            # 智能提示：用文件名前缀匹配
            auto_di = None
            model_stem = Path(path).stem.lower().strip()
            for di, dpath in dmap.items():
                dstem = Path(dpath).stem.lower().strip()
                if re.sub(r'-mtp\b', '', dstem) == model_stem:
                    auto_di = di
                    break
            if auto_di:
                print(f"    → 候选匹配: [{auto_di}]")
                ds = input(f"    选 Draft [1-{len(dmap)}] (回车确认/0跳过): ").strip()
                if not ds:
                    selected_drafts[path] = dmap[auto_di]
                elif ds.isdigit() and 1 <= int(ds) <= len(dmap):
                    selected_drafts[path] = dmap[int(ds)]
            else:
                ds = input(f"    选 Draft [1-{len(dmap)}] (0跳过): ").strip()
                if ds.isdigit() and 1 <= int(ds) <= len(dmap):
                    selected_drafts[path] = dmap[int(ds)]
        if selected_drafts:
            print(f"\n  ⚡ 已配 {len(selected_drafts)} 个 MTP Draft")
        else:
            print(f"\n  ⚡ 未启用 MTP Draft")

    # ── 设置 ──
    print(f"\n  ═══ 参数设置 (回车=保持当前值) ═══")
    print(f"  当前: NGL={config['ngl']}  CTX={config['ctx']}  "
          f"KV={config['kv_cache_k']}/{config['kv_cache_v']}  FA={config['flash_attn']}")

    # GPU 层数 — 直接输入条
    ngl_in = input(f"\n  GPU 层数 NGL [{config['ngl']}] (0=纯CPU, 99=全部GPU): ").strip()
    if ngl_in:
        try:
            config['ngl'] = int(ngl_in)
        except ValueError:
            pass

    # 上下文大小
    ctx_in = input(f"  上下文 CTX [{config['ctx']}]: ").strip()
    if ctx_in:
        try:
            config['ctx'] = int(ctx_in)
        except ValueError:
            pass

    # Flash Attention
    fa_in = input(f"  Flash Attention [{'on' if config['flash_attn'] else 'off'}] (1=开/0=关): ").strip()
    if fa_in == '0':
        config['flash_attn'] = 0
        print("  ⚠️  Flash Attention 已关闭 (避免 CUDA crash)")
    elif fa_in == '1':
        config['flash_attn'] = 1

    # 快捷预设
    print(f"\n  快捷预设: [1] CPU纯 (NGL=0 CTX=8192)  [2] GPU全 (NGL=99 CTX=16384)  [回车] 跳过")
    preset = input("  选: ").strip()
    if preset == '1':
        config['ngl'] = 0
        config['ctx'] = 8192
    elif preset == '2':
        config['ngl'] = 99
        config['ctx'] = 16384

    # API Key
    print(f"\n  API Key 当前: {config.get('api_key', '(未设置)')}")
    new_key = input("  新 API Key (回车保持): ").strip()
    if new_key:
        config['api_key'] = new_key

    # 后端端口（Web UI 所在）
    backend_in = input(f"\n  后端端口(Web UI) [{config['backend_base_port']}]: ").strip()
    if backend_in:
        try:
            config['backend_base_port'] = int(backend_in)
        except ValueError:
            pass

    # 代理端口（多模型时用，单模型直接访问后端即可）
    if len(selections) > 1:
        proxy_in = input(f"  代理端口 [{config['public_port']}] (0=跳过代理): ").strip()
        if proxy_in:
            try:
                config['public_port'] = int(proxy_in)
            except ValueError:
                pass
        elif proxy_in == '0':
            config['public_port'] = 0
    else:
        config['public_port'] = 0

    # 保存
    config['last_models'] = [p for _, _, p in selections]
    config['last_projectors'] = selected_projectors
    config['last_drafts'] = selected_drafts
    save_config(config)

    # ── 启动后端 ──
    print(f"\n  ═══ 启动服务 ═══")
    manager = BackendManager(config)
    registry = manager.launch(selections, selected_projectors, selected_drafts)

    if not registry:
        print("  ❌ 没有成功启动任何后端")
        return

    use_proxy = config['public_port'] > 0

    if use_proxy:
        public_port = config['public_port']
        while True:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(1)
                s.bind(('0.0.0.0', public_port))
                s.close()
                break
            except OSError:
                print(f"  ⚠️  端口 {public_port} 被占用，尝试 {public_port + 1}...")
                public_port += 1

        if public_port != config['public_port']:
            config['public_port'] = public_port
            save_config(config)

    # ── 输出信息 ──
    backend_port = config['backend_base_port']
    backend_host = config['host']

    if use_proxy:
        print(f"\n  🌐 统一代理 → http://0.0.0.0:{public_port}")
    print()
    tool_count = len(list_tools())
    print("  ╔══════════════════════════════════════════════╗")
    print(f"  ║  ✅ 全部就绪 — {len(registry)} 个模型  🔧{tool_count} 个工具  ║")
    print("  ╠══════════════════════════════════════════════╣")
    if use_proxy:
        print(f"  ║  🌐 代理:   http://localhost:{public_port}/v1        ║")
    for name, info in registry.items():
        icon = TYPE_META.get(info['type'], ('❓', ''))[0]
        port = info['url'].split(':')[-1]
        print(f"  ║  {icon} {name}")
        print(f"  ║     API:  http://localhost:{port}/v1")
        print(f"  ║     UI:   http://localhost:{port}")
    print("  ╠══════════════════════════════════════════════╣")
    print("  ║  按 Ctrl+C 停止所有服务                     ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()

    # ── 防火墙 ──
    if sys.platform == 'win32':
        for port in set([int(info['url'].split(':')[-1]) for info in registry.values()]):
            try:
                subprocess.run(
                    ['netsh', 'advfirewall', 'firewall', 'add', 'rule',
                     f'name=LLaMA Server {port}', 'dir=in', 'action=allow',
                     'protocol=TCP', f'localport={port}'],
                    capture_output=True, timeout=5,
                )
            except Exception:
                pass
        if use_proxy:
            try:
                subprocess.run(
                    ['netsh', 'advfirewall', 'firewall', 'add', 'rule',
                     f'name=LLaMA Proxy {public_port}', 'dir=in', 'action=allow',
                     'protocol=TCP', f'localport={public_port}'],
                    capture_output=True, timeout=5,
                )
            except Exception:
                pass

    # ── 代理/等待 ──
    def shutdown():
        print("\n  🛑 正在停止所有服务...")
        if use_proxy:
            proxy.shutdown()
        manager.shutdown()
        print("  ✅ 已停止")

    if use_proxy:
        proxy = UnifiedProxy(
            ('0.0.0.0', public_port),
            ProxyHandler,
            registry,
            api_key=config['api_key'],
        )
        try:
            proxy.serve_forever()
        except KeyboardInterrupt:
            shutdown()
    else:
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            shutdown()


# ════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════

def cmd_list():
    print_banner()
    config = load_config()
    show_models(config)


def main():
    os.chdir(str(BASE_DIR))

    if '--list' in sys.argv or '-l' in sys.argv:
        cmd_list()
        return

    interactive()


if __name__ == '__main__':
    main()
