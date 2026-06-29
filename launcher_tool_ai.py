#!/usr/bin/env python3
"""
外部 AI API 代理启动器
========================
不加载本地模型 — 对话直接转发到外部 AI API（DeepSeek / OpenAI / 任何兼容接口）

用法：
    python launcher_tool_ai.py

配置：
    编辑 tools_config.json，填入 API 地址和 Key
    启动后在 Web UI 中直接对话，自动路由到外部 AI
"""

import os
import sys
import re
import json
import time
import mimetypes
import threading
import http.server
import urllib.request
import urllib.error
from pathlib import Path

if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

BASE_DIR = Path(__file__).parent.resolve()
CONFIG_FILE = BASE_DIR / 'tools_config.json'

CORS_HEADERS = [
    ('Access-Control-Allow-Origin', '*'),
    ('Access-Control-Allow-Methods', 'GET, POST, OPTIONS'),
    ('Access-Control-Allow-Headers', 'Content-Type, Authorization'),
    ('Access-Control-Allow-Credentials', 'true'),
]


# ════════════════════════════════════════════════════
#  外部 AI 代理
# ════════════════════════════════════════════════════

class AIProxy(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, handler_class, endpoints: list[dict]):
        self.endpoints = endpoints  # [{name, api_base, api_key, model}]
        super().__init__(addr, handler_class)


class ProxyHandler(http.server.BaseHTTPRequestHandler):

    @property
    def endpoints(self):
        return self.server.endpoints

    def _cors(self):
        for k, v in CORS_HEADERS:
            self.send_header(k, v)

    def _read_body(self) -> bytes:
        length = int(self.headers.get('Content-Length', 0))
        return self.rfile.read(length) if length else b''

    def _respond(self, code: int, body: str, content_type='application/json'):
        self.send_response(code)
        self._cors()
        self.send_header('Content-Type', content_type)
        self.end_headers()
        self.wfile.write(body.encode('utf-8'))

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')
        self.end_headers()

    def do_GET(self):
        path = self.path.split('?')[0]

        if path == '/v1/models':
            models = []
            for ep in self.endpoints:
                models.append({'id': ep['model'], 'object': 'model', 'owned_by': ep['name']})
            self._respond(200, json.dumps({'object': 'list', 'data': models}, ensure_ascii=False))

        elif path == '/health':
            self._respond(200, json.dumps({
                'status': 'ok',
                'endpoints': len(self.endpoints),
                'models': [ep['model'] for ep in self.endpoints],
            }, ensure_ascii=False))

        elif any(x in path for x in ('/slots', '/models/sse', '/models/load', '/models/unload')):
            self._respond(200, json.dumps({'status': 'ok'}, ensure_ascii=False))

        elif '/v1/tokenize' in path or '/tokenize' in path or '/token' in path:
            self._respond(200, json.dumps({'tokens': []}, ensure_ascii=False))

        else:
            self._serve_static(path)

    def do_POST(self):
        body = self._read_body()
        path = self.path.split('?')[0]

        # 所有聊天/补全请求都转发到外部 AI
        if any(x in path for x in ('chat/completions', 'completions', '/completion', '/chat')):
            self._chat(body)
        elif 'embeddings' in path:
            self._forward_api('/v1/embeddings', body)
        elif any(x in path for x in ('/tokenize', '/detokenize', '/infill', '/token')):
            self._respond(200, json.dumps({'tokens': []}, ensure_ascii=False))
        elif '/slots' in path:
            self._respond(200, json.dumps([{'id': 0, 'state': 0}], ensure_ascii=False))
        elif '/models/load' in path or '/models/unload' in path or '/models/sse' in path:
            self._respond(200, json.dumps({'status': 'ok'}, ensure_ascii=False))
        else:
            print(f"  [404] POST {path}")
            self._respond(404, json.dumps({'error': f'Unknown: {path}'}, ensure_ascii=False))

    def _chat(self, body: bytes):
        """转发对话到外部 AI API"""
        try:
            req = json.loads(body)
        except json.JSONDecodeError:
            self._respond(400, json.dumps({'error': 'Invalid JSON'}, ensure_ascii=False))
            return

        model_name = req.get('model', '')
        is_stream = req.get('stream', False)

        # 匹配 endpoint
        ep = None
        if model_name:
            for e in self.endpoints:
                if model_name.lower() in e['model'].lower():
                    ep = e
                    break
        if not ep:
            ep = self.endpoints[0]  # 默认第一个

        # 构建转发请求
        fwd = {
            'model': ep['model'],
            'messages': req.get('messages', []),
            'temperature': req.get('temperature', 0.7),
            'max_tokens': req.get('max_tokens', 4096),
            'stream': is_stream,
        }

        if req.get('tools'):
            fwd['tools'] = req['tools']

        try:
            fwd_req = urllib.request.Request(
                ep['api_base'],
                data=json.dumps(fwd, ensure_ascii=False).encode('utf-8'),
                method='POST',
            )
            fwd_req.add_header('Content-Type', 'application/json')
            fwd_req.add_header('Authorization', f'Bearer {ep["api_key"]}')

            with urllib.request.urlopen(fwd_req, timeout=120) as resp:
                if is_stream:
                    self.send_response(200)
                    self._cors()
                    self.send_header('Content-Type', 'text/event-stream')
                    self.end_headers()
                    while True:
                        chunk = resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    self.send_response(200)
                    self._cors()
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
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
            self._respond(502, json.dumps({'error': f'AI API error: {e}'}, ensure_ascii=False))

    def _forward_api(self, endpoint: str, body: bytes):
        """转发 embedding 等非聊天请求"""
        if not self.endpoints:
            self._respond(503, json.dumps({'error': 'No endpoint configured'}, ensure_ascii=False))
            return
        ep = self.endpoints[0]
        try:
            url = ep['api_base'].replace('/chat/completions', endpoint)
            fwd_req = urllib.request.Request(url, data=body, method='POST')
            fwd_req.add_header('Content-Type', 'application/json')
            fwd_req.add_header('Authorization', f'Bearer {ep["api_key"]}')
            with urllib.request.urlopen(fwd_req, timeout=60) as resp:
                self.send_response(resp.status)
                self._cors()
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(resp.read())
        except Exception as e:
            self._respond(502, json.dumps({'error': str(e)}, ensure_ascii=False))

    def _serve_static(self, path: str):
        """提供 Web UI 静态文件，API 路径返回 JSON 错误不返回 HTML"""
        # API 路径不走静态文件
        if path.startswith('/v1/') or path in ('/health', '/slots', '/tokenize',
                                                '/detokenize', '/infill', '/completion'):
            self._respond(404, json.dumps({'error': f'Not found: {path}'}, ensure_ascii=False))
            return

        if path == '/' or path == '':
            path = '/index.html'

        file_path = BASE_DIR / path.lstrip('/')
        if not file_path.exists() or not file_path.is_file():
            file_path = BASE_DIR / 'index.html'
            if not file_path.exists():
                self._respond(404, json.dumps({'error': 'Not found'}, ensure_ascii=False))
                return

        content_type = mimetypes.guess_type(str(file_path))[0] or 'application/octet-stream'
        try:
            with open(file_path, 'rb') as f:
                data = f.read()
            self.send_response(200)
            self._cors()
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:
            self._respond(500, json.dumps({'error': str(e)}, ensure_ascii=False))

    def log_message(self, format, *args):
        print(f"  [{self.command}] {args[0]} {args[1]} {args[2]}")


# ════════════════════════════════════════════════════
#  主逻辑
# ════════════════════════════════════════════════════

def load_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def resolve_value(value: str, api_keys: dict) -> str:
    """替换 ${keys.xxx} 模板"""
    for k, v in api_keys.items():
        value = value.replace(f'${{keys.{k}}}', str(v))
    return value


def main():
    os.chdir(str(BASE_DIR))

    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║  🤖 外部 AI API 代理                          ║")
    print("  ║  对话直接转发到 OpenAI 兼容 API                ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()

    cfg = load_config()
    api_keys = cfg.get('api_keys', {})
    tools_cfg = cfg.get('tools', [])

    # 收集所有 ai_chat 类型的 endpoint
    endpoints = []
    for t in tools_cfg:
        if t.get('type') != 'ai_chat':
            continue
        ep = {
            'name': t.get('name', ''),
            'api_base': resolve_value(t.get('api_base', ''), api_keys),
            'api_key': resolve_value(t.get('api_key', ''), api_keys),
            'model': t.get('model', 'gpt-3.5-turbo'),
            'description': t.get('description', ''),
        }
        endpoints.append(ep)

    if not endpoints:
        print("  ⚠️  未配置外部 AI API")
        print()
        print("  请在 tools_config.json 的 tools 中配置 ai_chat 类型:")
        print('  {')
        print('    "type": "ai_chat",')
        print('    "api_base": "https://api.openai.com/v1/chat/completions",')
        print('    "api_key": "${keys.openai}",')
        print('    "model": "gpt-4o"')
        print('  }')
        input("\n  按回车退出...")
        return

    print("  已配置的外部 AI:")
    for ep in endpoints:
        base_display = ep['api_base'].split('//')[1].split('/')[0] if '//' in ep['api_base'] else ep['api_base']
        print(f"    🤖 {ep['name']:20s} → {base_display}  ({ep['model']})")
    print()

    # 未填 Key 检查
    missing_key = [ep for ep in endpoints if '你的' in ep['api_key'] or ep['api_key'] == '']
    if missing_key:
        print(f"  ⚠️  以下端点未配置有效的 API Key:")
        for ep in missing_key:
            print(f"     - {ep['name']}: 请在 tools_config.json 的 api_keys 中填入真实 Key")
        print()

    port_str = input("  端口 [8080]: ").strip()
    port = int(port_str) if port_str else 8080

    # 防火墙
    if sys.platform == 'win32':
        import subprocess
        subprocess.run(
            ['netsh', 'advfirewall', 'firewall', 'add', 'rule',
             f'name=AI Proxy {port}', 'dir=in', 'action=allow',
             'protocol=TCP', f'localport={port}'],
            capture_output=True, timeout=5,
        )

    proxy = AIProxy(('0.0.0.0', port), ProxyHandler, endpoints)

    print()
    print("  ╔══════════════════════════════════════════════╗")
    print(f"  ║  ✅ 外部 AI 代理已启动                        ║")
    print("  ╠══════════════════════════════════════════════╣")
    print(f"  ║  Web UI:  http://localhost:{port}             ║")
    print(f"  ║  API:     http://localhost:{port}/v1          ║")
    print(f"  ║  Models:  http://localhost:{port}/v1/models   ║")
    print(f"  ║  Health:  http://localhost:{port}/health      ║")
    print("  ╠══════════════════════════════════════════════╣")
    for ep in endpoints:
        domain = ep['api_base'].split('//')[1].split('/')[0] if '//' in ep['api_base'] else ep['api_base']
        print(f"  ║  {ep['name']:10s} → {domain:25s} ({ep['model']:15s}) ║")
    print("  ╠══════════════════════════════════════════════╣")
    print("  ║  按 Ctrl+C 停止                              ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()

    try:
        proxy.serve_forever()
    except KeyboardInterrupt:
        print("\n  🛑 已停止")
        proxy.shutdown()


if __name__ == '__main__':
    main()
