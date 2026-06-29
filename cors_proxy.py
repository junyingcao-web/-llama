#!/usr/bin/env python3
"""
CORS Proxy (standalone)
=======================
独立的 CORS 代理，适用于单模型场景。多模型场景请直接用 launcher.py。

用法:
    python cors_proxy.py                           # 代理 :8081 → :8080
    python cors_proxy.py --upstream :8081 --port :8080
"""

import http.server
import urllib.request
import urllib.error
import sys
import os
import json
import argparse

CORS_HEADERS = [
    ('Access-Control-Allow-Origin', '*'),
    ('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS, PATCH'),
    ('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With, Accept, Origin'),
    ('Access-Control-Allow-Credentials', 'true'),
    ('Access-Control-Max-Age', '86400'),
]


class CORSProxyHandler(http.server.BaseHTTPRequestHandler):

    upstream = 'http://127.0.0.1:8081'

    def _cors(self):
        for k, v in CORS_HEADERS:
            self.send_header(k, v)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        self._proxy('GET')

    def do_POST(self):
        self._proxy('POST')

    def do_PUT(self):
        self._proxy('PUT')

    def do_DELETE(self):
        self._proxy('DELETE')

    def do_PATCH(self):
        self._proxy('PATCH')

    def _proxy(self, method):
        try:
            url = f'{self.upstream}{self.path}'
            body = None
            cl = int(self.headers.get('Content-Length', 0))
            if cl > 0:
                body = self.rfile.read(cl)

            req = urllib.request.Request(url, data=body, method=method)
            for h in ['Content-Type', 'Authorization', 'Accept', 'User-Agent']:
                v = self.headers.get(h)
                if v:
                    req.add_header(h, v)

            with urllib.request.urlopen(req, timeout=300) as resp:
                self.send_response(resp.status)
                self._cors()
                for k, v in resp.headers.items():
                    if k.lower() not in ('server', 'date', 'transfer-encoding'):
                        self.send_header(k, v)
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
            self.send_response(502)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({
                'error': 'proxy error', 'message': str(e),
            }).encode())

    def log_message(self, fmt, *args):
        print(f"  [{self.command}] {args[0]} {args[1]} {args[2]}")


def main():
    parser = argparse.ArgumentParser(description='CORS Proxy for llama-server')
    parser.add_argument('--upstream', default='http://127.0.0.1:8081')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--host', default='0.0.0.0')
    args = parser.parse_args()

    if not args.upstream.startswith('http'):
        args.upstream = f'http://{args.upstream.lstrip(":")}'
    CORSProxyHandler.upstream = args.upstream

    print(f"  CORS Proxy: {args.host}:{args.port} → {args.upstream}")
    server = http.server.HTTPServer((args.host, args.port), CORSProxyHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  已停止")


if __name__ == '__main__':
    main()
