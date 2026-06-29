#!/usr/bin/env python3
"""
API Tool Registry & Executor —— 接入外部 API
=============================================

用法：
    1. 在此文件注册工具：@tool(name, description, parameters)
    2. 启动器会自动加载并在代理层执行工具调用
    3. 模型输出 <|tool_call|> 时自动拦截 → 调 API → 喂回结果

自定义工具示例：
    @tool("get_price", "查询商品价格", {"item": "string"})
    def get_price(item: str) -> str:
        return f"{item}: ¥99"

    @tool("http_api", "调用外部 HTTP API", {"url": "string", "method": "string"})
    def http_api(url, method="GET", body=None, headers=None):
        ...

直接运行此文件可测试工具：
    python api_tools.py
"""

import json
import os
import time
import urllib.request
import urllib.error
import urllib.parse
import re
from typing import Any, Callable

_registry: dict[str, dict] = {}


def tool(name: str, description: str, parameters: dict[str, str] = None):
    """装饰器：注册一个工具函数

    Args:
        name: 工具名称（模型会用它来调用）
        description: 工具描述（告诉模型这个工具干什么）
        parameters: 参数字典 {"参数名": "类型描述"}
    """
    def decorator(func: Callable):
        _registry[name] = {
            "name": name,
            "description": description,
            "parameters": parameters or {},
            "func": func,
        }
        return func
    return decorator


def list_tools() -> list[dict]:
    """返回所有已注册工具的定义（OpenAI function calling 格式）"""
    tools = []
    for name, info in _registry.items():
        props = {}
        for pname, pdesc in info["parameters"].items():
            props[pname] = {"type": "string", "description": pdesc}
        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": info["description"],
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": list(props.keys()),
                } if props else {"type": "object", "properties": {}},
            },
        })
    return tools


def execute(name: str, args: dict[str, Any]) -> str:
    """执行一个工具调用，返回结果字符串"""
    if name not in _registry:
        return json.dumps({"error": f"Unknown tool: {name}", "available": list(_registry.keys())},
                          ensure_ascii=False)

    try:
        result = _registry[name]["func"](**args)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def parse_tool_call(text: str) -> tuple[str | None, dict | None]:
    """从模型输出中提取工具调用。支持两种格式：

    1. Gemma 4 原生: <|tool_call|>{"name": "xxx", "arguments": {...}}<|/tool_call|>
    2. JSON 代码块: ```json\n{"name": "xxx", "arguments": {...}}\n```
    """
    # 格式 1: Gemma 4 tool_call token
    m = re.search(r'<\|tool_call\|>(.*?)<\|/tool_call\|>', text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1))
            return data.get("name"), data.get("arguments", {})
        except json.JSONDecodeError:
            pass

    # 格式 2: ```json 代码块
    m = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1))
            return data.get("name"), data.get("arguments", {})
        except json.JSONDecodeError:
            pass

    # 格式 3: 裸 JSON
    m = re.search(r'\{[^{}]*"name"\s*:\s*"[^"]+".*\}', text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            if "name" in data:
                return data.get("name"), data.get("arguments", {})
        except json.JSONDecodeError:
            pass

    return None, None


# ═══════════════════════════════════════════════════════════════
#  内置工具
# ═══════════════════════════════════════════════════════════════

@tool("current_time", "获取当前日期和时间", {})
def current_time() -> str:
    t = time.localtime()
    return json.dumps({
        "datetime": time.strftime("%Y-%m-%d %H:%M:%S", t),
        "weekday": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][t.tm_wday],
        "timezone": time.strftime("%Z", t),
    }, ensure_ascii=False)


@tool("http_get", "发起 HTTP GET 请求获取数据",
      {"url": "请求地址(含协议)", "headers": "可选的 JSON 格式请求头"})
def http_get(url: str, headers: str = "{}") -> str:
    try:
        hdrs = json.loads(headers) if headers else {}
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode('utf-8', errors='replace')
            return body[:8000]  # 截断过长的响应
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


@tool("http_post", "发起 HTTP POST 请求",
      {"url": "请求地址", "body": "JSON 格式请求体", "headers": "可选的 JSON 格式请求头"})
def http_post(url: str, body: str, headers: str = "{}") -> str:
    try:
        hdrs = json.loads(headers) if headers else {}
        hdrs.setdefault("Content-Type", "application/json")
        data = body.encode('utf-8')
        req = urllib.request.Request(url, data=data, headers=hdrs, method='POST')
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode('utf-8', errors='replace')[:8000]
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════
#  通用配置引擎 —— 纯声明式接入任意外部 API
# ═══════════════════════════════════════════════════════════════
#  模板语法:
#    {param}        → 运行时替换为用户传入的参数值
#    ${keys.xxx}    → 替换为 api_keys 中对应的 Key
#    ${env.VAR}     → 替换为系统环境变量
#
#  认证方式 (auth.type):
#    bearer   → Authorization: Bearer <auth.value>
#    header   → 自定义头，auth.header 指定头名
#    query    → URL 查询参数，auth.param 指定参数名
#    basic    → HTTP Basic Auth (auth.username + auth.password)
#    none     → 无认证
#
#  向后兼容: 旧的 api_base / api_key 字段自动映射
# ═══════════════════════════════════════════════════════════════

def _resolve_template(text: str, params: dict, api_keys: dict) -> str:
    """递归替换模板变量，支持对象和列表"""
    if isinstance(text, dict):
        return {k: _resolve_template(v, params, api_keys) for k, v in text.items()}
    if isinstance(text, list):
        return [_resolve_template(v, params, api_keys) for v in text]
    if not isinstance(text, str):
        return text

    # ${env.VAR}
    for m in re.finditer(r'\$\{env\.(\w+)\}', text):
        text = text.replace(m.group(0), os.environ.get(m.group(1), ''))

    # ${keys.xxx}
    for k, v in api_keys.items():
        text = text.replace(f'${{keys.{k}}}', str(v))

    # {param}
    for k, v in params.items():
        text = text.replace(f'{{{k}}}', str(v))

    return text


def _build_url(base: str, query: dict, params: dict, api_keys: dict) -> str:
    """拼接 URL 查询参数"""
    url = _resolve_template(base, params, api_keys)
    if not query:
        return url
    parts = []
    for qk, qv in query.items():
        qv_resolved = _resolve_template(str(qv), params, api_keys)
        parts.append(f'{qk}={urllib.parse.quote_plus(qv_resolved)}')
    sep = '&' if '?' in url else '?'
    return url + sep + '&'.join(parts)


def _apply_auth(req: urllib.request.Request, auth: dict, api_keys: dict, params: dict):
    """根据 auth 配置给请求添加认证"""
    if not auth:
        return
    auth_type = auth.get('type', 'none')
    value = _resolve_template(auth.get('value', ''), params, api_keys)

    if auth_type == 'bearer':
        header = auth.get('header', 'Authorization')
        req.add_header(header, f'Bearer {value}')

    elif auth_type == 'header':
        header = auth.get('header', 'X-API-Key')
        req.add_header(header, value)

    elif auth_type == 'basic':
        import base64
        username = _resolve_template(auth.get('username', ''), params, api_keys)
        password = _resolve_template(auth.get('password', ''), params, api_keys)
        encoded = base64.b64encode(f'{username}:{password}'.encode()).decode()
        req.add_header('Authorization', f'Basic {encoded}')

    # query 类型在 _build_url 阶段已处理
    # none 类型不做任何操作


def _extract_path(data, path: str | None) -> str:
    """从 JSON 中按路径提取字段，如 'choices.0.message.content'"""
    if not path:
        return json.dumps(data, ensure_ascii=False) if not isinstance(data, str) else data
    parts = path.split('.')
    for p in parts:
        if isinstance(data, dict):
            data = data.get(p)
        elif isinstance(data, list):
            try:
                data = data[int(p)]
            except (ValueError, IndexError):
                return json.dumps(data, ensure_ascii=False)
        else:
            return str(data)
        if data is None:
            return "null"
    if isinstance(data, (dict, list)):
        return json.dumps(data, ensure_ascii=False)
    return str(data)


def _render_result(raw: str, result_path: str | None, result_template: str,
                   suffix: str, params: dict) -> str:
    """处理 API 响应: 提取 + 模板格式化 + 后缀"""
    try:
        data = json.loads(raw)
        value = _extract_path(data, result_path)
    except json.JSONDecodeError:
        value = raw[:4000]

    # result_template: 用 {value} 和原始参数做格式化
    if result_template:
        text = result_template.replace('{value}', str(value))
        text = _resolve_template(text, params, {})
        return text
    return str(value) + suffix


def load_tools_from_config(config_path: str = 'tools_config.json'):
    """从 JSON 配置文件加载外部 API 工具（通用引擎）"""
    from pathlib import Path
    cfg_file = Path(config_path)
    if not cfg_file.exists():
        return

    try:
        with open(cfg_file, 'r', encoding='utf-8') as f:
            raw = f.read()
        # 去掉 // 行注释（JSON 本身不支持注释，这里做兼容）
        cleaned = re.sub(r'^\s*//.*$', '', raw, flags=re.MULTILINE)
        config = json.loads(cleaned)
    except Exception as e:
        print(f"  ⚠️  加载工具配置失败: {e}")
        return

    api_keys = config.get('api_keys', {})
    tool_defs = config.get('tools', [])
    if not tool_defs:
        return

    # 过滤掉注释键
    tool_defs = [t for t in tool_defs if isinstance(t, dict)]

    loaded = 0
    for td in tool_defs:
        name = td.get('name', '')
        desc = td.get('description', '')
        tool_type = td.get('type', 'http')
        params_def = td.get('parameters', {})

        if not name:
            continue

        # ── 解析认证 ──
        auth = td.get('auth', {})
        # 向后兼容: 旧字段 api_base / api_key 自动映射
        if not auth:
            if td.get('api_key'):
                auth = {'type': 'bearer', 'value': td['api_key']}

        # ── 解析请求体: 支持 JSON 字符串和对象 ──
        body_src = td.get('body', '')
        if isinstance(body_src, dict):
            body_src = json.dumps(body_src, ensure_ascii=False)

        # ── 旧的 api_base 兼容 → 映射为 url ──
        url_tpl = td.get('url', '') or td.get('api_base', '')
        method = td.get('method', 'POST').upper()
        headers_tpl = td.get('headers', {})
        query_tpl = td.get('query', {})
        result_path = td.get('result_path', None)
        result_template = td.get('result_template', '')
        result_path_suffix = td.get('result_path_suffix', '')
        timeout = int(td.get('timeout', 60))
        model = td.get('model', '')

        if not url_tpl:
            continue

        # ── 构建工具函数（闭包捕获所有配置）──
        def make_func(_name, _url_tpl, _method, _params_def, _api_keys,
                      _headers_tpl, _body_src, _query_tpl, _auth,
                      _result_path, _result_template, _result_path_suffix,
                      _timeout, _model):
            def func(**kwargs):
                # 1) 拼 URL（含 query 参数）
                url = _build_url(_url_tpl, _query_tpl, kwargs, _api_keys)

                # 2) 拼请求头
                hdrs = {}
                for hk, hv in _headers_tpl.items():
                    hdrs[hk] = _resolve_template(str(hv), kwargs, _api_keys)

                # 3) 拼请求体
                body_str = ''
                if _body_src:
                    body_str = _resolve_template(_body_src, kwargs, _api_keys)

                # 4) 构建请求
                if _method in ('GET', 'HEAD', 'DELETE'):
                    req = urllib.request.Request(url, headers=hdrs, method=_method)
                else:
                    data = body_str.encode('utf-8') if body_str else b''
                    hdrs.setdefault('Content-Type', 'application/json')
                    req = urllib.request.Request(url, data=data, headers=hdrs, method=_method)

                # 5) 认证
                _apply_auth(req, _auth, _api_keys, kwargs)

                # 6) 发请求
                with urllib.request.urlopen(req, timeout=_timeout) as resp:
                    raw = resp.read().decode('utf-8', errors='replace')
                    return _render_result(raw, _result_path, _result_template,
                                         _result_path_suffix, kwargs)
            return func

        try:
            _registry[name] = {
                "name": name,
                "description": desc,
                "parameters": params_def,
                "func": make_func(name, url_tpl, method, params_def, api_keys,
                                  headers_tpl, body_src, query_tpl, auth,
                                  result_path, result_template, result_path_suffix,
                                  timeout, model),
            }
            loaded += 1
        except Exception as e:
            print(f"  ⚠️  工具 [{name}] 加载失败: {e}")

    if loaded:
        print(f"  🔧 从 tools_config.json 加载了 {loaded} 个外部 API 工具")


# 启动时自动加载
import urllib.parse
try:
    load_tools_from_config()
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════
#  自测入口
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=== 已注册工具 ===")
    for t in list_tools():
        print(f"  {t['function']['name']}: {t['function']['description']}")

    print("\n=== 测试 current_time ===")
    print(execute("current_time", {}))

    print("\n=== 测试 parse_tool_call ===")
    test = '<|tool_call|>{"name": "current_time", "arguments": {}}<|/tool_call|>'
    name, args = parse_tool_call(test)
    print(f"  name={name}, args={args}")
