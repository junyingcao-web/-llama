#!/usr/bin/env python3
"""
llama.cpp 显存实时监控工具

功能:
  - GPU 显存使用率监控
  - llama-server /metrics 端点数据采集
  - 终端仪表盘实时刷新
  - 显存超阈值告警

用法:
  python model_monitor.py                          # 基础监控 (需 nvidia-smi)
  python model_monitor.py --server http://localhost:8081  # 监控 llama-server
  python model_monitor.py --alert 80               # 显存使用超 80% 告警
  python model_monitor.py --log vram_usage.csv     # 记录到 CSV
"""

import subprocess
import time
import sys
import os
import argparse
import json
from datetime import datetime

# 修复 Windows GBK 终端编码问题
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# 尝试导入可选依赖
try:
    import urllib.request
    HAS_URLLIB = True
except ImportError:
    HAS_URLLIB = False

try:
    import shutil
    HAS_SHUTIL = True
except ImportError:
    HAS_SHUTIL = False


def get_terminal_width():
    """获取终端宽度"""
    if HAS_SHUTIL:
        return shutil.get_terminal_size().columns
    return 80


def get_gpu_info():
    """通过 nvidia-smi 获取 GPU 信息"""
    try:
        # 查询显存
        mem = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,name',
             '--format=csv,noheader,nounits'],
            timeout=5, stderr=subprocess.DEVNULL
        ).decode().strip()

        lines = mem.strip().split('\n')
        gpus = []
        for line in lines:
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 5:
                gpus.append({
                    'name': parts[4] if len(parts) > 4 else 'GPU',
                    'total_mb': int(parts[0]),
                    'used_mb': int(parts[1]),
                    'free_mb': int(parts[2]),
                    'gpu_util': int(parts[3]) if parts[3] else 0,
                    'temp': int(parts[4]) if len(parts) > 4 and parts[4] else 0,
                })

        # 查询进程
        try:
            procs = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                 '--format=csv,noheader,nounits'],
                timeout=5, stderr=subprocess.DEVNULL
            ).decode().strip()
            proc_map = {}
            for line in procs.split('\n'):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 3 and parts[1] and 'llama' in parts[1].lower():
                    pid = parts[0]
                    proc_map[pid] = {'name': parts[1], 'vram_mb': int(parts[2]) if parts[2] else 0}
        except Exception:
            proc_map = {}

        return gpus, proc_map
    except Exception as e:
        return [], {}


def get_server_metrics(server_url):
    """从 llama-server /metrics 端点获取数据"""
    if not HAS_URLLIB:
        return {}

    try:
        url = server_url.rstrip('/') + '/metrics'
        req = urllib.request.Request(url, headers={'User-Agent': 'llama-monitor/1.0'})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = resp.read().decode()

        metrics = {}
        for line in data.split('\n'):
            line = line.strip()
            if line and not line.startswith('#'):
                parts = line.rsplit(' ', 1)
                if len(parts) == 2:
                    try:
                        metrics[parts[0]] = float(parts[1])
                    except ValueError:
                        metrics[parts[0]] = parts[1]

        return metrics
    except Exception:
        return {}


def get_server_health(server_url):
    """检查服务器健康状态"""
    if not HAS_URLLIB:
        return None
    try:
        url = server_url.rstrip('/') + '/health'
        req = urllib.request.Request(url, headers={'User-Agent': 'llama-monitor/1.0'})
        with urllib.request.urlopen(req, timeout=3) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def format_bar(value, maximum, width=20, chars='█▓▒░'):
    """绘制进度条"""
    if maximum == 0:
        return chars[3] * width
    ratio = min(value / maximum, 1.0)
    filled = int(ratio * width)
    if ratio < 0.5:
        color = chars[0]  # █ (安全)
    elif ratio < 0.8:
        color = chars[1]  # ▓ (警告)
    else:
        color = chars[2]  # ▒ (危险)
    return color * filled + chars[3] * (width - filled)


def clear_screen():
    """清屏"""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_dashboard(gpus, proc_map, metrics, server_url, alert_pct, log_file=None):
    """打印监控仪表盘"""
    tw = get_terminal_width()
    now = datetime.now().strftime('%H:%M:%S')

    print('┌' + '─' * (min(tw, 70) - 2) + '┐')
    print(f'│  [llama.cpp Monitor] {now}'.ljust(min(tw, 70) - 2) + '│')
    print('├' + '─' * (min(tw, 70) - 2) + '┤')

    for gpu in gpus:
        pct = gpu['used_mb'] / max(gpu['total_mb'], 1) * 100
        bar = format_bar(gpu['used_mb'], gpu['total_mb'])
        name = gpu['name'][:35]

        print(f'│  GPU: {name}'.ljust(min(tw, 70) - 2) + '│')
        print(f'│  显存: [{bar}] {pct:5.1f}%'.ljust(min(tw, 70) - 2) + '│')
        print(f'│  已用: {gpu["used_mb"]:5d} MB  /  总量: {gpu["total_mb"]:5d} MB  /  剩余: {gpu["free_mb"]:5d} MB'.ljust(min(tw, 70) - 2) + '│')
        print(f'│  GPU 利用率: {gpu["gpu_util"]}%    温度: {gpu["temp"]}°C'.ljust(min(tw, 70) - 2) + '│')

        # 显存告警
        if pct > alert_pct:
            print(f'│  [ALERT] 显存使用率 {pct:.1f}% 超过阈值 {alert_pct}%!'.ljust(min(tw, 70) - 2) + '│')

    # llama.cpp 进程
    if proc_map:
        print('├' + '─' * (min(tw, 70) - 2) + '┤')
        print(f'│  llama.cpp 进程:'.ljust(min(tw, 70) - 2) + '│')
        for pid, info in proc_map.items():
            print(f'│    PID {pid}: {info["name"][:30]} — VRAM: {info["vram_mb"]} MB'.ljust(min(tw, 70) - 2) + '│')

    # 服务器指标
    if server_url:
        if metrics:
            print('├' + '─' * (min(tw, 70) - 2) + '┤')
            print(f'│  [Metrics] 服务器指标 ({server_url}):'.ljust(min(tw, 70) - 2) + '│')

            key_metrics = [
                ('requests_total', '总请求数'),
                ('requests_processing', '处理中'),
                ('slots_idle', '空闲 slot'),
                ('slots_processing', '活跃 slot'),
                ('prompt_tokens_total', 'Prompt tokens'),
                ('tokens_predicted_total', '生成 tokens'),
                ('kv_cache_usage_ratio', 'KV Cache 使用率'),
            ]

            for metric_key, label in key_metrics:
                for k, v in metrics.items():
                    if metric_key in k:
                        if isinstance(v, float):
                            if 'ratio' in metric_key or 'usage' in metric_key:
                                print(f'│    {label}: {v*100:.1f}%'.ljust(min(tw, 70) - 2) + '│')
                            else:
                                print(f'│    {label}: {v:.0f}'.ljust(min(tw, 70) - 2) + '│')
                        else:
                            print(f'│    {label}: {v}'.ljust(min(tw, 70) - 2) + '│')
                        break
        else:
            print(f'│  [WARN] 无法连接到 {server_url}'.ljust(min(tw, 70) - 2) + '│')

    print('├' + '─' * (min(tw, 70) - 2) + '┤')
    print(f'│  刷新间隔: 2秒  |  告警阈值: {alert_pct}%  |  Ctrl+C 退出'.ljust(min(tw, 70) - 2) + '│')
    print('└' + '─' * (min(tw, 70) - 2) + '┘')

    # CSV 记录
    if log_file and gpus:
        with open(log_file, 'a') as f:
            gpu = gpus[0]
            f.write(f'{datetime.now().isoformat()},{gpu["used_mb"]},{gpu["total_mb"]},{gpu["gpu_util"]},{gpu["temp"]}\n')


def main():
    parser = argparse.ArgumentParser(description='llama.cpp 显存实时监控')
    parser.add_argument('--server', '-s', default='', help='llama-server 地址 (如 http://localhost:8081)')
    parser.add_argument('--alert', '-a', type=int, default=85, help='显存告警阈值百分比 (默认 85)')
    parser.add_argument('--interval', '-i', type=float, default=2.0, help='刷新间隔秒数 (默认 2)')
    parser.add_argument('--log', '-l', default='', help='CSV 日志文件路径')
    parser.add_argument('--once', action='store_true', help='只运行一次，不循环刷新')
    args = parser.parse_args()

    if args.log:
        with open(args.log, 'w') as f:
            f.write('timestamp,used_mb,total_mb,gpu_util,temp\n')

    print('  llama.cpp 显存监控启动...')
    print(f'  告警阈值: {args.alert}%')
    if args.server:
        print(f'  监控服务器: {args.server}')
    if args.log:
        print(f'  日志文件: {args.log}')
    print('  按 Ctrl+C 退出\n')

    refresh_count = 0
    try:
        while True:
            if refresh_count > 0:
                clear_screen()

            gpus, proc_map = get_gpu_info()
            metrics = {}
            if args.server:
                metrics = get_server_metrics(args.server)

            print_dashboard(gpus, proc_map, metrics, args.server, args.alert, args.log)

            if args.once:
                break

            refresh_count += 1
            time.sleep(args.interval)

    except KeyboardInterrupt:
        print('\n  监控已停止')
        if args.log:
            print(f'  日志已保存到: {args.log}')


if __name__ == '__main__':
    main()
