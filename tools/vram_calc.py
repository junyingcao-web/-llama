#!/usr/bin/env python3
"""
llama.cpp VRAM 显存计算器
纯 Python 标准库实现，读取 GGUF 模型文件头，结合运行参数精确估算显存占用。

用法:
    python vram_calc.py --model ../models/wenzi/Qwen3.5-9B-Q4_K_M.gguf
    python vram_calc.py --model model.gguf --ctx 16384 --ngl 20 --kv-k q8_0 --kv-v q8_0 --fa 1
    python vram_calc.py --model model.gguf --interactive   # 交互模式
"""

import struct
import sys
import os
import argparse
from collections import OrderedDict

# 修复 Windows GBK 终端编码问题
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# ======================================================================
# GGUF 文件解析器
# ======================================================================

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_TYPE_SIZES = {
    0: 1,  1: 1,  2: 2,  3: 2,  4: 4,  5: 4,
    6: 8,  7: 8,  8: 4,  9: 8,  10: 8, 11: 8, 12: 8,
}

class GGUFReader:
    """读取 GGUF 文件头，提取模型架构参数"""

    def __init__(self, filepath):
        self.filepath = filepath
        self.metadata = OrderedDict()
        self.file_size = 0
        self._parse()

    def _read_string(self, f):
        length = struct.unpack('<Q', f.read(8))[0]
        return f.read(length).decode('utf-8', errors='replace')

    def _read_value(self, f, gtype, version=2):
        # GGUF v3 重新编号:
        #   0-7: same as v2 (uint8, int8, uint16, int16, uint32, int32, uint64, int64)
        #   8: STRING (was 11 in v2)
        #   9: ARRAY  (was 12 in v2)
        #   10: FLOAT32 (was 8 in v2)
        #   11: FLOAT64 (was 9 in v2)
        #   12: BOOL   (was 10 in v2)
        if version >= 3:
            str_type, arr_type, f32_type, f64_type, bool_type = 8, 9, 10, 11, 12
        else:
            str_type, arr_type, f32_type, f64_type, bool_type = 11, 12, 8, 9, 10

        if gtype == 0:   return struct.unpack('<B', f.read(1))[0]        # uint8
        elif gtype == 1: return struct.unpack('<b', f.read(1))[0]        # int8
        elif gtype == 2: return struct.unpack('<H', f.read(2))[0]        # uint16
        elif gtype == 3: return struct.unpack('<h', f.read(2))[0]        # int16
        elif gtype == 4: return struct.unpack('<I', f.read(4))[0]        # uint32
        elif gtype == 5: return struct.unpack('<i', f.read(4))[0]        # int32
        elif gtype == 6: return struct.unpack('<Q', f.read(8))[0]        # uint64
        elif gtype == 7: return struct.unpack('<q', f.read(8))[0]        # int64
        elif gtype == str_type: return self._read_string(f)              # string
        elif gtype == f32_type: return struct.unpack('<f', f.read(4))[0]  # float32
        elif gtype == f64_type: return struct.unpack('<d', f.read(8))[0]  # float64
        elif gtype == bool_type: return struct.unpack('<b', f.read(1))[0] != 0  # bool
        elif gtype == arr_type:  # array
            atype = struct.unpack('<I', f.read(4))[0]
            alen = struct.unpack('<Q', f.read(8))[0]
            limit = min(alen, 100)
            result = []
            for _ in range(limit):
                result.append(self._read_value(f, atype, version))
            for _ in range(alen - limit):
                self._skip_value(f, atype, version)
            return result
        return None

    def _skip_value(self, f, gtype, version=2):
        """跳过某个类型的值（不解析）"""
        if version >= 3:
            str_type, arr_type = 8, 9
        else:
            str_type, arr_type = 11, 12

        if gtype == str_type:
            slen = struct.unpack('<Q', f.read(8))[0]
            f.seek(slen, 1)
        elif gtype == arr_type:
            atype = struct.unpack('<I', f.read(4))[0]
            alen = struct.unpack('<Q', f.read(8))[0]
            for _ in range(alen):
                self._skip_value(f, atype, version)
        else:
            sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:8, 7:8, 10:4, 11:8, 12:1}
            f.seek(sizes.get(gtype, 4), 1)

    def _parse(self):
        self.file_size = os.path.getsize(self.filepath)
        with open(self.filepath, 'rb') as f:
            magic = struct.unpack('<I', f.read(4))[0]
            if magic != GGUF_MAGIC:
                raise ValueError(f"不是有效的 GGUF 文件: magic={hex(magic)}")

            self.gguf_version = struct.unpack('<I', f.read(4))[0]
            tensor_count = struct.unpack('<Q', f.read(8))[0]
            metadata_kv_count = struct.unpack('<Q', f.read(8))[0]

            for i in range(metadata_kv_count):
                try:
                    pos = f.tell()
                    key_len = struct.unpack('<Q', f.read(8))[0]
                    if key_len > 10000 or key_len == 0:
                        break
                    key = f.read(key_len).decode('utf-8', errors='replace')
                    gtype = struct.unpack('<I', f.read(4))[0]
                    value = self._read_value(f, gtype, self.gguf_version)
                    self.metadata[key] = value
                except (MemoryError, struct.error, UnicodeDecodeError, OSError):
                    # 遇到无法解析的条目时优雅退出
                    break

    def get(self, key, default=None):
        return self.metadata.get(key, default)

    @property
    def architecture(self):
        return self.get('general.architecture', 'unknown')

    @property
    def block_count(self):
        arch = self.architecture
        for key in [f'{arch}.block_count', 'llama.block_count', 'gpt2.n_layer',
                     'bert.block_count', 'phi3.block_count', 'gemma.block_count']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'block_count' in k:
                return v
        return 32

    @property
    def embedding_length(self):
        arch = self.architecture
        for key in [f'{arch}.embedding_length', 'llama.embedding_length', 'gpt2.n_embd',
                     'bert.embedding_length', 'phi3.embedding_length',
                     'gemma.embedding_length']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'embedding_length' in k or 'n_embd' in k:
                return v
        return 4096

    @property
    def head_count(self):
        arch = self.architecture
        for key in [f'{arch}.attention.head_count', 'llama.attention.head_count',
                     'gpt2.n_head', 'phi3.attention.head_count']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'head_count' in k and 'kv' not in k:
                return v
        return 32

    @property
    def head_count_kv(self):
        arch = self.architecture
        for key in [f'{arch}.attention.head_count_kv', 'llama.attention.head_count_kv',
                     'gpt2.n_head_kv']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'head_count_kv' in k:
                return v
        return self.head_count

    @property
    def head_dim(self):
        arch = self.architecture
        for key in [f'{arch}.rope.dimension_count', 'llama.rope.dimension_count']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'dimension_count' in k or 'head_dim' in k:
                return v
        return self.embedding_length // max(self.head_count, 1)

    @property
    def feed_forward_length(self):
        arch = self.architecture
        for key in [f'{arch}.feed_forward_length', 'llama.feed_forward_length',
                     'gpt2.n_ff']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'feed_forward_length' in k or 'n_ff' in k or 'intermediate_size' in k:
                return v
        return self.embedding_length * 8 // 3

    @property
    def context_length(self):
        for key in ['llama.context_length', 'qwen35.context_length',
                     'general.context_length']:
            v = self.get(key)
            if v is not None:
                return v
        for k, v in self.metadata.items():
            if 'context_length' in k:
                return v
        return 32768  # default for modern models

    @property
    def quantization_type(self):
        ft = self.get('general.file_type')
        # GGUF v3 might use 'general.quantization_version' or different key
        if ft is None:
            ft = self.get('general.quantization_version')
        if ft is None:
            for k, v in self.metadata.items():
                if 'file_type' in k or 'quantization' in k:
                    ft = v
                    break
        if ft is not None:
            QTYPE_NAMES = {
                0: 'ALL_F32', 1: 'MOSTLY_F16', 2: 'MOSTLY_Q4_0',
                3: 'MOSTLY_Q4_1', 4: 'MOSTLY_Q4_1_SOME_F16',
                5: 'MOSTLY_Q4_2', 6: 'MOSTLY_Q4_3', 7: 'MOSTLY_Q8_0',
                8: 'MOSTLY_Q5_0', 9: 'MOSTLY_Q5_1', 10: 'MOSTLY_Q2_K',
                11: 'MOSTLY_Q3_K_S', 12: 'MOSTLY_Q3_K_M', 13: 'MOSTLY_Q3_K_L',
                14: 'MOSTLY_Q4_K_S', 15: 'MOSTLY_Q4_K_M', 16: 'MOSTLY_Q5_K_S',
                17: 'MOSTLY_Q5_K_M', 18: 'MOSTLY_Q6_K', 19: 'MOSTLY_IQ2_XXS',
                20: 'MOSTLY_IQ2_XS', 21: 'MOSTLY_Q2_K_S', 22: 'MOSTLY_IQ3_XS',
                23: 'MOSTLY_IQ3_XXS', 24: 'MOSTLY_IQ1_S', 25: 'MOSTLY_IQ4_NL',
                26: 'MOSTLY_IQ3_S', 27: 'MOSTLY_IQ3_M', 28: 'MOSTLY_IQ2_S',
                29: 'MOSTLY_IQ2_M', 30: 'MOSTLY_IQ4_XS', 31: 'MOSTLY_IQ1_M',
                32: 'MOSTLY_BF16',
            }
            return QTYPE_NAMES.get(ft, f'UNKNOWN({ft})')
        return 'UNKNOWN'

    @property
    def bytes_per_weight(self):
        """根据量化类型估算每个参数的字节数"""
        qt = self.quantization_type
        if 'F32' in qt: return 4.0
        if 'F16' in qt or 'BF16' in qt: return 2.0
        if 'Q8' in qt: return 1.0
        if 'Q6' in qt: return 0.875
        if 'Q5' in qt: return 0.75
        if 'Q4' in qt: return 0.625
        if 'Q3' in qt: return 0.5
        if 'Q2' in qt: return 0.375
        if 'IQ4' in qt: return 0.5625
        if 'IQ3' in qt: return 0.4375
        if 'IQ2' in qt: return 0.3125
        if 'IQ1' in qt: return 0.25
        return 0.625  # 默认 Q4

    @property
    def parameter_count(self):
        """估算模型参数总量"""
        n = self.block_count
        d = self.embedding_length
        ffn = self.feed_forward_length
        h = self.head_count
        # Transformer 参数估算: 每层大约 4*d^2 + 2*d*ffn + 4*d*h*head_dim
        per_layer = 4 * d * d + 2 * d * ffn + 4 * d * h * (d // h)
        total = n * per_layer + 2 * d * d  # embedding + final norm + lm_head
        return total


# ======================================================================
# 显存计算核心
# ======================================================================

KV_CACHE_BYTES = {
    'f32': 4, 'f16': 2, 'bf16': 2,
    'q8_0': 1, 'q5_0': 0.75, 'q5_1': 0.75, 'q4_0': 0.5, 'q4_1': 0.5,
    'iq4_nl': 0.5,
}

def estimate_vram(model_path, ctx_size, ngl, kv_cache_k='f16', kv_cache_v='f16',
                  flash_attn=True, extra_models=0, gpu_vram_mb=None):
    """
    估算 llama.cpp 运行时的显存占用

    返回: dict 包含各项详细估算
    """

    # 读取模型信息
    gguf = None
    try:
        gguf = GGUFReader(model_path)
    except Exception:
        pass

    if gguf is not None:
        file_size = gguf.file_size
        estimated_params = gguf.parameter_count
        block_count = gguf.block_count
        head_count = gguf.head_count
        head_count_kv = gguf.head_count_kv
        head_dim = gguf.head_dim
        bytes_per_w = gguf.bytes_per_weight
    else:
        file_size = os.path.getsize(model_path) if os.path.exists(model_path) else 0
        estimated_params = 0
        block_count = 32
        head_count = 32
        head_count_kv = 8
        head_dim = 128
        bytes_per_w = 0.625

    # 1. 模型权重显存
    total_params = estimated_params if estimated_params > 0 else (file_size * 0.9 / bytes_per_w)
    if total_params == 0:
        total_params = file_size / bytes_per_w

    all_layers = block_count + 4  # transformer layers + embedding + norm + lm_head
    if isinstance(ngl, str):
        if ngl.lower() == 'all' or ngl.lower() == 'auto':
            effective_layers = all_layers
        else:
            try:
                effective_layers = min(int(ngl), all_layers)
            except ValueError:
                effective_layers = all_layers
    else:
        effective_layers = min(int(ngl), all_layers)

    gpu_fraction = effective_layers / max(all_layers, 1)
    weight_vram = total_params * bytes_per_w * gpu_fraction / (1024 ** 3)  # GB
    weight_vram_mb = total_params * bytes_per_w * gpu_fraction / (1024 ** 2)  # MB

    # 2. KV Cache 显存
    kv_bytes_k = KV_CACHE_BYTES.get(kv_cache_k, 2)
    kv_bytes_v = KV_CACHE_BYTES.get(kv_cache_v, 2)

    kv_cache_per_token = block_count * (
        head_count_kv * head_dim * kv_bytes_k +   # K cache
        head_count_kv * head_dim * kv_bytes_v      # V cache
    )
    kv_cache_total_mb = kv_cache_per_token * ctx_size / (1024 ** 2)
    kv_cache_total_gb = kv_cache_total_mb / 1024

    # 3. Flash Attention 节省 (约 20-30% KV Cache)
    fa_save_mb = kv_cache_total_mb * 0.22 if flash_attn else 0
    kv_cache_effective_mb = kv_cache_total_mb - fa_save_mb

    # 4. 其他缓冲 (中间激活、临时张量等，约 500MB-1GB)
    overhead_mb = 800
    overhead_mb += ctx_size * head_count * head_dim * 2 / (1024 ** 2) * 0.1  # attention 临时缓冲

    # 5. 总计
    total_vram_mb = weight_vram_mb + kv_cache_effective_mb + overhead_mb
    total_vram_gb = total_vram_mb / 1024

    result = {
        'model_path': model_path,
        'file_size_gb': file_size / (1024**3),
        'architecture': gguf.architecture if gguf else '未知',
        'quantization': gguf.quantization_type if gguf else '未知',
        'total_params': total_params,
        'estimated_params_b': f'{total_params/1e9:.1f}B' if total_params > 1e9 else f'{total_params/1e6:.0f}M',
        'block_count': block_count,
        'head_count': head_count,
        'head_count_kv': head_count_kv,
        'head_dim': head_dim,
        'ctx_size': ctx_size,
        'ngl': ngl,
        'effective_layers': effective_layers,
        'all_layers': all_layers,
        'gpu_fraction': gpu_fraction,
        'bytes_per_weight': bytes_per_w,
        'kv_cache_k': kv_cache_k,
        'kv_cache_v': kv_cache_v,
        'flash_attn': flash_attn,
        'weight_vram_mb': weight_vram_mb,
        'weight_vram_gb': weight_vram_mb / 1024,
        'kv_cache_raw_mb': kv_cache_total_mb,
        'kv_cache_raw_gb': kv_cache_total_gb,
        'fa_save_mb': fa_save_mb,
        'kv_cache_effective_mb': kv_cache_effective_mb,
        'kv_cache_effective_gb': kv_cache_effective_mb / 1024,
        'overhead_mb': overhead_mb,
        'total_vram_mb': total_vram_mb,
        'total_vram_gb': total_vram_gb,
    }

    if gpu_vram_mb and gpu_vram_mb > 0:
        result['gpu_vram_mb'] = gpu_vram_mb
        result['vram_free_mb'] = gpu_vram_mb - total_vram_mb
        result['vram_usage_pct'] = total_vram_mb / gpu_vram_mb * 100
        result['can_fit'] = total_vram_mb <= gpu_vram_mb * 0.9  # 留 10% 余量
        # 额外能加载的辅模型数
        result['extra_models_possible'] = max(0, int((gpu_vram_mb * 0.9 - total_vram_mb) / 1500))

    return result


# ======================================================================
# 交互式推荐
# ======================================================================

def recommend_settings(gpu_vram_mb):
    """根据可用显存推荐最优参数"""
    recommendations = []

    if gpu_vram_mb <= 4096:
        recommendations.append({
            'label': '[LOW] 低显存模式 (<=4GB)',
            'ngl': 15, 'ctx': 4096, 'kv_cache': 'q4_0',
            'fa': True, 'draft': 0, 'extra': '不建议',
            'note': '优先保证模型能跑起来, 牺牲上下文长度'
        })
    elif gpu_vram_mb <= 6144:
        recommendations.append({
            'label': '[ENTRY] 入门模式 (~6GB)',
            'ngl': 20, 'ctx': 8192, 'kv_cache': 'q4_0',
            'fa': True, 'draft': 0, 'extra': '0-1个(CPU)',
            'note': '可流畅运行 7-9B 模型'
        })
    elif gpu_vram_mb <= 8192:
        recommendations.append({
            'label': '[STD] 标准模式 (~8GB)',
            'ngl': 25, 'ctx': 16384, 'kv_cache': 'q8_0',
            'fa': True, 'draft': 4, 'extra': '1个辅模型',
            'note': '推荐配置，性能与显存的良好平衡'
        })
    elif gpu_vram_mb <= 12288:
        recommendations.append({
            'label': '[PLUS] 充裕模式 (~12GB)',
            'ngl': 35, 'ctx': 32768, 'kv_cache': 'q8_0',
            'fa': True, 'draft': 4, 'extra': '2个辅模型',
            'note': '可同时运行嵌入+重排模型'
        })
    elif gpu_vram_mb <= 16384:
        recommendations.append({
            'label': '[PRO] 充足模式 (~16GB)',
            'ngl': 'all', 'ctx': 49152, 'kv_cache': 'f16',
            'fa': True, 'draft': 4, 'extra': '3个辅模型',
            'note': '长上下文场景，多模型并行'
        })
    else:
        recommendations.append({
            'label': '[MAX] 豪华模式 (24GB+)',
            'ngl': 'all', 'ctx': 65536, 'kv_cache': 'f16',
            'fa': True, 'draft': 4, 'extra': '4+个辅模型',
            'note': '超长上下文，全套模型生态'
        })

    return recommendations


# ======================================================================
# 格式化输出
# ======================================================================

def print_results(result, recommendations=None):
    """格式化打印显存估算结果"""
    width = 58
    print()
    print('╔' + '═' * width + '╗')
    print('║' + '  [===] llama.cpp VRAM Estimate Report'.ljust(width - 4) + '  ║')
    print('╠' + '═' * width + '╣')

    # 模型信息
    print('║  [Model] 模型信息'.ljust(width - 4) + '  ║')
    print(f'║    文件: {os.path.basename(result["model_path"])[:45]}'.ljust(width - 4) + '  ║')
    print(f'║    架构: {result["architecture"]}    参数量: {result["estimated_params_b"]}'.ljust(width - 4) + '  ║')
    print(f'║    量化: {result["quantization"]}    文件大小: {result["file_size_gb"]:.1f} GB'.ljust(width - 4) + '  ║')
    print('║'.ljust(width - 4) + '  ║')

    # 运行参数
    print('║  [Config] 运行参数'.ljust(width - 4) + '  ║')
    ngl_str = str(result['ngl'])
    print(f'║    上下文: {result["ctx_size"]} tokens    GPU 层: {ngl_str}/{result["all_layers"]}'.ljust(width - 4) + '  ║')
    print(f'║    KV Cache: K={result["kv_cache_k"]}  V={result["kv_cache_v"]}     FA={"开" if result["flash_attn"] else "关"}'.ljust(width - 4) + '  ║')
    print('║'.ljust(width - 4) + '  ║')

    # 显存分解
    print('║  [VRAM] 显存占用分解'.ljust(width - 4) + '  ║')
    w_bar = int(result['weight_vram_mb'] / max(result['total_vram_mb'], 1) * 30)
    kv_bar = int(result['kv_cache_effective_mb'] / max(result['total_vram_mb'], 1) * 30)
    oh_bar = int(result['overhead_mb'] / max(result['total_vram_mb'], 1) * 30)
    print(f'║    模型权重:   {result["weight_vram_gb"]:5.1f} GB  █{"█" * w_bar}'.ljust(width - 4) + '  ║')
    print(f'║    KV Cache:   {result["kv_cache_effective_gb"]:5.1f} GB  ▓{"▓" * kv_bar}'.ljust(width - 4) + '  ║')
    print(f'║    其他缓冲:   {result["overhead_mb"]/1024:5.1f} GB  ░{"░" * oh_bar}'.ljust(width - 4) + '  ║')
    if result['fa_save_mb'] > 0:
        print(f'║    (Flash Attn 节省: -{result["fa_save_mb"]/1024:.1f} GB)'.ljust(width - 4) + '  ║')
    print('║    ' + '─' * 42 + '  ║')
    print(f'║    总占用:     {result["total_vram_gb"]:5.1f} GB'.ljust(width - 4) + '  ║')
    print('║'.ljust(width - 4) + '  ║')

    # 可用性判断
    if 'gpu_vram_mb' in result:
        gpu_gb = result['gpu_vram_mb'] / 1024
        free_gb = result['vram_free_mb'] / 1024
        print('║  [Fit] 适配分析'.ljust(width - 4) + '  ║')
        print(f'║    GPU 总显存: {gpu_gb:.1f} GB'.ljust(width - 4) + '  ║')
        print(f'║    预计剩余:   {free_gb:.1f} GB  ({result["vram_usage_pct"]:.0f}% 使用)'.ljust(width - 4) + '  ║')

        if result['can_fit']:
            print(f'║    状态: [OK] 可以正常运行'.ljust(width - 4) + '  ║')
            extra = result.get('extra_models_possible', 0)
            if extra > 0:
                print(f'║    还可加载约 {extra} 个辅模型 (CPU 模式)'.ljust(width - 4) + '  ║')
        else:
            print(f'║    状态: [WARN] 显存不足!'.ljust(width - 4) + '  ║')
            shortage = result['total_vram_mb'] - result['gpu_vram_mb'] * 0.9
            print(f'║    超出: {shortage/1024:.1f} GB — 请减少 GPU 层或上下文'.ljust(width - 4) + '  ║')

    print('╚' + '═' * width + '╝')

    # 推荐配置
    if recommendations:
        print()
        print('--- 根据你的 GPU 显存, 推荐配置:')
        print()
        for r in recommendations:
            print(f'  {r["label"]}')
            print(f'    -ngl {r["ngl"]}   -c {r["ctx"]}   KV Cache: {r["kv_cache"]}')
            print(f'    Flash Attn: {"开" if r["fa"] else "关"}   投机解码: {r["draft"]}')
            print(f'    辅模型: {r["extra"]}')
            print(f'    -> {r["note"]}')
            print()

    print('─' * 60)


def detect_gpu_vram():
    """尝试检测 GPU 显存"""
    import subprocess
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
            timeout=5, stderr=subprocess.DEVNULL
        ).decode()
        return int(output.strip().split('\n')[0])
    except Exception:
        pass
    return 0


# ======================================================================
# 命令行入口
# ======================================================================

def main():
    parser = argparse.ArgumentParser(
        description='llama.cpp VRAM 显存计算器 — 估算模型运行时显存占用',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python vram_calc.py -m model.gguf
  python vram_calc.py -m model.gguf -c 16384 --ngl 20 --kv-k q8_0 --kv-v q8_0
  python vram_calc.py -m model.gguf --interactive
  python vram_calc.py --gpu 8192   # 仅查看推荐配置
        """
    )
    parser.add_argument('-m', '--model', default='', help='GGUF 模型文件路径')
    parser.add_argument('-c', '--ctx', type=int, default=16384, help='上下文长度 (默认 16384)')
    parser.add_argument('--ngl', default='20', help='GPU 层数 (默认 20, 可用 "all")')
    parser.add_argument('--kv-k', default='q8_0', help='K 缓存类型: f16/q8_0/q4_0 (默认 q8_0)')
    parser.add_argument('--kv-v', default='q8_0', help='V 缓存类型: f16/q8_0/q4_0 (默认 q8_0)')
    parser.add_argument('--fa', type=int, default=1, help='Flash Attention: 0=关 1=开 (默认 1)')
    parser.add_argument('--gpu', type=int, default=0, help='GPU 显存 MB (0=自动检测)')
    parser.add_argument('--interactive', '-i', action='store_true', help='交互模式')
    args = parser.parse_args()

    # 检测 GPU 显存
    gpu_vram = args.gpu if args.gpu > 0 else detect_gpu_vram()
    if gpu_vram == 0:
        gpu_vram = 8192  # 默认 8GB

    if args.interactive:
        print()
        print('╔══════════════════════════════════════════════════════╗')
        print('║       llama.cpp VRAM 显存计算器 — 交互模式           ║')
        print('╚══════════════════════════════════════════════════════╝')
        print(f'\n  检测到 GPU 显存: {gpu_vram} MB ({gpu_vram/1024:.1f} GB)\n')

        model_path = args.model or input('  模型文件路径: ').strip()
        ctx = input(f'  上下文长度 [{args.ctx}]: ').strip()
        ctx = int(ctx) if ctx else args.ctx
        ngl = input(f'  GPU 层数 [{args.ngl}]: ').strip()
        ngl = ngl if ngl else args.ngl
        kv_k = input(f'  KV Cache K 类型 [{args.kv_k}]: ').strip()
        kv_k = kv_k if kv_k else args.kv_k
        kv_v = input(f'  KV Cache V 类型 [{args.kv_v}]: ').strip()
        kv_v = kv_v if kv_v else args.kv_v
        fa_input = input(f'  Flash Attention (1=开/0=关) [{args.fa}]: ').strip()
        fa = int(fa_input) if fa_input else args.fa
    else:
        model_path = args.model
        ctx = args.ctx
        ngl = args.ngl
        kv_k = args.kv_k
        kv_v = args.kv_v
        fa = bool(args.fa)

    # 显示推荐
    recs = recommend_settings(gpu_vram)

    if model_path and os.path.exists(model_path):
        result = estimate_vram(model_path, ctx, ngl, kv_k, kv_v, fa, gpu_vram_mb=gpu_vram)
        print_results(result, recs)
    elif not args.interactive:
        # 没有模型文件，仅显示推荐
        print(f'\n  GPU 显存: {gpu_vram} MB ({gpu_vram/1024:.1f} GB)\n')
        for r in recs:
            print(f'  {r["label"]}')
            print(f'    推荐: -ngl {r["ngl"]}  -c {r["ctx"]}  KV:{r["kv_cache"]}  FA:{"开" if r["fa"] else "关"}')
            print(f'    可加载辅模型: {r["extra"]}')
            print(f'    -> {r["note"]}')
            print()


if __name__ == '__main__':
    main()
