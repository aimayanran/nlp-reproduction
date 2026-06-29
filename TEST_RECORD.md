# KVzip Reproduction — 完整测试命令与代码记录
# Model: Qwen3-1.7B | GPU: RTX 5060 (8GB) | Env: kvzip (conda)

================================================================================
## 0. 环境搭建 (Environment Setup)
================================================================================

### 创建环境
```bash
conda create -n kvzip python=3.10
conda activate kvzip

# PyTorch 2.8 + CUDA 12.8 (需要降级以兼容 flash-attn)
pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# 其他依赖
pip install transformers datasets modelscope tqdm

# flash-attn (下载预编译 wheel)
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
```

### 编译 CUDA Kernel
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro/KVzip
sudo ln -sf /usr/local/cuda-12.8 /usr/local/cuda
cd csrc && CUDA_HOME=/usr/local/cuda-12.8 python build.py build_ext --inplace
cd ..
```

### 模型下载 (ModelScope)
```bash
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
```

### 应用补丁 (Patches)
| 文件 | 修改 |
|------|------|
| `model/load.py` | 添加 `import os`，本地模型路径支持 |
| `attention/attn.py` | SDPA 后备 + GQA repeat_interleave + think tag 禁用 |
| `model/template.py` | 移除 `<think>` postfix |
| `csrc/build.py` | 添加 sm_120 目标 |
| `model/load.py` | `get_model_id` 返回本地路径 |

================================================================================
## 1. 快速验证 (Quick Test)
================================================================================

### Patching 验证 + NIAH 单样本测试
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro/KVzip
HF_ENDPOINT=https://hf-mirror.com python -B test.py -m qwen3-1.7b -d needle --kv_type retain --ratio 0.7 --idx 0 --num 1
```

### 完整 Baseline 测试 (自定义 QA)
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro
python -B eval_baseline.py     # 标准 HF generate (5/5)
python -B eval_kvzip.py        # KVzip 不同 ratio (0.3-1.0)
python -B test_final.py        # 最终验证
```

================================================================================
## 2. 多 Ratio 评估 (SQuAD)
================================================================================

### 运行评估 (10 样本 × 9 ratio)
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro/KVzip

# 单个样本
HF_ENDPOINT=https://hf-mirror.com TRANSFORMERS_OFFLINE=1 python -u -B eval.py -m qwen3-1.7b -d squad --idx 0 --num 1

# 批量跑 0-9
for i in 0 1 2 3 4 5 6 7 8 9; do
    timeout 900 bash -c "HF_ENDPOINT=https://hf-mirror.com TRANSFORMERS_OFFLINE=1 python -u -B eval.py -m qwen3-1.7b -d squad --idx \$i --num 1" 2>&1 | tail -5
done
```

### Uniform 基线对比
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro/KVzip
for i in 0 1 2 3 4; do
    timeout 900 bash -c "HF_ENDPOINT=https://hf-mirror.com TRANSFORMERS_OFFLINE=1 python -u -B eval.py -m qwen3-1.7b -d squad --idx \$i --num 1 --level pair-uniform" 2>&1 | tail -5
done
```

### 解析结果
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro/KVzip
python3 -c "
import json, glob, sys
sys.path.insert(0, '.')
from results.metric import f1_score, include_score

def extract_answer(text):
    if '</think>' in text: text = text.split('</think>')[-1]
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    return (lines[-1] if lines else text).strip().rstrip('.')

# === Pair (KVzip learned scoring) ===
folders = sorted(glob.glob('results/squad/*_qwen3-1.7b/output-pair.json'))
print(f'Pair results: {len(folders)} files')

# === Uniform baseline ===
uni_folders = sorted(glob.glob('results/squad/*_qwen3-1.7b/output-pair-uniform.json'))
print(f'Uniform results: {len(uni_folders)} files')
"
```

================================================================================
## 3. 长上下文 Profiling
================================================================================

### 17K tokens + 多 ratio
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro
HF_ENDPOINT=https://hf-mirror.com python -B profile_long.py --tokens 5000
```

### 显存/延迟 Profiling
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro
python -B profile_kvzip.py --all
python -B profile_kvzip.py --baseline   # 仅 baseline
python -B profile_kvzip.py --kvzip      # 仅 KVzip
```

### 34K tokens (极限测试)
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro
HF_ENDPOINT=https://hf-mirror.com python -B profile_long.py --tokens 10000
```

================================================================================
## 4. 核心测试脚本清单
================================================================================

| 脚本 | 用途 | 位置 |
|------|------|------|
| `eval_baseline.py` | Baseline (HF generate) 评测 | `kvzip-repro/` |
| `eval_kvzip.py` | KVzip 手动评测 | `kvzip-repro/` |
| `profile_kvzip.py` | 显存/延迟 profiling | `kvzip-repro/` |
| `profile_long.py` | 长上下文 profiling | `kvzip-repro/` |
| `batch_eval.py` | 批量评估 (轻量版, 未完全测试) | `kvzip-repro/` |
| `report.tex` | 复现报告 (NeurIPS 格式) | `kvzip-repro/` |
| `TEST_RECORD.md` | 本文件 - 测试命令记录 | `kvzip-repro/` |

废弃/调试脚本: `debug_*.py`, `test_*.py` (保留供参考)

================================================================================
## 5. 结果汇总 (Key Results)
================================================================================

### SQuAD (10 样本, 49 问题)
| Ratio | IncludeScore (Pair) | Uniform | Δ |
|-------|------|---------|----|
| 0.9   | 98%  | 97%     | +1% |
| 0.7   | 100% | 99%     | +1% |
| 0.5   | 100% | 100%    | 0%  |
| 0.3   | 100% | 90%     | +10% |
| 0.2   | 100% | 78%     | +22% |
| 0.1   | 90%  | 50%     | +40% |

### 长上下文 (17K tokens)
| Ratio | KV Cache | 节省 | 答案正确 |
|-------|----------|------|---------|
| 1.0   | 2.0 GB   | -    | ✓ |
| 0.7   | 1.4 GB   | 30%  | ✓ |
| 0.5   | 1.0 GB   | 50%  | ✗ |
| 0.3   | 0.6 GB   | 70%  | ✗ |

### NIAH
| Ratio | 答案正确 |
|-------|---------|
| 0.7   | ✓       |
| 0.5   | ✓ (2/64 tokens flipped) |

### 显存
| Method | Peak GPU (800 tok) | KV Cache (17K) |
|--------|--------------------|----------------|
| Baseline (HF) | 3.59 GB | 2.0 GB |
| KVzip | 3.14 GB | 1.4 GB (ratio=0.7) |

================================================================================
## 6. 报告
================================================================================
```bash
cd /mnt/c/Users/wanghong/workspace/Gears/kvzip-repro
pdflatex report.tex
# Output: report.pdf (7 pages)
```
