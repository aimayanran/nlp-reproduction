# KVzip Reproduction — Qwen3-1.7B on a single 8 GB GPU

Reproduction of **KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction**
(Kim et al., NeurIPS 2025 Oral) on a small model (Qwen3-1.7B) and consumer hardware.

The study reproduces the paper's compression-accuracy tradeoff, compares learned vs. uniform
head-budget allocation, and profiles memory/latency on long contexts. Full write-up: `report_v2.tex`
(NeurIPS 2025 format) / `report_v2.pdf`.

## Repository layout

```
kvzip-repro/
├── KVzip/              # snu-mllab/KVzip @ 5d84729, with local patches (MIT, see KVzip/LICENSE)
├── eval_baseline.py    # standard HF generate (no compression) — sanity baseline
├── eval_kvzip.py       # quick KVzip run at a single ratio
├── batch_eval.py       # SQuAD multi-ratio sweep from one prefill (RetainCache)
├── profile_kvzip.py    # KV-cache size / peak memory / prefill+score latency
├── profile_long.py     # long-context (5K–34K tokens) profiling
├── PATCHES.diff        # the exact patches applied on top of KVzip @ 5d84729
├── report_v2.tex       # reproduction report (NeurIPS 2025 style)
├── report_v2.pdf       # readable preview of the report
└── TEST_RECORD.md      # full command log
```

`KVzip/` is the original authors' code. It is included here, patched, only to make the reproduction
self-contained; all credit and the MIT license belong to snu-mllab (`KVzip/LICENSE`). The patches we
applied are summarized below and captured verbatim in `PATCHES.diff`.

## Environment

Reference setup (what we tested on): RTX 5060 Laptop (8 GB, Blackwell sm_120), Ubuntu 24.04 (WSL2),
CUDA 12.8.

```bash
conda create -n kvzip python=3.10 -y
conda activate kvzip

# PyTorch 2.8 + CUDA 12.8 (must match the flash-attn wheel below)
pip install torch==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128

pip install transformers==4.51.3 datasets modelscope tqdm

# flash-attn prebuilt wheel for PyTorch 2.8 (required for usable speed with pruned caches)
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post1/flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
```

### Build the custom CUDA kernel

KVzip's non-uniform pruning uses a small CUDA kernel (`tiny_api_cuda`).

```bash
cd KVzip/csrc
CUDA_HOME=/usr/local/cuda-12.8 python build.py build_ext --inplace
cd ../..
```

The build now discovers the `nvidia-*` include directories from the active Python environment
automatically (no hardcoded paths). For Blackwell GPUs the sm_120 target is already added in
`csrc/build.py`; if your CUDA lives at a non-default path, point `CUDA_HOME` at it (a
`ln -sf /usr/local/cuda-12.8 /usr/local/cuda` symlink also works).

## Model

By default the scripts load `Qwen/Qwen3-1.7B` from HuggingFace (downloaded on first run).

```bash
# optional: reuse a local copy instead of downloading
export KVZIP_MODEL=/path/to/Qwen3-1.7B

# optional: use a mirror if HF is slow in your region
export HF_ENDPOINT=https://hf-mirror.com
```

## Running the experiments

All helper scripts are run from the repo root and locate `KVzip/` automatically.

```bash
# 1. Baseline (uncompressed) sanity check
python eval_baseline.py

# 2. Quick KVzip run at a single ratio
python eval_kvzip.py

# 3. Memory / latency profiling
python profile_kvzip.py --all          # KV size, peak memory, prefill+score time
python profile_long.py --tokens 5000   # long-context profile (raise --tokens for 17K/34K)
```

### Reproducing the SQuAD tables (paper's IncludeScore / F1 / EM)

The headline accuracy numbers in the report come from the **official** `KVzip/eval.py`, looped over
samples and parsed with `KVzip/results/metric.py`:

```bash
cd KVzip
# learned per-pair scoring (KVzip), 10 contexts, all ratios
for i in 0 1 2 3 4 5 6 7 8 9; do
    python -u eval.py -m qwen3-1.7b -d squad --idx $i --num 1
done

# uniform head-budget baseline for the ablation
for i in 0 1 2 3 4; do
    python -u eval.py -m qwen3-1.7b -d squad --idx $i --num 1 --level pair-uniform
done
```

`batch_eval.py` is a lighter-weight alternative that sweeps all ratios from a single prefill
(`RetainCache`); note it reports a simple exact/substring accuracy rather than the official
IncludeScore, so use the official `eval.py` path above to reproduce the report's tables.

See `TEST_RECORD.md` for the complete command log.

## Patches applied to KVzip (`PATCHES.diff`)

Base commit: `snu-mllab/KVzip @ 5d84729`. Patched to run on Qwen3 under PyTorch 2.8 / Blackwell:

| File | Change |
|------|--------|
| `attention/attn.py` | SDPA fallback when flash-attn is absent; GQA `repeat_interleave` in the pruned varlen path; disable `<think>` generation |
| `csrc/build.py` | add sm_120 (Blackwell) target; discover `nvidia-*` include dirs from the environment |
| `model/load.py` | resolve `qwen3-*` to a local path via `KVZIP_MODEL`, else the HF id |
| `model/template.py` | drop the Qwen3 `<think>` postfix for clean answer extraction |
| `model/wrapper.py` | minor fix in the chunked path |

## Key results (Qwen3-1.7B)

- SQuAD IncludeScore stays at 98–100% down to a 0.2 cache budget; drops to 90% only at 0.1.
- Learned vs. uniform allocation diverges under heavy compression: at 0.1, 90% vs. 50%.
- 17K-token context: a 0.7 budget cuts the KV cache 2.0 → 1.4 GB (30%) with no accuracy loss;
  below 0.5 the queried fact is lost.
- One-time prefill+scoring ≈ 13 s at 17K tokens (grows super-linearly); pruning < 1 s.

## Citation

```bibtex
@inproceedings{kim2025kvzip,
  title     = {KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction},
  author    = {Kim, Jang-Hyun and Kim, Jinuk and Kwon, Sangwoo and Lee, Jae W. and Yun, Sangdoo and Song, Hyun Oh},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025}
}
```

Original code: https://github.com/snu-mllab/KVzip (MIT).
