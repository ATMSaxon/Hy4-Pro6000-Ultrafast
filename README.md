# Hy4-Pro6000-Ultrafast

Single-GPU **4,300+ tok/s E2E / 6,160+ tok/s peak decode** inference stack for **Tencent Hy4-flash (220B MoE)** on **1× NVIDIA RTX PRO 6000 Blackwell (96 GiB GDDR7, SM120)** built on SGLang.

---

## Highlights

Running a **220B-parameter** MoE model (`tencent/Hy4-flash`: 42 layers, 512 routed experts/layer top-16, 63.4B Engram table, 12 Sparse MLA + 30 Sliding-Window MLA layers, built-in 5-layer DFly2 block-parallel drafter) at **256 concurrency on a single 96 GiB GPU** requires solving both **VRAM residency** and **SM120 compute/bandwidth bottlenecks** without degrading generation quality:

1. **Zero-Copy Pinned CPU RAM UVA Engram & Embeddings (`HY4_ENGRAM_CPU=1`, `HY4_EMBED_CPU=1`)**
   - Moves the **61.5 GiB FP8 Engram table** (layers `1, 11, 21, 31`) and **742 MiB BF16 `embed_tokens`** into pinned host RAM, gathered directly on-GPU over PCIe 5.0 ×16 (`54 GB/s`) via CUDA-Graph-safe Triton UVA kernels.
   - Measured latency: **`0.12 ms` total across all 4 Engram layers @ `B=256`** (`0.60 ms` @ `B=1024`), **`0.00` bit-exact diff** on `embed_tokens`, freeing **62.2 GiB VRAM**.
2. **Direct SM120 W4A4 NVFP4 Grouped MoE (`HY4_NVFP4_EXPERTS=1`)**
   - Loads `Avifenesh/Hy4-flash-NVFP4` (MSE-optimized two-level ModelOpt NVFP4, 0.66% rel error vs BF16, **77.8 GiB** for all 41 MoE layers) directly into `flashinfer.cutlass_fused_moe` with **PDL (`enable_pdl=True`)**, **`use_fused_finalize=True`**, zero-sync GPU dynamic input quantization, and verified **`[up, gate]`** row ordering (`cos = 0.9887` vs BF16 reference on Layer 1).
   - Microbenchmarked **`63.3 ms` @ `B=256`** and **`72.8 ms` @ `B=1024`** (only `+9.5 ms` for 4× tokens because all 512 experts are already active at `B=256`).
3. **Online Block-128 FP8 Dense Quantization (`HY4_DENSE_FP8=1`)**
   - Online-quantizes remaining BF16 heavy MLPs (`layers.0.mlp`, 41× `shared_experts`, 41× `routed_latent_{down,up}`) to exact 128×128 block FP8 E4M3 at load time, reclaiming **~1.1 GiB VRAM** and accelerating dense GEMMs while keeping `lm_head` and `kv_b_proj` in BF16.
4. **Custom SM120 FP8 Tensor-Core Scaled-FP8 Sparse MLA Kernel ([`kernels/fp8_tc_sparse_mla.py`](kernels/fp8_tc_sparse_mla.py))**
   - SGLang's default `triton_sparse_mla` dequantizes `fp8_ds_mla` KV rows (`656 B/token`: 512 FP8 NoPE + 4×FP32 scales + 64 BF16 RoPE) back to BF16 before `tl.dot`, hitting SM120's BF16 Tensor Core ceiling (`57.75 ms` across 47 layers @ `B=1024`).
   - Our custom Triton kernel quantizes `Q` per 128-dim group in registers once before the KV loop, executes **both QK and PV directly on SM120 FP8 Tensor Cores** (`BLOCK_K=64, num_stages=1`), and natively fuses Hy4-flash's learnable **`attn_sink`**.
   - Measured **`1.85×` faster attention** (`57.75 ms → 31.24 ms` across 47 layers @ `B=1024`, saving **`26.5 ms/step`**) with **`cos = 0.9996+`** parity vs BF16-TC.
5. **DFly2 Block-Parallel Speculative Decoding + Full `target_verify` CUDA Graphs**
   - Integrates SGLang DFly2 (PR `#51938`) with an on-load NVFP4→FP8/BF16 dequantizer for the bundled 5-layer DFly2 drafter (`~0.75 GiB` GPU footprint, 0 extra KV via KV-Share & Index-Share).
   - Captures `target_verify` CUDA Graphs for `bs=[1, 2, 4, 8, 16, 32, 64, 128, 192, 256]` in **`~11–13 s`**.

---

## Real-Silicon Benchmarks

**Testbed**: `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (96 GiB GDDR7, 500W TDP, SM120, `1,360 GB/s` measured copy BW), PCIe 5.0 ×16 (`54 GB/s`), 342 GiB host RAM, CUDA 13.0 / PyTorch 2.14.1+cu130 / FlashInfer 0.7.1 / `sglang-kernel 0.4.11`.

### End-to-End & Steady-State Decode Progression (`C = 256`, single GPU)

| Milestone | Configuration | KV Pool (`#tokens`) | `C=1` E2E Out | `C=64` Steady | `C=128` Steady | `C=256` E2E Out | `C=256` Steady Decode (Peak / Sustained) |
|---|---|---:|---:|---:|---:|---:|---:|
| **M1** | Eager, BF16 KV, BF16 Dense, No DFly2 | 44,224 (BF16) | `7.5 tok/s` | `302 tok/s` (C=32) | `873 tok/s` | `954 tok/s` (64t) | `2,082 tok/s` (B=229, 27 queued) |
| **M2** | + UVA Embed + FP8 Dense + Scaled FP8 KV + Decode CUDA Graph | 67,328 (FP8) | `59.2 tok/s` | `1,867 tok/s` | — | `3,782 tok/s` (128t) | `5,304 / 4,687 tok/s` |
| **M2+** | M2 + High-KV (`mem_fraction=0.975`, concise graphs) | **160,896 (FP8)** | `~68 tok/s` | — | — | `3,515–3,617 tok/s` (260–450t) | `5,285 / 3,443–3,656 tok/s` |
| **M3** | + DFly2 (`block_size=4`) + `target_verify` CUDA Graph (BF16-TC MLA) | 88,704 (FP8) | `112.1 tok/s` | `2,761 tok/s` | `3,530 tok/s` | `3,992 tok/s` (260t) | `4,383 / 4,262 tok/s` |
| **M4 (Champion)** | **M3 + Custom SM120 FP8-TC Sparse MLA (`BK=64, ns=1`)** | **88,704 (FP8)** | **`113.5 tok/s`** | **`2,973 tok/s`** | **`4,469 tok/s`** | **`4,309.9 tok/s`** (`9,801` total) | **`6,162.3 / 4,794.0 tok/s`** (`0` queued) |

> Measured with `benchmarks/bench_concurrent.py --max-tokens 260 --shared-prefix-words 200 --temperature 0.0` (0 queued requests at `C=256`, `cuda_graph=True`, average DFly2 accept length `2.50–2.98 / 4`).

### Microbenchmarks (SM120 Real Silicon)

- **FP8-TC vs BF16-TC Scaled-FP8 Sparse MLA (`B=1024`, 65K-row KV pool)**:
  - Sparse 12L (`H=32, topk=2048`): `21.27 ms` → **`11.49 ms`** (**1.85×**, `cos = 0.99961`)
  - SWA 30L (`H=64, topk=512`): `27.64 ms` → **`14.98 ms`** (**1.85×**, `cos = 0.99960`)
  - DFly2 5L (`H=32, topk=2048`): `8.84 ms` → **`4.77 ms`** (**1.85×**, `cos = 0.99961`)
  - **Total 47L**: `57.75 ms` → **`31.24 ms`** (**`-26.51 ms/step`**)
- **W4A4 NVFP4 Grouped MoE (`flashinfer.cutlass_fused_moe`, `E=512, topk=16, H=1536, I=1536`, uniform worst-case routing, 41 layers)**:
  - `B=1`: `8.88 ms` | `B=64`: `51.50 ms` | `B=256`: **`63.30 ms`** | `B=1024`: **`72.75 ms`**
- **Zero-Copy Pinned CPU UVA Engram (4 layers)**:
  - `B=256`: **`0.121 ms`** | `B=1024`: **`0.599 ms`** (0.00 GiB VRAM)

---

## Repository Structure

```text
Hy4-Pro6000-Ultrafast/
├── patches/
│   ├── SGLANG_BASE_COMMIT.txt         # Pinned sgl-project/sglang base commit
│   └── sglang-hy4-sm120.patch         # Unified patch against SGLang main
├── kernels/
│   └── fp8_tc_sparse_mla.py           # Standalone SM120 FP8 Tensor-Core Sparse MLA kernel
├── scripts/
│   ├── setup.sh                       # Clone SGLang @ pinned commit, apply patch, editable install
│   ├── prepare_model_config.py        # Build SGLang symlink wrapper + FP8/NVFP4 config.json
│   ├── serve_dfly.sh                  # Launch M4 Champion (DFly2 + FP8-TC MLA)
│   └── serve_high_kv.sh               # Launch M2+ High-KV mode (160K FP8 KV tokens)
└── benchmarks/
    ├── bench_concurrent.py            # Concurrent OpenAI API throughput benchmark (C=1..256)
    ├── bench_fp8_tc_mla.py            # FP8-TC vs BF16-TC Sparse MLA microbenchmark
    ├── bench_w4a4_moe.py              # SM120 NVFP4 MoE microbenchmark
    ├── bench_sm120_roofline.py        # GDDR7 copy BW & MoE roofline microbenchmark
    ├── bench_dense_proj.py            # Dense / MLA projection benchmark
    └── test_moe_parity.py             # Real Layer-1 NVFP4 numerical parity test
```

---

## Quickstart

### 1. Prerequisites
- **GPU**: `1× NVIDIA RTX PRO 6000 Blackwell` (96 GiB VRAM, SM120) — Server Edition (500–600W TDP) recommended.
- **Host RAM**: `≥ 128 GiB` (≥ 256 GiB recommended; ~62.2 GiB pinned for Engram + `embed_tokens`).
- **PCIe**: PCIe 5.0 ×16 recommended for sub-millisecond UVA Engram gathers.
- **Software**: CUDA 13.0+, PyTorch 2.14+cu130 (or compatible SM120 build), `flashinfer >= 0.7.1`, `sglang-kernel >= 0.4.11`.

### 2. Install Patched SGLang
```bash
git clone https://github.com/ATMSaxon/Hy4-Pro6000-Ultrafast.git
cd Hy4-Pro6000-Ultrafast
bash scripts/setup.sh
```

### 3. Download Checkpoint & Prepare Config Wrapper
```bash
# Download Avifenesh/Hy4-flash-NVFP4 (~161 GB)
huggingface-cli download Avifenesh/Hy4-flash-NVFP4 --local-dir /data/Hy4-flash-NVFP4

# Build symlink wrapper with SGLang FP8+NVFP4 config.json
python3 scripts/prepare_model_config.py \
  --src /data/Hy4-flash-NVFP4 \
  --dst /data/Hy4-flash-NVFP4-sglang
```

### 4. Serve

**Mode A — Maximum Throughput (M4 Champion: DFly2 + FP8-TC Sparse MLA, `4,310 tok/s E2E / 6,162 tok/s peak @ C=256`)**:
```bash
MODEL_PATH=/data/Hy4-flash-NVFP4-sglang bash scripts/serve_dfly.sh
```

**Mode B — Maximum KV Capacity (M2+ High-KV: `160,896` FP8 KV tokens, no DFly2)**:
```bash
MODEL_PATH=/data/Hy4-flash-NVFP4-sglang bash scripts/serve_high_kv.sh
```

### 5. Benchmark
```bash
python3 benchmarks/bench_concurrent.py \
  --url http://127.0.0.1:30000 \
  --model /data/Hy4-flash-NVFP4-sglang \
  --concurrency 256 \
  --max-tokens 260 \
  --shared-prefix-words 200 \
  --temperature 0.0
```

---

## Known Limitations & Roadmap

- **Hybrid SWA KV Pool (In Progress)**: Currently SGLang allocates full KV pages for all 42 layers (`hybrid_swa=False`). Splitting the 30 Sliding-Window (`window=512`) layers into a bounded SWA pool while keeping only the 12 Sparse MLA layers in the full pool will increase effective long-context KV capacity by **~3×** (`9.46 KB/tok` vs `30.9 KB/tok`), enabling higher simultaneous concurrency on multi-thousand-token generations.
- **Non-Greedy (`temperature > 0`) DFly2 Rejection Sampling with FlashInfer 0.7.1**: Greedy (`temperature=0.0`) DFly2 and non-speculative M2/M2+ (`temperature=0.8`) are verified clean. Under `temperature > 0` with DFly2 + FlashInfer `0.7.1`, `sgl_kernel/speculative/sampling.cuh` required adapting `DeviceSamplingFromProb` to FlashInfer 0.7.1's 7-argument signature; rare fallback edge cases in residual rejection sampling are currently under audit — for strict structured JSON at `temperature > 0`, use `serve_high_kv.sh` (non-speculative) until that audit closes.
- **DFly2 Block Size Tuning**: Default `DFLY_BLOCK_SIZE=4` is benchmarked; native `block_size=5/6` sweep and grouped-Q KV reuse for DFly2 verification are planned next.

---

## Credits & References

- [Tencent Hy4-flash](https://huggingface.co/tencent/Hy4-flash-FP8) & [`Avifenesh/Hy4-flash-NVFP4`](https://huggingface.co/Avifenesh/Hy4-flash-NVFP4)
- [SGLang](https://github.com/sgl-project/sglang) (including upstream Hy4-flash Triton Sparse MLA PR `#53242` and DFly2 PR `#51938`)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (`cutlass_fused_moe` SM120 W4A4 NVFP4)
- Architectural inspiration from [`basetenlabs/deepseek-ultrafast`](https://github.com/basetenlabs/deepseek-ultrafast)

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
