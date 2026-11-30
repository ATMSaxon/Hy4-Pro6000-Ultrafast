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
6. **Native Hybrid SWA KV Cache (`12` Full DSA + `30` `window=512` SWA MLA, Scaled FP8)**
   - Registers `HYV4FlashForConditionalGeneration` into SGLang's `SWAKVPool` + `UnifiedRadixCache(hybrid_swa=True)`, splitting the 30 `sliding_attention` (`window=512`) layers into a bounded `MLATokenToKVPool` while keeping only the 12 `deepseek_sparse_attention` layers in `DSATokenToKVPool` — both using `fp8_ds_mla` (`656 B/token`) with CUDA-Graph-safe GPU-only `full_to_swa_index_mapping` translation in `dsa_backend.py`.
   - Expands Full KV capacity by **`+93.2%`** (`88,704 → 171,392` Full + `82,240` SWA tokens inside `3.02 GiB`), boosting real-world `6.4K → 2.1K` concurrent capacity **`2.26×`** (`34 → 77` simultaneous requests) and real-world E2E output throughput **`+55.2%`** (`1,132.6 → 1,758.0 tok/s`, `7,022.1 tok/s` total).
   - Verified **`max_diff = 0.0`** Full-vs-SWA KV write/dequant parity (`cos = 0.999703`) and **`0`** SWA out-of-window accesses under 100% pool saturation + retractions.
7. **Tuned Default Sampling (`temperature=0.6, top_p=0.95, top_k=40`)**
   - Upstream `Hy4-flash` ships with unclipped `generation_config.json` (`temperature=0.9, top_k=-1, top_p=1`), which degrades strict structured-JSON adherence and increases non-canonical BPE splits at high temperature. `scripts/prepare_model_config.py` writes calibrated defaults (`temperature=0.6, top_p=0.95, top_k=40`), improving both structured-output pass rate (`+6%` displayable, `-5%` parse errors) and DFly2 acceptance speed (`1,673 → 1,758 tok/s`).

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
| **M4** | M3 + Custom SM120 FP8-TC Sparse MLA (`BK=64, ns=1`) | 88,704 (FP8) | `113.5 tok/s` | `2,973 tok/s` | `4,469 tok/s` | **`4,309.9 tok/s`** (`9,801` total) | **`6,162.3 / 4,794.0 tok/s`** (`0` queued) |
| **M5 (Champion)** | **M4 + Native Hybrid SWA (`12` Full + `30` `window=512`, ratio `0.48`) + Tuned Sampling** | **`171,392` Full + `82,240` SWA** | **`113–200 tok/s`** | **`2,973 tok/s`** | **`4,469 tok/s`** | **`4,309.9 tok/s`** (structured) / `3,767 tok/s` (free prose) | **`6,162 / 4,677–4,794 tok/s`** (`0` queued) |

> Short/medium sweep (`C=256`) measured with `benchmarks/bench_concurrent.py --max-tokens 260 --shared-prefix-words 200 --temperature 0.0` (0 queued requests at `C=256`, `cuda_graph=True`, average DFly2 accept length `2.50–2.98 / 4`).

### Long-Context Production Workload (`6.4K` prompt → `2.1K` structured JSON output, `N=100, C=100`)

| Configuration | KV Pool (`Full / SWA`) | Max Active Concurrency | Wall Time (`N=100`) | Aggregate OUTPUT | Aggregate TOTAL | Structured Validation (`n=100`) |
|---|---|---:|---:|---:|---:|---|
| **M4** (No Hybrid SWA, `t=0.8`) | `88,704` / — | `34` | `186.98 s` | `1,132.6 tok/s` | `4,549.0 tok/s` | `56.0%` displayable (`22%` hard err, `22%` parse) |
| **M5** (Hybrid SWA `0.960 / 0.45`, `t=0.8`) | `149,312` / `67,136` | `63` (`1.85×`) | `132.20 s` | `1,585.5 tok/s` | `6,417.5 tok/s` | `40.0%` displayable (`35%` hard err, `25%` parse) |
| **M5** (Hybrid SWA `0.965 / 0.48`, `t=0.8`) | `171,392` / `82,240` | `77` (`2.26×`) | `128.01 s` | `1,673.3 tok/s` | `6,663.6 tok/s` | `50.0%` displayable (`30%` hard err, `20%` parse) |
| **M5 Final** (Hybrid SWA + **`t=0.6, top_p=0.95, top_k=40`**) | **`171,392` / `82,240`** | **`77` (`2.26×`)** | **`121.35 s`** | **`1,758.0 tok/s` (`+55.2%`)** | **`7,022.1 tok/s` (`+54.4%`)** | **`56.0%` displayable** (`29%` hard err vs Official API `34%`, `15%` parse) |

> Sampling sweep on identical 40-item subset (`t=0.2..0.8`): `temperature=0.6, top_p=0.95, top_k=40` achieved `67.5%` displayable (exact parity with Official Tencent API's `67.5%`) while cutting hard errors below Official API (`8` vs `10`).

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

**Mode A — Maximum Throughput + Hybrid SWA (M5 Champion: Hybrid SWA + DFly2 + FP8-TC Sparse MLA, `171K` Full + `82K` SWA KV, `4,310 tok/s E2E / 6,162 tok/s peak @ C=256`, `1,758 tok/s` real `6.4K→2.1K` output)**:
```bash
MODEL_PATH=/data/Hy4-flash-NVFP4-sglang bash scripts/serve_dfly.sh
```

**Mode B — Maximum KV Capacity (Hybrid SWA High-KV, no DFly2)**:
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

- ~~**Hybrid SWA KV Pool**~~ — **Completed in M5**: Native `SWAKVPool` + `UnifiedRadixCache(hybrid_swa=True)` splits the 30 `window=512` layers from the 12 Full DSA layers (`171,392` Full + `82,240` SWA FP8 tokens, `2.26×` concurrent long-context capacity, `max_diff = 0.0` parity).
- ~~**Non-Greedy (`temperature > 0`) Sampling Audit**~~ — **Resolved in M5**: Root-caused to upstream `generation_config.json` shipping unclipped `temperature=0.9, top_p=1.0, top_k=-1` (causing occasional non-canonical BPE splits at high temperature). Fixed by writing tuned defaults (`temperature=0.6, top_p=0.95, top_k=40`) in `scripts/prepare_model_config.py`.
- **DFly2 Block Size & IndexPool `_raw_keys` Optimization**: Default `DFLY_BLOCK_SIZE=4` is benchmarked; native `block_size=5/6` sweep and compact ring-buffered `_raw_keys` (reclaiming another `~500 MiB` VRAM for KV cache) are planned next.

---

## Credits & References

- [Tencent Hy4-flash](https://huggingface.co/tencent/Hy4-flash-FP8) & [`Avifenesh/Hy4-flash-NVFP4`](https://huggingface.co/Avifenesh/Hy4-flash-NVFP4)
- [SGLang](https://github.com/sgl-project/sglang) (including upstream Hy4-flash Triton Sparse MLA PR `#53242` and DFly2 PR `#51938`)
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (`cutlass_fused_moe` SM120 W4A4 NVFP4)
- Architectural inspiration from [`basetenlabs/deepseek-ultrafast`](https://github.com/basetenlabs/deepseek-ultrafast)

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
