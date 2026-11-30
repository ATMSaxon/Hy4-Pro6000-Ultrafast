#!/usr/bin/env python3
"""Prepare an SGLang-compatible symlink wrapper + config.json for Avifenesh/Hy4-flash-NVFP4.

Combines:
  - Avifenesh/Hy4-flash-NVFP4 weights (NVFP4 routed experts + FP8 attention + FP8 Engram + DFly2)
  - tencent/Hy4-flash-FP8 block-128 FP8 quantization_config
  - modules_to_not_convert rules:
      * keeps mlp.experts excluded from Fp8Config (handled directly by CutlassNVFP4MoE)
      * allows online block-128 FP8 quantization (HY4_DENSE_FP8=1) for layers.0.mlp,
        routed_latent_{down,up}, and shared_experts to reclaim ~1.1 GiB VRAM.
"""

import argparse
import json
import os
import urllib.request
from pathlib import Path

OFFICIAL_FP8_CONFIG_URL = (
    "https://huggingface.co/tencent/Hy4-flash-FP8/raw/main/config.json"
)


def _keep_in_not_convert(module_name: str, enable_dense_fp8: bool) -> bool:
    if not enable_dense_fp8:
        return True
    for pat in (
        "layers.0.mlp.",
        "mlp.routed_expert_down_proj",
        "mlp.routed_expert_up_proj",
        "mlp.routed_latent_down",
        "mlp.routed_latent_up",
        "mlp.shared_experts.",
    ):
        if pat in module_name:
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        required=True,
        help="Path to downloaded Avifenesh/Hy4-flash-NVFP4 checkpoint directory.",
    )
    ap.add_argument(
        "--dst",
        required=True,
        help="Output symlink wrapper directory to pass to SGLang --model-path.",
    )
    ap.add_argument(
        "--fp8-config-path",
        default=None,
        help="Optional local path to tencent/Hy4-flash-FP8 config.json (fetched from HF if omitted).",
    )
    ap.add_argument(
        "--no-dense-fp8",
        action="store_true",
        help="Keep shared_experts, routed_latent, and layer-0 MLP in BF16 instead of online FP8.",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Default sampling temperature written to generation_config.json (default: 0.6).",
    )
    ap.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Default top_p written to generation_config.json (default: 0.95).",
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=40,
        help="Default top_k written to generation_config.json (default: 40).",
    )
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    for entry in os.listdir(src):
        if entry in (
            "config.json",
            "generation_config.json",
            "hf_quant_config.json",
            "quant_config.json",
        ):
            continue
        sp, dp = src / entry, dst / entry
        if dp.is_symlink() or dp.exists():
            dp.unlink()
        dp.symlink_to(sp)

    # Write tuned generation_config.json (upstream ships unclipped temp=0.9, top_p=1, top_k=-1)
    src_gc = src / "generation_config.json"
    if src_gc.exists():
        gcfg = json.loads(src_gc.read_text())
        gcfg["temperature"] = args.temperature
        gcfg["top_p"] = args.top_p
        gcfg["top_k"] = args.top_k
        (dst / "generation_config.json").write_text(json.dumps(gcfg, indent=2) + "\n")
        print(
            f"Wrote {dst / 'generation_config.json'} "
            f"(temperature={args.temperature}, top_p={args.top_p}, top_k={args.top_k})"
        )

    cfg = json.loads((src / "config.json").read_text())
    if args.fp8_config_path:
        fp8_cfg = json.loads(Path(args.fp8_config_path).read_text())
    else:
        with urllib.request.urlopen(OFFICIAL_FP8_CONFIG_URL, timeout=30) as resp:
            fp8_cfg = json.loads(resp.read())

    qcfg = fp8_cfg.get("quantization_config") or fp8_cfg["text_config"]["quantization_config"]
    qcfg = json.loads(json.dumps(qcfg))  # deep copy

    mtnc = [
        m
        for m in qcfg.get("modules_to_not_convert", [])
        if _keep_in_not_convert(m, enable_dense_fp8=not args.no_dense_fp8)
    ]
    for layer_id in range(1, 42):
        mtnc.append(f"model.layers.{layer_id}.mlp.experts")
        mtnc.append(f"language_model.model.model.layers.{layer_id}.mlp.experts")
    qcfg["modules_to_not_convert"] = mtnc

    cfg["quantization_config"] = qcfg
    cfg["language_model_only"] = True
    cfg.setdefault("text_config", {})["quantization_config"] = qcfg
    cfg["text_config"]["hy4_nvfp4_experts"] = True

    out_path = dst / "config.json"
    out_path.write_text(json.dumps(cfg, indent=2))
    print(f"Wrote {out_path} (modules_to_not_convert={len(mtnc)}, dense_fp8={not args.no_dense_fp8})")


if __name__ == "__main__":
    main()
