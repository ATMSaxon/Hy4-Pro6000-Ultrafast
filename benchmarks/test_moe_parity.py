import argparse
import torch, flashinfer
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--shard", required=True, help="Path to Hy4-flash-NVFP4/model-experts-L01.safetensors")
args = ap.parse_args()

device = torch.device('cuda')
f = args.shard
with safe_open(f, framework='pt', device='cuda') as sf:
    gw = sf.get_tensor('model.layers.1.mlp.experts.gate_proj.weight')
    gs = sf.get_tensor('model.layers.1.mlp.experts.gate_proj.weight_scale')
    g2 = sf.get_tensor('model.layers.1.mlp.experts.gate_proj.weight_scale_2')
    uw = sf.get_tensor('model.layers.1.mlp.experts.up_proj.weight')
    us = sf.get_tensor('model.layers.1.mlp.experts.up_proj.weight_scale')
    u2 = sf.get_tensor('model.layers.1.mlp.experts.up_proj.weight_scale_2')
    dw = sf.get_tensor('model.layers.1.mlp.experts.down_proj.weight')
    ds = sf.get_tensor('model.layers.1.mlp.experts.down_proj.weight_scale')
    d2 = sf.get_tensor('model.layers.1.mlp.experts.down_proj.weight_scale_2')

print('shapes:', gw.shape, gs.shape, g2.shape, 'dtypes:', gw.dtype, gs.dtype, g2.dtype)
print('g2==u2 all?', torch.equal(g2, u2), 'g2 range:', g2.min().item(), g2.max().item(), 'd2 range:', d2.min().item(), d2.max().item())

# Exact FP32 dequantizer for 1 expert to check reference
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=device)
def dequant_expert(w_u8, s_fp8, s2):
    # w_u8: [out, in//2], s_fp8: [out, in//16], s2: scalar
    lo = E2M1[(w_u8 & 0xF).long()]
    hi = E2M1[((w_u8 >> 4) & 0xF).long()]
    q = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], w_u8.shape[1] * 2)
    s = s_fp8.float().repeat_interleave(16, dim=-1) * s2.float()
    return q * s

torch.manual_seed(42)
B, H, I, E, TOPK = 8, 1536, 1536, 512, 16
x = torch.randn(B, H, dtype=torch.bfloat16, device=device) * 0.5
scores = torch.rand(B, E, device=device)
vals, idx = torch.topk(scores, TOPK, dim=-1)
idx = idx.to(torch.int32)
vals = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)

# Exact reference on GPU
ref = torch.zeros(B, H, dtype=torch.float32, device=device)
for b in range(B):
    xb = x[b].float()
    for k in range(TOPK):
        e = idx[b, k].item()
        wg = dequant_expert(gw[e], gs[e], g2[e])
        wu = dequant_expert(uw[e], us[e], u2[e])
        wd = dequant_expert(dw[e], ds[e], d2[e])
        h = torch.nn.functional.silu(xb @ wg.T) * (xb @ wu.T)
        ref[b] += vals[b, k] * (h @ wd.T)

# Fuse gate & up: test BOTH [gate, up] and [up, gate] ordering!
s2_w1 = torch.maximum(g2, u2)
gs_adj = (gs.float() * (g2 / s2_w1)[:, None, None]).to(torch.float8_e4m3fn)
us_adj = (us.float() * (u2 / s2_w1)[:, None, None]).to(torch.float8_e4m3fn)

for order_name, (w_a, w_b, s_a, s_b) in [
    ('[gate, up]', (gw, uw, gs_adj, us_adj)),
    ('[up, gate]', (uw, gw, us_adj, gs_adj)),
]:
    w1 = torch.cat([w_a, w_b], dim=1).contiguous()
    w1s = torch.cat([s_a, s_b], dim=1).contiguous()
    w1s_sw = flashinfer.nvfp4_block_scale_interleave(w1s.view(torch.uint8).view(E * 2 * I, H // 16)).view(E, 2 * I, H // 16)
    w2s_sw = flashinfer.nvfp4_block_scale_interleave(ds.view(torch.uint8).view(E * H, I // 16)).view(E, H, I // 16)

    # Dynamic a1_gs
    amax_x = x.abs().amax().float().clamp(min=1e-6)
    a1_gs = (448.0 * 6.0 / amax_x).reshape(1) # global scale for fp4_quantize
    x_fp4, x_sf = flashinfer.fp4_quantize(x, a1_gs)
    a2_gs = torch.full((E,), 10.0, dtype=torch.float32, device=device)

    quant_scales = [
        torch.full((E,), a1_gs.item(), dtype=torch.float32, device=device),
        w1s_sw.view(torch.int32),
        s2_w1 / a1_gs.item(),
        a2_gs,
        w2s_sw.view(torch.int32),
        d2 / a2_gs,
    ]
    out = flashinfer.cutlass_fused_moe(
        x_fp4, idx, vals, w1.view(torch.int64), dw.view(torch.int64),
        torch.bfloat16, quant_scales, input_sf=x_sf,
        enable_pdl=True, use_fused_finalize=True,
    )
    out = out[0] if isinstance(out, (list, tuple)) else out
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    rel = (out.float() - ref).norm().item() / ref.norm().item()
    print(f'cutlass_fused_moe {order_name}: cos={cos:.6f}, rel_err={rel:.5f}, out_std={out.float().std().item():.5f}, ref_std={ref.std().item():.5f}')

    # Also test b12x_fused_moe (w4a16) for comparison!
    out_w4a16 = flashinfer.b12x_fused_moe(
        x, w1, w1s, dw, ds, idx, vals, E, TOPK,
        w1_alpha=s2_w1, w2_alpha=d2,
        activation='silu', quant_mode='w4a16', source_format='modelopt',
    )
    cos16 = torch.nn.functional.cosine_similarity(out_w4a16.float().flatten(), ref.flatten(), dim=0).item()
    rel16 = (out_w4a16.float() - ref).norm().item() / ref.norm().item()
    print(f'b12x_fused_moe w4a16 {order_name}: cos={cos16:.6f}, rel_err={rel16:.5f}, out_std={out_w4a16.float().std().item():.5f}')
