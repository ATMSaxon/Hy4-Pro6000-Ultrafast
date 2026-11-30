import torch, flashinfer

device = torch.device('cuda')
E, TOPK, H, I = 512, 16, 1536, 1536
w1_fp4 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
w1_sf_lin = torch.randint(1, 120, (E, 2 * I, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w2_fp4 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
w2_sf_lin = torch.randint(1, 120, (E, H, I // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w1_alpha = torch.ones(E, dtype=torch.float32, device=device)
w2_alpha = torch.ones(E, dtype=torch.float32, device=device)

w1_sf_sw = flashinfer.nvfp4_block_scale_interleave(w1_sf_lin.view(torch.uint8).view(E * 2 * I, H // 16)).view(E, 2 * I, H // 16)
w2_sf_sw = flashinfer.nvfp4_block_scale_interleave(w2_sf_lin.view(torch.uint8).view(E * H, I // 16)).view(E, H, I // 16)
layer_bytes = w1_fp4.numel() + w1_sf_lin.numel() + w2_fp4.numel() + w2_sf_lin.numel()
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

print('=== cutlass_fused_moe (NVFP4 W4A4, enable_pdl=True) ===', flush=True)
for B in [1, 8, 32, 64, 128, 256, 512, 768, 1024]:
    x = torch.randn(B, H, dtype=torch.bfloat16, device=device)
    scores = torch.rand(B, E, device=device)
    vals, idx = torch.topk(scores, TOPK, dim=-1)
    idx = idx.to(torch.int32)
    vals = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)
    try:
        x_fp4, x_sf = flashinfer.fp4_quantize(x, torch.ones(1, dtype=torch.float32, device=device))
        quant_scales = [
            torch.ones(E, dtype=torch.float32, device=device),
            w1_sf_sw.view(torch.int32),
            w1_alpha,
            torch.ones(E, dtype=torch.float32, device=device),
            w2_sf_sw.view(torch.int32),
            w2_alpha,
        ]
        for _ in range(5):
            out = flashinfer.cutlass_fused_moe(
                x_fp4, idx, vals, w1_fp4.view(torch.int64), w2_fp4.view(torch.int64),
                torch.bfloat16, quant_scales, input_sf=x_sf,
                enable_pdl=True, use_fused_finalize=True,
            )
        torch.cuda.synchronize()
        iters = 30
        s.record()
        for _ in range(iters):
            x_fp4, x_sf = flashinfer.fp4_quantize(x, torch.ones(1, dtype=torch.float32, device=device))
            out = flashinfer.cutlass_fused_moe(
                x_fp4, idx, vals, w1_fp4.view(torch.int64), w2_fp4.view(torch.int64),
                torch.bfloat16, quant_scales, input_sf=x_sf,
                enable_pdl=True, use_fused_finalize=True,
            )
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / iters
        ms41 = ms * 41
        print(f'B={B:4d} | 1L={ms:6.3f} ms | 41L={ms41:6.2f} ms | eff_BW={(layer_bytes/1e9)/(ms/1e3):6.0f} GB/s | B/41L={B/(ms41/1e3):7.0f} tok/s', flush=True)
    except Exception as ex:
        print(f'B={B:4d} cutlass FAILED: {type(ex).__name__}: {ex}', flush=True)
        break

# Also test b12x with 6D sf layout: [E, M//128, K//64, 32, 4, 4] -> (32, 4, M//128, 4, K//64, E) or similar
print('\n=== b12x_fused_moe (NVFP4 W4A4) ===', flush=True)
try:
    w1_sf_6d = w1_sf_sw.view(E, (2 * I) // 128, (H // 16) // 4, 32, 4, 4)
    w2_sf_6d = w2_sf_sw.view(E, H // 128, (I // 16) // 4, 32, 4, 4)
    fc2_in_scale = torch.ones(E, dtype=torch.float32, device=device)
    in_global_scale = torch.ones(E, dtype=torch.float32, device=device)
    for B in [1, 8, 32, 64, 128, 256, 512, 768, 1024]:
        x = torch.randn(B, H, dtype=torch.bfloat16, device=device)
        scores = torch.rand(B, E, device=device)
        vals, idx = torch.topk(scores, TOPK, dim=-1)
        idx = idx.to(torch.int32)
        vals = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)
        for _ in range(5):
            out = flashinfer.b12x_fused_moe(
                x, w1_fp4, w1_sf_6d, w2_fp4, w2_sf_6d, idx, vals, E, TOPK,
                w1_alpha=w1_alpha, w2_alpha=w2_alpha,
                fc2_input_scale=fc2_in_scale, input_global_scale=in_global_scale,
                activation='silu', quant_mode='nvfp4', source_format='modelopt',
            )
        torch.cuda.synchronize()
        iters = 30
        s.record()
        for _ in range(iters):
            out = flashinfer.b12x_fused_moe(
                x, w1_fp4, w1_sf_6d, w2_fp4, w2_sf_6d, idx, vals, E, TOPK,
                w1_alpha=w1_alpha, w2_alpha=w2_alpha,
                fc2_input_scale=fc2_in_scale, input_global_scale=in_global_scale,
                activation='silu', quant_mode='nvfp4', source_format='modelopt',
            )
        e.record()
        torch.cuda.synchronize()
        ms = s.elapsed_time(e) / iters
        ms41 = ms * 41
        print(f'B={B:4d} | 1L={ms:6.3f} ms | 41L={ms41:6.2f} ms | eff_BW={(layer_bytes/1e9)/(ms/1e3):6.0f} GB/s | B/41L={B/(ms41/1e3):7.0f} tok/s', flush=True)
except Exception as ex:
    import traceback; traceback.print_exc()
