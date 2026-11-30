import time, torch, flashinfer

device = torch.device('cuda')
print('GPU:', torch.cuda.get_device_name(0), 'cap:', torch.cuda.get_device_capability(0))

# 1. Raw GDDR7 bandwidth
src = torch.empty(512 * 1024 * 1024, dtype=torch.float32, device=device)  # 2 GB
dst = torch.empty_like(src)
for _ in range(5): dst.copy_(src)
torch.cuda.synchronize()
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record()
for _ in range(20): dst.copy_(src)
e.record()
torch.cuda.synchronize()
ms = s.elapsed_time(e) / 20
print(f'Raw GDDR7 copy (2GB R + 2GB W = 4GB): {ms:.3f} ms -> {4.0 / (ms / 1e3):.1f} GB/s')
del src, dst
torch.cuda.empty_cache()

# 2. Exact Hy4-flash MoE layer geometry: E=512, topk=16, H=1536, I=1536
E, TOPK, H, I = 512, 16, 1536, 1536
# Allocate 1 layer of NVFP4 weights (modelopt layout)
w1_fp4 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
w1_sf  = torch.randint(1, 120, (E, 2 * I, H // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w2_fp4 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
w2_sf  = torch.randint(1, 120, (E, H, I // 16), dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
w1_alpha = torch.ones(E, dtype=torch.float32, device=device)
w2_alpha = torch.ones(E, dtype=torch.float32, device=device)
fc2_in_scale = torch.ones(E, dtype=torch.float32, device=device)
in_global_scale = torch.ones(E, dtype=torch.float32, device=device)

layer_bytes = w1_fp4.numel() + w1_sf.numel() + w2_fp4.numel() + w2_sf.numel()
print(f'1 MoE layer NVFP4 bytes: {layer_bytes / 1e9:.3f} GB (41 layers = {41 * layer_bytes / 1024**3:.2f} GiB)')

for qmode in ['nvfp4', 'w4a16']:
    print(f'\n=== b12x_fused_moe (quant_mode={qmode}, E={E}, topk={TOPK}, H={H}, I={I}) ===')
    for B in [1, 8, 32, 64, 128, 256, 512, 768, 1024]:
        x = torch.randn(B, H, dtype=torch.bfloat16, device=device)
        # Uniform random distinct topk experts per token (realistic worst-case load)
        scores = torch.rand(B, E, device=device)
        vals, idx = torch.topk(scores, TOPK, dim=-1)
        idx = idx.to(torch.int32)
        vals = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.float32)
        uniq = idx.unique().numel()
        try:
            # warmup
            for _ in range(5):
                out = flashinfer.b12x_fused_moe(
                    x, w1_fp4, w1_sf, w2_fp4, w2_sf, idx, vals, E, TOPK,
                    w1_alpha=w1_alpha, w2_alpha=w2_alpha,
                    fc2_input_scale=fc2_in_scale if qmode == 'nvfp4' else None,
                    input_global_scale=in_global_scale if qmode == 'nvfp4' else None,
                    activation='silu', quant_mode=qmode, source_format='modelopt',
                )
            torch.cuda.synchronize()
            iters = 30
            s.record()
            for _ in range(iters):
                out = flashinfer.b12x_fused_moe(
                    x, w1_fp4, w1_sf, w2_fp4, w2_sf, idx, vals, E, TOPK,
                    w1_alpha=w1_alpha, w2_alpha=w2_alpha,
                    fc2_input_scale=fc2_in_scale if qmode == 'nvfp4' else None,
                    input_global_scale=in_global_scale if qmode == 'nvfp4' else None,
                    activation='silu', quant_mode=qmode, source_format='modelopt',
                )
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / iters
            active_gb = (uniq / E) * layer_bytes / 1e9
            eff_bw = active_gb / (ms / 1e3)
            ms41 = ms * 41
            print(f'B={B:4d} | uniq_exp={uniq:3d}/512 | 1L={ms:6.3f} ms | 41L={ms41:6.2f} ms | eff_BW={eff_bw:6.0f} GB/s | B/41L={B/(ms41/1e3):7.0f} tok/s')
        except Exception as ex:
            print(f'B={B:4d} FAILED: {type(ex).__name__}: {ex}')
            break
