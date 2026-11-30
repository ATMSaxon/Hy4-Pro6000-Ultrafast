import torch, flashinfer

device = torch.device('cuda')
s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

def bench(fn, iters=30, warmup=5):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters): fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

# Hy4-flash exact dimensions:
# Hidden D=3072, Vocab=120832, 42 layers (1 dense + 41 MoE)
# Per MoE layer dense ops:
#   q_a: 3072->1024, q_b: 1024->(32*256=8192 sparse or 64*256=16384 swa)
#   kv_a: 3072->576, o_proj: (8192 or 16384)->3072
#   moe_latent_down: 3072->1536, moe_latent_up: 1536->3072
#   shared_expert: 3072->1536*2 (gate+up), 1536->3072 (down)  (approx, let's test both 1536 and 3072)
#   router: 3072->512

print('=== Dense + Shared + MLA Projections (BF16 cuBLAS) ===', flush=True)
for B in [256, 512, 1024]:
    x = torch.randn(B, 3072, dtype=torch.bfloat16, device=device)
    # Sparse layer projections (12 layers)
    w_qa = torch.randn(1024, 3072, dtype=torch.bfloat16, device=device)
    w_qb_s = torch.randn(8192, 1024, dtype=torch.bfloat16, device=device)
    w_kva = torch.randn(576, 3072, dtype=torch.bfloat16, device=device)
    w_o_s = torch.randn(3072, 8192, dtype=torch.bfloat16, device=device)
    # SWA layer projections (30 layers, 64 heads)
    w_qb_w = torch.randn(16384, 1024, dtype=torch.bfloat16, device=device)
    w_o_w = torch.randn(3072, 16384, dtype=torch.bfloat16, device=device)
    # MoE latent + shared + router
    w_lat_d = torch.randn(1536, 3072, dtype=torch.bfloat16, device=device)
    w_lat_u = torch.randn(3072, 1536, dtype=torch.bfloat16, device=device)
    w_sh_gu = torch.randn(3072, 3072, dtype=torch.bfloat16, device=device) # 2*1536
    w_sh_d = torch.randn(3072, 1536, dtype=torch.bfloat16, device=device)
    w_rtr = torch.randn(512, 3072, dtype=torch.bfloat16, device=device)
    w_head = torch.randn(120832, 3072, dtype=torch.bfloat16, device=device)

    qa_out = torch.randn(B, 1024, dtype=torch.bfloat16, device=device)
    ao_s = torch.randn(B, 8192, dtype=torch.bfloat16, device=device)
    ao_w = torch.randn(B, 16384, dtype=torch.bfloat16, device=device)
    lat = torch.randn(B, 1536, dtype=torch.bfloat16, device=device)

    def run_sparse_dense():
        torch.nn.functional.linear(x, w_qa)
        torch.nn.functional.linear(qa_out, w_qb_s)
        torch.nn.functional.linear(x, w_kva)
        torch.nn.functional.linear(ao_s, w_o_s)
        torch.nn.functional.linear(x, w_lat_d)
        torch.nn.functional.linear(lat, w_lat_u)
        torch.nn.functional.linear(x, w_sh_gu)
        torch.nn.functional.linear(lat, w_sh_d)
        torch.nn.functional.linear(x, w_rtr)

    def run_swa_dense():
        torch.nn.functional.linear(x, w_qa)
        torch.nn.functional.linear(qa_out, w_qb_w)
        torch.nn.functional.linear(x, w_kva)
        torch.nn.functional.linear(ao_w, w_o_w)
        torch.nn.functional.linear(x, w_lat_d)
        torch.nn.functional.linear(lat, w_lat_u)
        torch.nn.functional.linear(x, w_sh_gu)
        torch.nn.functional.linear(lat, w_sh_d)
        torch.nn.functional.linear(x, w_rtr)

    ms_s = bench(run_sparse_dense)
    ms_w = bench(run_swa_dense)
    ms_h = bench(lambda: torch.nn.functional.linear(x, w_head))
    tot = 12 * ms_s + 30 * ms_w + ms_h
    print(f'B={B:4d} | Sparse1L={ms_s:.3f}ms | SWA1L={ms_w:.3f}ms | Head={ms_h:.3f}ms | Total42L+Head={tot:.2f}ms', flush=True)

# 2. FlashInfer MLA Paged Attention: 12 Sparse (kv=2048, 32 heads) + 30 SWA (kv=512, 64 heads)
print('\n=== FlashInfer BatchMLAPagedAttentionWrapper (BF16 KV, B=256) ===', flush=True)
ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
for name, n_layers, n_heads, kv_len in [('Sparse(32h,2048)', 12, 32, 2048), ('SWA(64h,512)', 30, 64, 512)]:
    for q_len in [1, 4]: # 1=normal decode, 4=DFly2 k=3 verify!
        B = 256
        page_size = 64
        pages_per_req = kv_len // page_size
        total_pages = B * pages_per_req
        q_nope = torch.randn(B * q_len, n_heads, 512, dtype=torch.bfloat16, device=device)
        q_pe   = torch.randn(B * q_len, n_heads, 64, dtype=torch.bfloat16, device=device)
        ckv    = torch.randn(total_pages, page_size, 512, dtype=torch.bfloat16, device=device)
        kpe    = torch.randn(total_pages, page_size, 64, dtype=torch.bfloat16, device=device)
        qo_indptr = torch.arange(0, (B + 1) * q_len, q_len, dtype=torch.int32, device=device)
        kv_indptr = torch.arange(0, (B + 1) * pages_per_req, pages_per_req, dtype=torch.int32, device=device)
        kv_indices = torch.arange(0, total_pages, dtype=torch.int32, device=device)
        kv_lens = torch.full((B,), kv_len, dtype=torch.int32, device=device)
        try:
            wrapper = flashinfer.BatchMLAPagedAttentionWrapper(ws, backend='auto')
            wrapper.plan(qo_indptr, kv_indptr, kv_indices, kv_lens, n_heads, 512, 64, page_size, causal=(q_len>1), sm_scale=1.0/(256**0.5), q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
            ms = bench(lambda: wrapper.run(q_nope, q_pe, ckv, kpe))
            print(f'{name:18s} q_len={q_len} (B*q={B*q_len:4d}) | 1L={ms:.3f}ms | {n_layers}L={ms*n_layers:.2f}ms', flush=True)
        except Exception as ex:
            print(f'{name:18s} q_len={q_len} FAILED: {type(ex).__name__}: {ex}', flush=True)
        del q_nope, q_pe, ckv, kpe
        torch.cuda.empty_cache()
