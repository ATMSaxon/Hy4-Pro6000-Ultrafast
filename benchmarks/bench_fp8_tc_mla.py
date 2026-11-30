import torch, time, triton, triton.language as tl
from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import triton_sparse_mla_decode_splitk

@triton.jit
def _fp8_tc_sparse_mla_kernel(
    q_nope_ptr, q_rope_ptr, kv_ptr, idx_ptr, len_ptr, sink_ptr, out_ptr,
    sm_scale_log2,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    KV_DIM: tl.constexpr,     # 656
    D_V: tl.constexpr,        # 512
    D_TAIL: tl.constexpr,     # 64
    BLOCK_H: tl.constexpr,    # 16
    BLOCK_K: tl.constexpr,    # 64 or 32
    HAS_SINK: tl.constexpr,
    HAS_LEN: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1)
    h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H

    d0 = tl.arange(0, 128)
    dt = tl.arange(0, D_TAIL)
    qn_base = q_nope_ptr + tok * (H * D_V) + h_offs[:, None].to(tl.int64) * D_V
    qr_base = q_rope_ptr + tok * (H * D_TAIL) + h_offs[:, None].to(tl.int64) * D_TAIL

    # Load Q and quantize each 128-dim group to FP8 E4M3 ONCE before the KV loop!
    q0_f = tl.load(qn_base + (0 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    q1_f = tl.load(qn_base + (128 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    q2_f = tl.load(qn_base + (256 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    q3_f = tl.load(qn_base + (384 + d0)[None, :], mask=h_mask[:, None], other=0.0).to(tl.float32)
    qt_bf = tl.load(qr_base + dt[None, :], mask=h_mask[:, None], other=0.0)

    # Per-head-row scale per 128-dim group for high precision FP8 Q
    sq0 = tl.maximum(tl.max(tl.abs(q0_f), axis=1), 1e-6) / 448.0
    sq1 = tl.maximum(tl.max(tl.abs(q1_f), axis=1), 1e-6) / 448.0
    sq2 = tl.maximum(tl.max(tl.abs(q2_f), axis=1), 1e-6) / 448.0
    sq3 = tl.maximum(tl.max(tl.abs(q3_f), axis=1), 1e-6) / 448.0

    q0_fp8 = (q0_f / sq0[:, None]).to(tl.float8e4nv)
    q1_fp8 = (q1_f / sq1[:, None]).to(tl.float8e4nv)
    q2_fp8 = (q2_f / sq2[:, None]).to(tl.float8e4nv)
    q3_fp8 = (q3_f / sq3[:, None]).to(tl.float8e4nv)

    if HAS_SINK:
        m_i = tl.load(sink_ptr + h_offs, mask=h_mask, other=-float('inf')).to(tl.float32) * 1.4426950408889634
        l_i = tl.full([BLOCK_H], 1.0, tl.float32)
    else:
        m_i = tl.full([BLOCK_H], -float('inf'), tl.float32)
        l_i = tl.zeros([BLOCK_H], tl.float32)

    acc0 = tl.zeros([BLOCK_H, 128], tl.float32)
    acc1 = tl.zeros([BLOCK_H, 128], tl.float32)
    acc2 = tl.zeros([BLOCK_H, 128], tl.float32)
    acc3 = tl.zeros([BLOCK_H, 128], tl.float32)

    if HAS_LEN:
        k_len = tl.minimum(tl.load(len_ptr + tok), TOPK)
    else:
        k_len = TOPK

    ks = tl.arange(0, BLOCK_K)
    for k0 in tl.range(0, k_len, BLOCK_K):
        k_pos = k0 + ks
        idx = tl.load(idx_ptr + tok * TOPK + k_pos, mask=k_pos < k_len, other=-1)
        valid = (k_pos < k_len) & (idx >= 0)
        row_byte = tl.where(valid, idx, 0).to(tl.int64) * KV_DIM
        kv_f8_base = kv_ptr + row_byte[:, None]

        # Load 4 FP32 scales (stored at bytes 512..528)
        sc_ptr = (kv_ptr + row_byte + D_V).to(tl.pointer_type(tl.float32))
        sk0 = tl.load(sc_ptr + 0, mask=valid, other=0.0)
        sk1 = tl.load(sc_ptr + 1, mask=valid, other=0.0)
        sk2 = tl.load(sc_ptr + 2, mask=valid, other=0.0)
        sk3 = tl.load(sc_ptr + 3, mask=valid, other=0.0)

        # Load 4x128 raw FP8 NoPE tiles directly (NO BF16 dequant!)
        k0_fp8 = tl.load(kv_f8_base + (0 + d0)[None, :], mask=valid[:, None], other=0.0)
        k1_fp8 = tl.load(kv_f8_base + (128 + d0)[None, :], mask=valid[:, None], other=0.0)
        k2_fp8 = tl.load(kv_f8_base + (256 + d0)[None, :], mask=valid[:, None], other=0.0)
        k3_fp8 = tl.load(kv_f8_base + (384 + d0)[None, :], mask=valid[:, None], other=0.0)

        # FP8 Tensor Core dots for QK NoPE!
        qk = tl.dot(q0_fp8, tl.trans(k0_fp8)) * (sq0[:, None] * sk0[None, :])
        qk += tl.dot(q1_fp8, tl.trans(k1_fp8)) * (sq1[:, None] * sk1[None, :])
        qk += tl.dot(q2_fp8, tl.trans(k2_fp8)) * (sq2[:, None] * sk2[None, :])
        qk += tl.dot(q3_fp8, tl.trans(k3_fp8)) * (sq3[:, None] * sk3[None, :])

        # BF16 RoPE tail (bytes 528..656 = 64 bf16)
        rt_ptr = (kv_ptr + row_byte + D_V + 16).to(tl.pointer_type(tl.bfloat16))[:, None]
        kt_bf = tl.load(rt_ptr + dt[None, :], mask=valid[:, None], other=0.0)
        qk = tl.dot(qt_bf, tl.trans(kt_bf), qk) * sm_scale_log2
        qk = tl.where(valid[None, :], qk, -float('inf'))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float('inf'), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # FP8 Tensor Core dots for PV! Fold per-key scale sk_g into p before quantizing to FP8!
        # Since p in [0, 1], p * sk_g has per-row scale sp_g = max(p * sk_g)/448
        p0 = p * sk0[None, :]
        sp0 = tl.maximum(tl.max(p0, axis=1), 1e-12) / 448.0
        acc0 = acc0 * alpha[:, None] + tl.dot((p0 / sp0[:, None]).to(tl.float8e4nv), k0_fp8) * sp0[:, None]

        p1 = p * sk1[None, :]
        sp1 = tl.maximum(tl.max(p1, axis=1), 1e-12) / 448.0
        acc1 = acc1 * alpha[:, None] + tl.dot((p1 / sp1[:, None]).to(tl.float8e4nv), k1_fp8) * sp1[:, None]

        p2 = p * sk2[None, :]
        sp2 = tl.maximum(tl.max(p2, axis=1), 1e-12) / 448.0
        acc2 = acc2 * alpha[:, None] + tl.dot((p2 / sp2[:, None]).to(tl.float8e4nv), k2_fp8) * sp2[:, None]

        p3 = p * sk3[None, :]
        sp3 = tl.maximum(tl.max(p3, axis=1), 1e-12) / 448.0
        acc3 = acc3 * alpha[:, None] + tl.dot((p3 / sp3[:, None]).to(tl.float8e4nv), k3_fp8) * sp3[:, None]

        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    inv_l = 1.0 / l_safe[:, None]
    o_base = out_ptr + tok * (H * D_V) + h_offs[:, None].to(tl.int64) * D_V
    tl.store(o_base + (0 + d0)[None, :], (acc0 * inv_l).to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(o_base + (128 + d0)[None, :], (acc1 * inv_l).to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(o_base + (256 + d0)[None, :], (acc2 * inv_l).to(tl.bfloat16), mask=h_mask[:, None])
    tl.store(o_base + (384 + d0)[None, :], (acc3 * inv_l).to(tl.bfloat16), mask=h_mask[:, None])

device = 'cuda'
# Build REAL scaled FP8 KV (not random bytes!)
kv_bf = torch.randn(65536, 1, 576, device=device, dtype=torch.bfloat16) * 0.15
kv_n = kv_bf[:, 0, :512].reshape(65536, 4, 128)
sc = kv_n.abs().amax(dim=-1).float().clamp(min=1e-6) / 448.0
kv_f8_n = (kv_n.float() / sc.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape(65536, 512)
kv_raw = torch.empty(65536, 1, 656, device=device, dtype=torch.uint8)
kv_raw[:, 0, :512] = kv_f8_n.view(torch.uint8)
kv_raw[:, 0, 512:528] = sc.view(torch.uint8)
kv_raw[:, 0, 528:656] = kv_bf[:, 0, 512:].contiguous().view(torch.uint8)
kv_f8_view = kv_raw.view(torch.float8_e4m3fn)

sm_scale = 1.0 / (576 ** 0.5)
for label, H, topk, n_layers in [('Sparse-12L', 32, 2048, 12), ('SWA-30L', 64, 512, 30), ('DFly-5L', 32, 2048, 5)]:
    for B in [256, 1024]:
        q_nope = torch.randn(B, H, 512, device=device, dtype=torch.bfloat16) * 0.15
        q_rope = torch.randn(B, H, 64, device=device, dtype=torch.bfloat16) * 0.15
        req_idx = torch.randint(0, 65536, (256, topk), device=device, dtype=torch.int32)
        idx = req_idx.repeat_interleave(4, dim=0) if B == 1024 else req_idx
        lens = torch.full((B,), topk, device=device, dtype=torch.int32)
        sinks = torch.randn(H, device=device, dtype=torch.float32) * 0.5
        out = torch.empty(B, H, 512, device=device, dtype=torch.bfloat16)

        ref, lse = triton_sparse_mla_decode_splitk(q_nope, q_rope, kv_raw, idx.unsqueeze(1), sm_scale, d_v=512, return_lse=True, natural_lse=True, lengths=lens)
        ref = ref.squeeze(0) * torch.sigmoid(lse - sinks.unsqueeze(0)).unsqueeze(-1).to(torch.bfloat16)

        for bk in [32, 64]:
            for ns in [1, 2]:
                try:
                    def run_fp8():
                        _fp8_tc_sparse_mla_kernel[(B, H // 16)](
                            q_nope, q_rope, kv_f8_view, idx, lens, sinks, out,
                            sm_scale * 1.4426950408889634, H=H, TOPK=topk, KV_DIM=656, D_V=512, D_TAIL=64,
                            BLOCK_H=16, BLOCK_K=bk, HAS_SINK=True, HAS_LEN=True, num_warps=4, num_stages=ns,
                        )
                    run_fp8()
                    cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(10): run_fp8()
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - t0) / 10 * 1000
                    print(f'FP8_TC {label:10s} B={B:4d} BK={bk:2d} ns={ns}: cos={cos:.6f} | {ms:.3f} ms/layer -> {ms*n_layers:5.2f} ms ({n_layers}L)')
                except Exception as e:
                    print(f'FP8_TC {label:10s} B={B:4d} BK={bk:2d} ns={ns} FAILED: {str(e)[:80]}')
