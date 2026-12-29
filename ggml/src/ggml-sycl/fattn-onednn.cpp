#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <optional>
#include <unordered_map>
#include <vector>

#include "fattn-onednn.hpp"
#include "fattn-tile.hpp"
#include "convert.hpp"

// set minimum query length to treat as prefill (32)
#define GGML_SYCL_FA_ONEDNN_MIN_Q 32

bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V) {
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    auto bindable = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(sycl::half) && t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 && t->nb[3] % sizeof(sycl::half) == 0;
    };
    return bindable(K) && bindable(V);
}

#if GGML_SYCL_DNNL
// per device: set once a oneDNN SDPA execute throws, so dispatch stops picking oneDNN there
static std::atomic<bool> g_ggml_sycl_fa_onednn_failed[GGML_SYCL_MAX_DEVICES] = {};
#endif

bool ggml_sycl_flash_attn_ext_onednn_failed(int device) {
#if GGML_SYCL_DNNL
    return g_ggml_sycl_fa_onednn_failed[device].load(std::memory_order_relaxed);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit) {
#if !GGML_SYCL_DNNL
    GGML_UNUSED(dst);
    GGML_UNUSED(use_shape_limit);
    return false;
#else
    if (!g_ggml_sycl_fa_onednn) {
        return false;
    }
    // without a fused SDPA kernel oneDNN falls back to the same matmul, so reuse the check
    if (!ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
        return false;
    }
    if (ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    // F16 KV: native SDPA at any KV length.
    // Non-F16: dequant to F16 then SDPA at prefill lengths. Only the
    // standard quantized KV cache types (Q4_0-Q8_0) and F32 are accepted
    // because their to_fp16_sycl conversion is verified. BF16 and IQ*
    // are excluded: BF16 needs a strided conversion kernel that does not
    // exist yet; IQ types are model-weight-only quants with no dequant
    // registration and are never used as KV caches.
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        auto kt = K->type, vt = V->type;
        bool k_ok = kt == GGML_TYPE_F32 || kt == GGML_TYPE_Q4_0 || kt == GGML_TYPE_Q4_1 ||
                    kt == GGML_TYPE_Q5_0 || kt == GGML_TYPE_Q5_1 || kt == GGML_TYPE_Q8_0;
        bool v_ok = vt == GGML_TYPE_F32 || vt == GGML_TYPE_Q4_0 || vt == GGML_TYPE_Q4_1 ||
                    vt == GGML_TYPE_Q5_0 || vt == GGML_TYPE_Q5_1 || vt == GGML_TYPE_Q8_0;
        if (!k_ok || !v_ok) {
            return false;
        }
        if (use_shape_limit && (Q->ne[1] < 32 || n_kv < 128)) {
            return false;
        }
        for (const ggml_tensor * t : {K, V}) {
            if (t->type == GGML_TYPE_F16 && t->nb[1] % (t->ne[0] * 2) != 0) {
                return false;
            }
        }
    }
    // Optional KV-length ceiling (GGML_SYCL_FA_ONEDNN_MAX_KV, 0 = unlimited). Escape hatch:
    // very long sequences make the fused SDPA slow enough to risk the xe driver watchdog on
    // some stacks; past the cap we fall back to the native FA kernel instead.
    if (g_ggml_sycl_fa_onednn_max_kv > 0 && n_kv > g_ggml_sycl_fa_onednn_max_kv) {
        return false;
    }
    // buffer sizing only: a later ubatch can hold the queries of all slices in one slice
    const bool any_slices = kv_rows && !use_shape_limit && Q->ne[1] >= GGML_SYCL_FA_ONEDNN_MIN_Q;
    // gate for the following cases
    // 1. the mask is optional: without one the SDPA graph has no Add node (e.g. vision encoders)
    // 2. types other than f16 need different logical_tensor declaration
    // 3. the mask must be shape [1, 1, q, seq]
    // 4. sinks: excludes attention sink (Xiao et al., 2024) that can't be modeled by oneDNN graph
    if (mask && !ggml_sycl_fattn_is_implicit_causal_mask(mask) &&
        (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && !any_slices))) {
        return false;
    }
    if (sinks) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // K and V must share head_dim: the SDPA graph uses a single `d` for both.
    const int64_t d = K->ne[0];
    if (V->ne[0] != d || (Q->ne[3] != 1 && !any_slices)) {
        return false;
    }
    // GQA must divide evenly.
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Prefill only.
    if (use_shape_limit && Q->ne[1] < GGML_SYCL_FA_ONEDNN_MIN_Q) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include "oneapi/dnnl/dnnl_graph.hpp"   // graph API lives only under oneapi/dnnl/, not at the include root

using namespace dnnl;
using namespace dnnl::graph;

// strided src (f16 or f32) -> contiguous f16 [ne0,ne1,ne2,ne3] (ne0 innermost). nb* are BYTE strides.
template <typename src_t>
static void cont_to_f16_sycl(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, dpct::queue_ptr stream) {
    if constexpr (std::is_same_v<src_t, float>) {
        if (ne0 > 0 && ne1 > 0 && ne2 > 0 && ne3 > 0 &&
            (nb1 % 16) == 0 && (nb2 % 16) == 0 && (nb3 % 16) == 0 &&
            ((uintptr_t) src & 15) == 0) {
            const int64_t rows = ne1 * ne2 * ne3;
            const size_t  g0   = (size_t) ((rows + 15) / 16) * 16;
            if ((ne0 % 8) == 0 && ((uintptr_t) dst & 15) == 0) {
                const int64_t ne0_8 = ne0 / 8;
                const size_t  g1    = (size_t) ((ne0_8 + 15) / 16) * 16;
                const sycl::nd_range<2> range(sycl::range<2>(g0, g1), sycl::range<2>(16, 16));
                const bool one_b = (ne3 == 1);
                sycl::uint4 * dst8 = reinterpret_cast<sycl::uint4 *>(dst);
                stream->parallel_for(range, [=](sycl::nd_item<2> it) {
                    const int64_t row = (int64_t) it.get_global_id(0);
                    const int64_t c8  = (int64_t) it.get_global_id(1);
                    if (row >= rows || c8 >= ne0_8) return;
                    const int64_t i1 = row % ne1;
                    const int64_t tmp = row / ne1;
                    const int64_t i2 = one_b ? tmp : (tmp % ne2);
                    const int64_t i3 = one_b ? 0   : (tmp / ne2);
                    const sycl::float4 * sp = reinterpret_cast<const sycl::float4 *>(src + i1 * nb1 + i2 * nb2 + i3 * nb3) + 2 * c8;
                    const sycl::half4 h0 = sp[0].convert<sycl::half, sycl::rounding_mode::rte>();
                    const sycl::half4 h1 = sp[1].convert<sycl::half, sycl::rounding_mode::rte>();
                    const sycl::uint2 lo = sycl::bit_cast<sycl::uint2>(h0);
                    const sycl::uint2 hi = sycl::bit_cast<sycl::uint2>(h1);
                    dst8[row * ne0_8 + c8] = sycl::uint4(lo.x(), lo.y(), hi.x(), hi.y());
                });
                return;
            }
            if ((ne0 % 4) == 0 && ((uintptr_t) dst & 7) == 0) {
                const int64_t ne0_4 = ne0 / 4;
                const size_t  g1    = (size_t) ((ne0_4 + 15) / 16) * 16;
                const sycl::nd_range<2> range(sycl::range<2>(g0, g1), sycl::range<2>(16, 16));
                const bool one_b = (ne3 == 1);
                sycl::half4 * dst4 = reinterpret_cast<sycl::half4 *>(dst);
                stream->parallel_for(range, [=](sycl::nd_item<2> it) {
                    const int64_t row = (int64_t) it.get_global_id(0);
                    const int64_t c4  = (int64_t) it.get_global_id(1);
                    if (row >= rows || c4 >= ne0_4) return;
                    const int64_t i1 = row % ne1;
                    const int64_t tmp = row / ne1;
                    const int64_t i2 = one_b ? tmp : (tmp % ne2);
                    const int64_t i3 = one_b ? 0   : (tmp / ne2);
                    const sycl::float4 * sp = reinterpret_cast<const sycl::float4 *>(src + i1 * nb1 + i2 * nb2 + i3 * nb3) + c4;
                    dst4[row * ne0_4 + c4] = sp[0].convert<sycl::half, sycl::rounding_mode::rte>();
                });
                return;
            }
        }
    }
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t i0 = i % ne0; i /= ne0;
        const int64_t i1 = i % ne1; i /= ne1;
        const int64_t i2 = i % ne2; const int64_t i3 = i / ne2;
        const src_t * p = (const src_t *) (src + i1 * nb1 + i2 * nb2 + i3 * nb3) + i0;
        dst[gid] = (sycl::half) (*p);
    });
}

// oneDNN SDPA out (f16 contiguous [mb,H,q,d]) -> ggml dst (f32 [head_dim,H,n_tok,mb], contiguous).
static void permute_sdpa_out_sycl(const sycl::half * out, float * dst,
        int64_t mb, int64_t H, int64_t q, int64_t d, dpct::queue_ptr stream) {
    if (mb > 0 && H > 0 && q > 0 && d > 0 &&
        (d % 8) == 0 && ((uintptr_t) out & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        const int64_t rows = mb * H * q;
        const int64_t d8   = d / 8;
        const int64_t d4   = d / 4;
        const size_t  g0   = (size_t) ((rows + 15) / 16) * 16;
        const size_t  g1   = (size_t) ((d8 + 15) / 16) * 16;
        const bool one_b   = (mb == 1);
        const sycl::uint4 * out8 = reinterpret_cast<const sycl::uint4 *>(out);
        sycl::float4 *      dst4 = reinterpret_cast<sycl::float4 *>(dst);
        stream->parallel_for(sycl::nd_range<2>(sycl::range<2>(g0, g1), sycl::range<2>(16, 16)),
            [=](sycl::nd_item<2> it) {
                const int64_t row = (int64_t) it.get_global_id(0);
                const int64_t c8  = (int64_t) it.get_global_id(1);
                if (row >= rows || c8 >= d8) return;
                const int64_t t   = row % q;
                const int64_t tmp = row / q;
                const int64_t h   = one_b ? tmp : (tmp % H);
                const int64_t b   = one_b ? 0   : (tmp / H);
                const sycl::uint4 raw = out8[row * d8 + c8];
                const sycl::half4 h0 = sycl::bit_cast<sycl::half4>(sycl::uint2(raw.x(), raw.y()));
                const sycl::half4 h1 = sycl::bit_cast<sycl::half4>(sycl::uint2(raw.z(), raw.w()));
                const int64_t off = ((b * q + t) * H + h) * d4 + 2 * c8;
                dst4[off + 0] = h0.convert<float>();
                dst4[off + 1] = h1.convert<float>();
            });
        return;
    }
    const int64_t n = mb * H * q * d;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t e = i % d; i /= d;
        const int64_t t = i % q; i /= q;
        const int64_t h = i % H; const int64_t b = i / H;
        dst[e + h * d + t * d * H + b * d * H * q] = (float) out[gid];
    });
}

// Build + compile the contiguous-input GQA SDPA graph (MatMul->Divide->[Add]->SoftMax->MatMul), f32 out.
// The Add node is only present with a mask.
// Mirrors the hardware-verified scratch/onednn_sdpa_probe.cpp build_gqa (partitions=1, sdp_primitive_kernel_t).
static sdpa_partition build_sdpa(const engine & eng, int H, int Hkv, int q, int seq, int d, bool has_mask, bool causal_br,
                                 const std::array<int64_t, 5> & k_str, const std::array<int64_t, 5> & v_str) try {
    using ltype = logical_tensor::layout_type;
    using pt    = logical_tensor::property_type;
    using dt    = logical_tensor::data_type;
    using ldims = logical_tensor::dims;
    const dt    fi = dt::f32, t = dt::f16, s32 = dt::s32, bl = dt::boolean;
    const int   rep = H / Hkv;
    const ldims q_sz = {1, Hkv, rep, q, d}, kv_sz = {1, Hkv, 1, seq, d}, s_sz = {1, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, msk = {1, 1, 1, q, seq}, o_sz = {1, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query  = logical_tensor(id++, t,  q_sz, ltype::strided);
    auto key    = logical_tensor(id++, t,  kv_sz, k_st);
    auto score  = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1   = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    auto scale  = logical_tensor(id++, t,  sc,   ltype::strided);
    auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto sdiv   = op(id++, op::kind::Divide, "scale_div");     // score / (1/kq_scale) == score * kq_scale
    sdiv.add_inputs({score, scale}); sdiv.add_outputs({scaled});

    // without a mask the scaled scores feed the softmax directly;
    // causal_br uses oneDNN's official bottom-right implicit causal pattern (host_scalar inputs)
    logical_tensor    mask, seq_kv_lt, seq_q_lt, neg_inf_lt;
    logical_tensor    smax_in = scaled;
    std::optional<op> madd, gen_r, m_add_i, m_sub_i, gen_c, m_ge, m_sel;
    if (has_mask) {
        mask    = logical_tensor(id++, t,  msk,  ltype::strided);
        smax_in = logical_tensor(id++, fi, s_sz, ltype::strided);
        madd.emplace(id++, op::kind::Add, "mask_add");
        madd->add_inputs({scaled, mask}); madd->add_outputs({smax_in});
    } else if (causal_br) {
        auto idx_r = logical_tensor(id++, s32, s_sz, ltype::strided);
        gen_r.emplace(id++, op::kind::GenIndex, "gen_index_row");
        gen_r->set_attr<int64_t>(op::attr::axis, -2);
        gen_r->add_inputs({scaled}); gen_r->add_outputs({idx_r});

        seq_kv_lt = logical_tensor(id++, s32, 0, ltype::strided, pt::host_scalar);
        auto add_out = logical_tensor(id++, s32, s_sz, ltype::strided);
        m_add_i.emplace(id++, op::kind::Add, "mask_add");
        m_add_i->add_inputs({idx_r, seq_kv_lt}); m_add_i->add_outputs({add_out});

        seq_q_lt = logical_tensor(id++, s32, 0, ltype::strided, pt::host_scalar);
        auto sub_out = logical_tensor(id++, s32, s_sz, ltype::strided);
        m_sub_i.emplace(id++, op::kind::Subtract, "mask_sub");
        m_sub_i->add_inputs({add_out, seq_q_lt}); m_sub_i->add_outputs({sub_out});

        auto idx_c = logical_tensor(id++, s32, s_sz, ltype::strided);
        gen_c.emplace(id++, op::kind::GenIndex, "gen_index_col");
        gen_c->set_attr<int64_t>(op::attr::axis, -1);
        gen_c->add_inputs({scaled}); gen_c->add_outputs({idx_c});

        auto ge_out = logical_tensor(id++, bl, s_sz, ltype::strided);
        m_ge.emplace(id++, op::kind::GreaterEqual, "mask_ge");
        m_ge->add_inputs({sub_out, idx_c}); m_ge->add_outputs({ge_out});

        neg_inf_lt = logical_tensor(id++, fi, 0, ltype::strided, pt::host_scalar);
        smax_in    = logical_tensor(id++, fi, s_sz, ltype::strided);
        m_sel.emplace(id++, op::kind::Select, "mask_select");
        m_sel->add_inputs({ge_out, scaled, neg_inf_lt}); m_sel->add_outputs({smax_in});
    }

    auto probs  = logical_tensor(id++, t,  s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({smax_in}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t,  kv_sz, v_st);
    // f16 output is REQUIRED to hit sdp_primitive_kernel_t (the systolic micro-kernel); an f32 output
    // falls to larger_partition_kernel_t which materializes N^2 (confirmed: scratch/onednn_sdpa_kernel_probe.cpp).
    // converted to the f32 ggml dst in the permute below.
    auto output = logical_tensor(id++, t,  o_sz, ltype::strided);   // f16 contiguous [mb,Hkv,rep,q,d]
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    dnnl::graph::graph g(eng.get_kind());
    g.add_op(bmm1); g.add_op(sdiv);
    if (madd) {
        g.add_op(*madd);
    } else if (causal_br) {
        g.add_op(*gen_r);
        g.add_op(*m_add_i);
        g.add_op(*m_sub_i);
        g.add_op(*gen_c);
        g.add_op(*m_ge);
        g.add_op(*m_sel);
    }
    g.add_op(smax); g.add_op(bmm2);
    g.finalize();

    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        GGML_LOG_WARN("%s: oneDNN did not fuse the SDPA graph; falling back to TILE kernel\n", __func__);
        return E;   // ok stays false -> caller falls back to TILE
    }
    E.ins       = parts[0].get_input_ports();
    E.out       = parts[0].get_output_ports()[0];
    E.cp        = parts[0].compile(E.ins, {E.out}, eng);
    E.out       = E.cp.query_logical_tensor(E.out.get_id());
    E.id_q      = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale  = scale.get_id();
    E.id_mask   = has_mask ? mask.get_id() : 0;
    E.id_seq_kv = causal_br ? seq_kv_lt.get_id() : 0;
    E.id_seq_q  = causal_br ? seq_q_lt.get_id() : 0;
    E.id_neg_inf = causal_br ? neg_inf_lt.get_id() : 0;
    E.has_mask  = has_mask;
    E.causal_br = causal_br;
    E.ok        = true;
    return E;
}
catch (const std::exception & e) {
    // compile() can reject a stride set the partitioner never inspects; memoise the failure so the
    // fallback costs one build rather than one per call.
    GGML_LOG_WARN("%s: oneDNN SDPA partition build failed (%s); falling back to TILE kernel\n", __func__, e.what());
    return {};
}

void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t d   = K->ne[0];   // head_dim
    const int64_t seq = K->ne[1];   // n_kv
    const int64_t Hkv = K->ne[2];   // n_head_kv
    const int64_t H   = Q->ne[2];   // n_head
    const int64_t q   = Q->ne[1];   // n_tok
    const int64_t mb  = Q->ne[3];   // batch (== 1, gated)

    dpct::queue_ptr stream = ctx.stream();
    const bool causal_br = ggml_sycl_fattn_is_implicit_causal_mask(mask);
    int64_t seq_eff = seq;
    if (causal_br) {
        int32_t q_pos0 = -1;
        const int32_t co = ggml_get_op_params_i32(dst, 5);
        if (co > 0) {
            q_pos0 = co - 1;
        } else {
            int32_t tmp = 0;
            stream->memcpy(&tmp, mask->data, sizeof(tmp)).wait();
            q_pos0 = tmp;
        }
        seq_eff = std::min<int64_t>(seq, (int64_t) q_pos0 + q);
        if (q_pos0 < 0 || seq_eff < q || (seq_eff - q) != (int64_t) q_pos0) {
            ggml_sycl_flash_attn_ext_tile(ctx, dst);
            return;
        }
    }

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    dnnl::engine    eng    = ctx.engine_dnnl(stream);
    dnnl::stream    strm   = ctx.stream_dnnl(stream);

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);

    // Q: always f32 -- copy to dense f16.
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Qf_pool;
    sycl::half * Qf_ptr = (sycl::half *) extra.Q_buffer_ptr;
    if (!Qf_ptr) {
        Qf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        Qf_ptr = Qf_pool->get();
    }
    cont_to_f16_sycl<float>((const char *) Q->data, Qf_ptr, d, q, H, mb, Q->nb[1], Q->nb[2], Q->nb[3], stream);

    // K/V: bind the f16 cache in place. llama.cpp permutes it to [token][head][dim], so its head
    // plane is strided rather than dense, which is what an explicit stride vector expresses.
    // Quantized and f32 KV still stage a dense copy -- the layout the k_str/v_str defaults describe.
    sycl::half * K_ptr = nullptr;
    sycl::half * V_ptr = nullptr;
    std::array<int64_t, 5> k_str{ Hkv * seq_eff * d, seq_eff * d, seq_eff * d, d, 1 };
    std::array<int64_t, 5> v_str = k_str;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Kf_pool;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Vf_pool;
    // Helper: hand out reserved space, or fall back to the pool.
    auto stage_k = [&](size_t n) { if (extra.K_buffer_ptr) { return (sycl::half *) extra.K_buffer_ptr; }
                                  Kf_pool.emplace(ctx.pool(), n); return Kf_pool->get(); };
    auto stage_v = [&](size_t n) { if (extra.V_buffer_ptr) { return (sycl::half *) extra.V_buffer_ptr; }
                                  Vf_pool.emplace(ctx.pool(), n); return Vf_pool->get(); };

    auto elem_strides = [](const ggml_tensor * t) {
        const int64_t s1 = (int64_t) (t->nb[1] / t->nb[0]);
        const int64_t s2 = (int64_t) (t->nb[2] / t->nb[0]);
        const int64_t s3 = (int64_t) (t->nb[3] / t->nb[0]);
        // dims are {mb=1, Hkv, rep=1, seq, d}; the size-1 dims at 0 and 2 never advance an address.
        return std::array<int64_t, 5>{ s3, s2, s2, s1, 1 };
    };

    const size_t kv_eff_elems = (size_t) Hkv * seq_eff * d;
    const bool kv_sliced = (seq_eff < seq);

    if (ggml_sycl_fattn_onednn_binds_kv(K, V)) {
        K_ptr = (sycl::half *) K->data;
        V_ptr = (sycl::half *) V->data;
        k_str = elem_strides(K);
        v_str = elem_strides(V);
    } else if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        K_ptr = stage_k(kv_eff_elems);
        V_ptr = stage_v(kv_eff_elems);
        cont_to_f16_sycl<sycl::half>((const char *) K->data, K_ptr, d, seq_eff, Hkv, mb, K->nb[1], K->nb[2], K->nb[3], stream);
        cont_to_f16_sycl<sycl::half>((const char *) V->data, V_ptr, d, seq_eff, Hkv, mb, V->nb[1], V->nb[2], V->nb[3], stream);
    } else if (ggml_is_quantized(K->type)) {
        // Quantized K/V: dequant to dense F16 using pool, same lifetime as F16 path.
        K_ptr = stage_k(kv_eff_elems);
        {
            const char * K_data = (const char *)K->data;
            const bool k_non_dense = ((int64_t)K->ne[1] * K->nb[1] != K->nb[2]) && K->ne[2] > 1;
            if (!kv_sliced && ggml_is_contiguously_allocated(K) && !k_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(K->type, dst);
                to_fp16(K_data, K_ptr, ggml_nelements(K), stream);
            } else {
                const size_t ts = ggml_type_size(K->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(K->type);
                to_fp16(K_data, K_ptr,
                        K->ne[0], seq_eff, K->ne[2], K->ne[3],
                        (int64_t)K->nb[1] / ts, (int64_t)K->nb[2] / ts, (int64_t)K->nb[3] / ts, stream);
            }
        }
        // Quantized V: always dequant separately. Even when K and V share
        // the same underlying allocation (V is a view of K with the same
        // data pointer), their logical values differ because the quantized
        // elements at different positions/offsets represent different K/V
        // data. Master's F16 path also never aliases K and V.
        V_ptr = stage_v(kv_eff_elems);
        {
            const char * V_data = (const char *)V->data;
            const bool v_non_dense = ((int64_t)V->ne[1] * V->nb[1] != V->nb[2]) && V->ne[2] > 1;
            if (!kv_sliced && ggml_is_contiguously_allocated(V) && !v_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(V->type, dst);
                to_fp16(V_data, V_ptr, ggml_nelements(V), stream);
            } else {
                const size_t ts = ggml_type_size(V->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(V->type);
                to_fp16(V_data, V_ptr,
                        V->ne[0], seq_eff, V->ne[2], V->ne[3],
                        (int64_t)V->nb[1] / ts, (int64_t)V->nb[2] / ts, (int64_t)V->nb[3] / ts, stream);
            }
        }
    } else {
        // F32: strided copy to dense F16 via cont_to_f16_sycl<float>.
        K_ptr = stage_k(kv_eff_elems);
        cont_to_f16_sycl<float>((const char *) K->data, K_ptr, K->ne[0], seq_eff, K->ne[2], K->ne[3],
                                K->nb[1], K->nb[2], K->nb[3], stream);
        V_ptr = stage_v(kv_eff_elems);
        cont_to_f16_sycl<float>((const char *) V->data, V_ptr, V->ne[0], seq_eff, V->ne[2], V->ne[3],
                                V->nb[1], V->nb[2], V->nb[3], stream);
    }

    // divide-by-(1/scale) reproduces ggml's score *= kq_scale on the proven probe graph.
    //
    // The scale must not be uploaded with an async memcpy from a stack local: on the in-order
    // queue that copy waits behind the K/V staging kernels, and once those take long enough
    // (n_kv >= ~26k on B70) the host frame is recycled before the copy runs, feeding the SDPA a
    // garbage scale (output collapses to a repeated token). Write the scalar from a kernel
    // instead -- the value is captured into the command, so no host memory has to outlive the
    // call, and the enqueue stays async.
    const sycl::half scale_h = (sycl::half) (1.0f / kq_scale);
    std::optional<ggml_sycl_pool_alloc<sycl::half>> scbuf;
    sycl::half * scale_dev = (sycl::half *) extra.scale_buffer_ptr;
    if (!scale_dev) {
        scbuf.emplace(ctx.pool(), 1);
        scale_dev = scbuf->get();
    }
    stream->single_task([=]() { *scale_dev = scale_h; });

    // f16 contiguous SDPA out [mb,H,q,d]
    std::optional<ggml_sycl_pool_alloc<sycl::half>> outf_pool;
    sycl::half * outf_ptr = (sycl::half *) extra.out_buffer_ptr;
    if (!outf_ptr) {
        outf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        outf_ptr = outf_pool->get();
    }

    // compile once per (shape, mask presence, causal mode, KV strides) in this device's context, reuse across layers/calls.
    // Stride 2 always repeats stride 1 and stride 4 is always 1, so the key covers every entry that can differ.
    const bool has_mask = (mask != nullptr) && !causal_br;
    char keyb[256];
    snprintf(keyb, sizeof(keyb), "%lld:%lld:%lld:%lld:%lld:%d:%d:%lld:%lld:%lld:%lld:%lld:%lld",
             (long long) H, (long long) Hkv, (long long) q, (long long) seq_eff, (long long) d,
             (int) has_mask, (int) causal_br,
             (long long) k_str[0], (long long) k_str[1], (long long) k_str[3],
             (long long) v_str[0], (long long) v_str[1], (long long) v_str[3]);
    auto it = ctx.sdpa_partitions.find(keyb);
    if (it == ctx.sdpa_partitions.end()) {
        it = ctx.sdpa_partitions.emplace(keyb, build_sdpa(eng, (int) H, (int) Hkv, (int) q, (int) seq_eff, (int) d, has_mask, causal_br, k_str, v_str)).first;
    }
    sdpa_partition & E = it->second;
    if (!E.ok) {
        // oneDNN can decline a shape or a stride set that _supported() never sees; build_sdpa warns per key.
        ggml_sycl_flash_attn_ext_tile(ctx, dst);
        return;
    }

    int32_t kv_len_s = (int32_t) seq_eff;
    int32_t q_len_s  = (int32_t) q;
    float   neg_inf_s = -std::numeric_limits<float>::infinity();
    std::vector<tensor> ti;
    ti.reserve(E.ins.size());
    for (auto & lt : E.ins) {
        const size_t r = lt.get_id();
        if (r == E.id_q)          ti.emplace_back(lt, eng, Qf_ptr);
        else if (r == E.id_k)     ti.emplace_back(lt, eng, K_ptr);
        else if (r == E.id_v)     ti.emplace_back(lt, eng, V_ptr);
        else if (r == E.id_scale) ti.emplace_back(lt, eng, scale_dev);
        else if (E.has_mask && r == E.id_mask)         ti.emplace_back(lt, eng, (void *) mask->data);
        else if (E.causal_br && r == E.id_seq_kv)      ti.emplace_back(tensor::make_scalar_tensor(lt, &kv_len_s));
        else if (E.causal_br && r == E.id_seq_q)       ti.emplace_back(tensor::make_scalar_tensor(lt, &q_len_s));
        else if (E.causal_br && r == E.id_neg_inf)     ti.emplace_back(tensor::make_scalar_tensor(lt, &neg_inf_s));
        else ti.emplace_back(lt, eng, nullptr);
    }
    tensor to(E.out, eng, outf_ptr);
    E.cp.execute(strm, ti, {to});

    permute_sdpa_out_sycl(outf_ptr, (float *) dst->data, mb, H, q, d, stream);
    // No host wait needed even with multiple GPUs: ctx.pool() is per-device and dnnl::stream wraps that device's in-order SYCL queue.
}
catch (const std::exception & e) {
    // any oneDNN/SYCL failure is non-fatal: warn once, stop picking oneDNN on this device, run TILE instead
    if (!g_ggml_sycl_fa_onednn_failed[ctx.device].exchange(true)) {
        GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to TILE kernel\n", __func__, e.what());
    }
    ggml_sycl_flash_attn_ext_tile(ctx, dst);
}

#endif // GGML_SYCL_DNNL
