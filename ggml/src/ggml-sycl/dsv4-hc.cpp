#include "ggml-impl.h"
#include "dsv4-hc.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

static constexpr int DSV4_HC = 4;

// tunable: one work-item per (embedding element, token)
static constexpr int dsv4_hc_pre_block_size = 256;

template <bool gated, int HC_FIXED>
static void dsv4_hc_pre_f32_vec4_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd4, int64_t hc, int64_t n_tokens,
        int64_t sx1_4, int64_t sx2_4,
        int64_t sw0, int64_t sw1, int64_t sw2_4,
        int64_t sd1_4,
        float scale,
        queue_ptr stream) {
    const int64_t wg     = (n_tokens <= 8 && n_embd4 >= 64) ? 64 : 128;
    const int64_t grid_x = ((n_embd4 + wg - 1) / wg) * wg;

    const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
    const sycl::float4 * w4 = reinterpret_cast<const sycl::float4 *>(weights);
    sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst);
    const int64_t sw1_4     = sw1 >> 2;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, (size_t) grid_x),
                          sycl::range<2>(1, (size_t) wg)),
        [=](sycl::nd_item<2> item) {
            const int64_t it = item.get_global_id(0);
            const int64_t i4 = item.get_global_id(1);
            if (i4 >= n_embd4) {
                return;
            }

            sycl::float4 sum(0.0f);
            const sycl::float4 * x_tok = x4 + it * sx2_4 + i4;
            if constexpr (HC_FIXED > 0) {
                if constexpr (gated) {
                    const sycl::float4 * w_tok = w4 + it * sw2_4 + i4;
#pragma unroll
                    for (int64_t ih = 0; ih < HC_FIXED; ++ih) {
                        const sycl::float4 xv = x_tok[ih * sx1_4];
                        const sycl::float4 gv = w_tok[ih * sw1_4];
                        const sycl::float4 wv = sycl::float4(1.0f) / (sycl::float4(1.0f) + sycl::native::exp(-gv));
                        sum += xv * wv;
                    }
                } else {
                    const float * w_tok = weights + it * sw1;
#pragma unroll
                    for (int64_t ih = 0; ih < HC_FIXED; ++ih) {
                        const sycl::float4 xv = x_tok[ih * sx1_4];
                        sum += xv * w_tok[ih * sw0];
                    }
                }
            } else {
                if constexpr (gated) {
                    const sycl::float4 * w_tok = w4 + it * sw2_4 + i4;
                    for (int64_t ih = 0; ih < hc; ++ih) {
                        const sycl::float4 xv = x_tok[ih * sx1_4];
                        const sycl::float4 gv = w_tok[ih * sw1_4];
                        const sycl::float4 wv = sycl::float4(1.0f) / (sycl::float4(1.0f) + sycl::native::exp(-gv));
                        sum += xv * wv;
                    }
                } else {
                    const float * w_tok = weights + it * sw1;
                    for (int64_t ih = 0; ih < hc; ++ih) {
                        const sycl::float4 xv = x_tok[ih * sx1_4];
                        sum += xv * w_tok[ih * sw0];
                    }
                }
            }

            d4[it * sd1_4 + i4] = sum * scale;
        });
}

// gated: the weight is a per-element gate [n_embd, hc, n_tokens] passed through a sigmoid.
// otherwise it is one weight per (stream, token).
template <bool gated>
static void dsv4_hc_pre_f32_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        int64_t sd0, int64_t sd1,
        float scale,
        queue_ptr stream) {
    if (n_embd <= 0 || hc <= 0 || n_tokens <= 0) {
        return;
    }

    const bool can_vec4 =
        (n_embd % 4 == 0) &&
        (sx0 == 1) && (sd0 == 1) &&
        ((sx1 & 3) == 0) && ((sx2 & 3) == 0) &&
        ((sd1 & 3) == 0) &&
        ((((uintptr_t) x | (uintptr_t) dst) & 15) == 0) &&
        (!gated || ((sw0 == 1) && ((sw1 & 3) == 0) && ((sw2 & 3) == 0) && (((uintptr_t) weights & 15) == 0)));

    if (can_vec4) {
        const int64_t n_embd4 = n_embd >> 2;
        if (hc == DSV4_HC) {
            dsv4_hc_pre_f32_vec4_sycl<gated, DSV4_HC>(
                x, weights, dst, n_embd4, hc, n_tokens,
                sx1 >> 2, sx2 >> 2, sw0, sw1, sw2 >> 2, sd1 >> 2, scale, stream);
        } else {
            dsv4_hc_pre_f32_vec4_sycl<gated, 0>(
                x, weights, dst, n_embd4, hc, n_tokens,
                sx1 >> 2, sx2 >> 2, sw0, sw1, sw2 >> 2, sd1 >> 2, scale, stream);
        }
        return;
    }

    const int64_t wg     = dsv4_hc_pre_block_size;
    const int64_t grid_x = ((n_embd + wg - 1) / wg) * wg;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, (size_t) grid_x),
                          sycl::range<2>(1, (size_t) wg)),
        [=](sycl::nd_item<2> item) {
            const int64_t it = item.get_global_id(0);
            const int64_t i0 = item.get_global_id(1);
            if (i0 >= n_embd) {
                return;
            }

            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
                float wv;
                if constexpr (gated) {
                    const float gv = weights[i0*sw0 + ih*sw1 + it*sw2];
                    wv = 1.0f / (1.0f + sycl::exp(-gv));
                } else {
                    wv = weights[ih*sw0 + it*sw1];
                }
                sum += xv * wv;
            }

            dst[i0*sd0 + it*sd1] = scale * sum;
        });
}

static void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_f32_sycl(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter,
        queue_ptr stream) {
    constexpr int comb_offset = 2*DSV4_HC;

    const int64_t block_size = 256;
    const int64_t num_blocks = (n_tokens + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item_ct1) {
            const int64_t it = item_ct1.get_global_id(0);

            if (it >= n_tokens) {
                return;
            }

            const float scale_comb = scale[2*ss0];
            float comb[DSV4_HC*DSV4_HC];

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                float max = -INFINITY;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
                    comb[idx] = v;
                    max = fmaxf(max, v);
                }

                float sum = 0.0f;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = expf(comb[idx] - max);
                    comb[idx] = v;
                    sum += v;
                }

                const float inv_sum = 1.0f / sum;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    comb[idx] = comb[idx] * inv_sum + eps;
                }
            }

            dsv4_hc_comb_norm_cols(comb, eps);
            for (int32_t i = 1; i < n_iter; ++i) {
                dsv4_hc_comb_norm_rows(comb, eps);
                dsv4_hc_comb_norm_cols(comb, eps);
            }

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
                }
            }
        });
}

// tunable: one work-item per (embedding element, stream, token)
static constexpr int dsv4_hc_post_block_size = 256;

// comb == nullptr is identity mixing: each destination stream keeps its own residual
// instead of summing across the streams.
template <bool has_comb>
static void dsv4_hc_post_f32_sycl(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        queue_ptr stream) {
    if (n_embd <= 0 || hc <= 0 || n_tokens <= 0) {
        return;
    }

    const bool can_vec4 =
        (hc == DSV4_HC) &&
        (n_embd % 4 == 0) &&
        (sx0 == 1) && (sr0 == 1) && (sd0 == 1) &&
        ((sx1 & 3) == 0) &&
        ((sr1 & 3) == 0) && ((sr2 & 3) == 0) &&
        ((sd1 & 3) == 0) && ((sd2 & 3) == 0) &&
        ((((uintptr_t) x | (uintptr_t) residual | (uintptr_t) dst) & 15) == 0);

    if (can_vec4) {
        const int64_t n_embd4 = n_embd >> 2;
        const int64_t wg      = (n_tokens <= 8 && n_embd4 >= 64) ? 64 : 128;
        const int64_t grid_x  = ((n_embd4 + wg - 1) / wg) * wg;

        const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
        const sycl::float4 * r4 = reinterpret_cast<const sycl::float4 *>(residual);
        sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst);

        const int64_t sx1_4 = sx1 >> 2;
        const int64_t sr1_4 = sr1 >> 2;
        const int64_t sr2_4 = sr2 >> 2;
        const int64_t sd1_4 = sd1 >> 2;
        const int64_t sd2_4 = sd2 >> 2;

        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, (size_t) grid_x),
                              sycl::range<2>(1, (size_t) wg)),
            [=](sycl::nd_item<2> item) {
                const int64_t it = item.get_global_id(0);
                const int64_t i4 = item.get_global_id(1);
                if (i4 >= n_embd4) {
                    return;
                }

                const sycl::float4   xv    = x4[it * sx1_4 + i4];
                const sycl::float4 * r_tok = r4 + it * sr2_4;
                sycl::float4 *       d_tok = d4 + it * sd2_4;
                const float *        p_tok = post + it * sp1;

                if constexpr (has_comb) {
                    sycl::float4 rv[DSV4_HC];
#pragma unroll
                    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                        rv[isrc] = r_tok[isrc * sr1_4 + i4];
                    }
                    const float * c_tok = comb + it * sc2;
#pragma unroll
                    for (int idst = 0; idst < DSV4_HC; ++idst) {
                        sycl::float4 sum = xv * p_tok[idst * sp0];
                        const float * c_row = c_tok + idst * sc0;
#pragma unroll
                        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                            sum += rv[isrc] * c_row[isrc * sc1];
                        }
                        d_tok[idst * sd1_4 + i4] = sum;
                    }
                } else {
#pragma unroll
                    for (int idst = 0; idst < DSV4_HC; ++idst) {
                        const float p = p_tok[idst * sp0];
                        const sycl::float4 rv = r_tok[idst * sr1_4 + i4];
                        d_tok[idst * sd1_4 + i4] = xv * p + rv;
                    }
                }
            });
        return;
    }

    const int64_t wg     = dsv4_hc_post_block_size;
    const int64_t grid_x = ((n_embd + wg - 1) / wg) * wg;

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_tokens, (size_t) hc, (size_t) grid_x),
                          sycl::range<3>(1, 1, (size_t) wg)),
        [=](sycl::nd_item<3> item) {
            const int64_t it   = item.get_global_id(0);
            const int64_t idst = item.get_global_id(1);
            const int64_t i0   = item.get_global_id(2);
            if (i0 >= n_embd) {
                return;
            }

            float sum = x[i0*sx0 + it*sx1] * post[idst*sp0 + it*sp1];
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
                }
            } else {
                sum += residual[i0*sr0 + idst*sr1 + it*sr2];
            }

            dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
        });
}

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    queue_ptr stream = ctx.stream();

    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        dsv4_hc_pre_f32_sycl<true>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        dsv4_hc_pre_f32_sycl<false>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), /*sw2=*/ 0,
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    }
}

void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    queue_ptr stream = ctx.stream();

    dsv4_hc_comb_f32_sycl(
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter, stream);
}

void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    queue_ptr stream = ctx.stream();

    const auto launch = [&](auto has_comb) {
        dsv4_hc_post_f32_sycl<decltype(has_comb)::value>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            stream);
    };

    if (comb) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}
