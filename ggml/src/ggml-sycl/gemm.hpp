//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>

extern int g_ggml_sycl_dnn_deterministic;

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        // broadcast as a size-1 dimension: oneDNN f16 matmul is wrong for shifted, only 2-byte aligned base pointers
        const dnnl_dim_t outer = std::min(batches_a, batches_b);
        const dnnl_dim_t ra    = batches_a / outer;
        const dnnl_dim_t rb    = batches_b / outer;
        GGML_ASSERT(ra * outer == batches_a && rb * outer == batches_b);

        dnnl::memory::dims a_dims    = { outer, ra, m, k };
        dnnl::memory::dims a_strides = { stra2 * ra, stra2, stra1, stra0 };
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims    = { outer, rb, k, n };
        dnnl::memory::dims b_strides = { strb2 * rb, strb2, strb0, strb1 };
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        const ggml_backend_sycl_context::dnnl_matmul_key key{
            eng.get(), ctx.device, m, n, k,
            static_cast<int>(at), static_cast<int>(bt), static_cast<int>(ct),
            g_ggml_sycl_dnn_deterministic != 0 ? 1 : 0,
            g_ggml_sycl_fp16 != 0 ? 1 : 0,
            stra0, stra1, stra2, strb0, strb1, strb2, batches_a, batches_b
        };

        std::optional<ggml_backend_sycl_context::dnnl_matmul_entry> entry;
        {
            std::lock_guard<std::mutex> lock(ctx.dnnl_gemm_cache_mtx);
            auto it = ctx.dnnl_gemm_cache.find(key);
            if (it != ctx.dnnl_gemm_cache.end()) {
                entry = it->second;
            }
        }
        if (!entry) {
            const dnnl_dim_t batch_c = std::max(ra, rb);
            dnnl::memory::dims c_dims    = { outer, batch_c, m, n };
            dnnl::memory::dims c_strides = { (dnnl_dim_t) m * n * batch_c, (dnnl_dim_t) m * n, 1, m };
            const auto c_md = dnnl::memory::desc(c_dims, ct, c_strides);
            dnnl::primitive_attr primitive_attr;
            primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            if (g_ggml_sycl_dnn_deterministic) { primitive_attr.set_deterministic(true); }

            if (g_ggml_sycl_fp16) {
                primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
            }
            auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);
            ggml_backend_sycl_context::dnnl_matmul_entry e{ matmul_pd, dnnl::matmul(matmul_pd), matmul_pd.scratchpad_desc().get_size() };
            {
                std::lock_guard<std::mutex> lock(ctx.dnnl_gemm_cache_mtx);
                if (ctx.dnnl_gemm_cache.size() >= 512) {
                    ctx.dnnl_gemm_cache.clear();
                }
                ctx.dnnl_gemm_cache.emplace(key, e);
            }
            entry = std::move(e);
        }

        auto a_mem = dnnl::memory(a_in_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(b_in_md, eng, const_cast<void*>(b));
        auto c_mem = dnnl::memory(entry->pd.dst_desc(), eng, c);

        const auto scratchpad_md = entry->pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = entry->scratchpad_bytes > 0 ? scratchpad.alloc(entry->scratchpad_bytes) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });

        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        entry->prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1);
    }

    static bool supports_s8_gs256(ggml_backend_sycl_context & ctx, const queue_ptr & q) {
#if defined(DNNL_VERSION_MAJOR) && (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR >= 6))
        const int dev = ctx.device;
        if (dev < 0 || dev >= GGML_SYCL_MAX_DEVICES) {
            return false;
        }
        const int det = g_ggml_sycl_dnn_deterministic != 0 ? 1 : 0;
        static std::mutex s_mtx;
        static int s_cap[GGML_SYCL_MAX_DEVICES][2];
        static bool s_init = false;
        std::lock_guard<std::mutex> lock(s_mtx);
        if (!s_init) {
            for (int i = 0; i < GGML_SYCL_MAX_DEVICES; ++i) {
                s_cap[i][0] = -1;
                s_cap[i][1] = -1;
            }
            s_init = true;
        }
        if (s_cap[dev][det] >= 0) {
            return s_cap[dev][det] == 1;
        }
        bool ok = false;
        try {
            const sycl::device sycl_dev = q->get_device();
            const auto sg_sizes = sycl_dev.get_info<sycl::info::device::sub_group_sizes>();
            const bool has_sg16 = std::find(sg_sizes.begin(), sg_sizes.end(), size_t{ 16 }) != sg_sizes.end();
            if (has_sg16 && sycl_dev.has(sycl::aspect::fp16)) {
                auto eng = ctx.engine_dnnl(q);
                auto src_md = dnnl::memory::desc({ 32, 256 }, dt::s8, tag::ab);
                auto wei_md = dnnl::memory::desc({ 256, 32 }, dt::s8, { 1, 256 });
                auto dst_md = dnnl::memory::desc({ 32, 32 }, dt::f32, tag::ab);
                dnnl::primitive_attr attr;
                attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
                if (det) {
                    attr.set_deterministic(true);
                }
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), { 256, 1 }, dt::f32);
                attr.set_scales(DNNL_ARG_SRC,     (1 << 0) | (1 << 1), { 1, 256 }, dt::f32);
                const auto pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
                const std::string impl = pd.impl_info_str();
                ok = impl.find("ref") == std::string::npos;
                if (!ok) {
                    GGML_LOG_WARN("%s: oneDNN has no optimized s8 gs=256 matmul for device %d (picks %s), disabling W8A8\n",
                                  __func__, dev, impl.c_str());
                }
            }
        } catch (...) {
            ok = false;
        }
        s_cap[dev][det] = ok ? 1 : 0;
        return ok;
#else
        GGML_UNUSED(ctx);
        GGML_UNUSED(q);
        return false;
#endif
    }

    static void row_gemm_s8_gs256(ggml_backend_sycl_context & ctx, dnnl_dim_t m, dnnl_dim_t n, dnnl_dim_t k,
        const int8_t * a_s8, const float * a_sc_ab,
        const int8_t * b_s8, const float * b_sc_ab,
        float * c, const queue_ptr & q) {
#if defined(DNNL_VERSION_MAJOR) && (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && DNNL_VERSION_MINOR >= 6))
        GGML_ASSERT(k % QK_K == 0);
        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        const ggml_backend_sycl_context::dnnl_s8_matmul_key key{
            eng.get(), ctx.device, static_cast<int>(m), static_cast<int>(n), static_cast<int>(k)
        };

        std::optional<ggml_backend_sycl_context::dnnl_matmul_entry> entry;
        {
            std::lock_guard<std::mutex> lock(ctx.dnnl_gemm_cache_mtx);
            auto it = ctx.dnnl_s8_gemm_cache.find(key);
            if (it != ctx.dnnl_s8_gemm_cache.end()) {
                entry = it->second;
            }
        }

        // oneDNN requires group scales in ab layout ({K/256, M}, stride {M, 1})
        auto src_md    = dnnl::memory::desc({ n, k }, dt::s8, tag::ab);
        auto wei_md    = dnnl::memory::desc({ k, m }, dt::s8, { 1, k });
        auto src_sc_md = dnnl::memory::desc({ n, k / QK_K }, dt::f32, tag::ab);
        auto wei_sc_md = dnnl::memory::desc({ k / QK_K, m }, dt::f32, tag::ab);

        if (!entry) {
            auto dst_md = dnnl::memory::desc({ n, m }, dt::f32, tag::ab);

            dnnl::primitive_attr attr;
            attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            if (g_ggml_sycl_dnn_deterministic) {
                attr.set_deterministic(true);
            }
            attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1), { QK_K, 1 }, dt::f32);
            attr.set_scales(DNNL_ARG_SRC,     (1 << 0) | (1 << 1), { 1, QK_K }, dt::f32);

            auto matmul_pd = dnnl::matmul::primitive_desc(eng, src_md, wei_md, dst_md, attr);
            ggml_backend_sycl_context::dnnl_matmul_entry e{
                matmul_pd, dnnl::matmul(matmul_pd), matmul_pd.scratchpad_desc().get_size()
            };
            {
                std::lock_guard<std::mutex> lock(ctx.dnnl_gemm_cache_mtx);
                if (ctx.dnnl_s8_gemm_cache.size() >= 512) {
                    ctx.dnnl_s8_gemm_cache.clear();
                }
                ctx.dnnl_s8_gemm_cache.emplace(key, e);
            }
            entry = std::move(e);
        }

        const auto scratchpad_md = entry->pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = entry->scratchpad_bytes > 0 ? scratchpad.alloc(entry->scratchpad_bytes) : nullptr;

        dnnl::memory src_mem(src_md, eng, const_cast<int8_t *>(b_s8));
        dnnl::memory wei_mem(wei_md, eng, const_cast<int8_t *>(a_s8));
        dnnl::memory dst_mem(entry->pd.dst_desc(), eng, c);
        dnnl::memory src_sc_mem(src_sc_md, eng, const_cast<float *>(b_sc_ab));
        dnnl::memory wei_sc_mem(wei_sc_md, eng, const_cast<float *>(a_sc_ab));
        dnnl::memory scratchpad_mem(scratchpad_md, eng, scratchpad_ptr);

        entry->prim.execute(stream, {
            { DNNL_ARG_SRC,                      src_mem },
            { DNNL_ARG_WEIGHTS,                  wei_mem },
            { DNNL_ARG_DST,                      dst_mem },
            { DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC,     src_sc_mem },
            { DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei_sc_mem },
            { DNNL_ARG_SCRATCHPAD,               scratchpad_mem },
        });
#else
        GGML_UNUSED(ctx); GGML_UNUSED(m); GGML_UNUSED(n); GGML_UNUSED(k);
        GGML_UNUSED(a_s8); GGML_UNUSED(a_sc_ab); GGML_UNUSED(b_s8); GGML_UNUSED(b_sc_ab);
        GGML_UNUSED(c); GGML_UNUSED(q);
        GGML_ABORT("row_gemm_s8_gs256 requires oneDNN >= 3.6");
#endif
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
