#include "convert.hpp"
#include "dequantize.hpp"
#include "layout.hpp"
#include "presets.hpp"

template <bool use_fp16, int qk, int qr, dequantize_kernel_t<use_fp16> dequantize_kernel, typename dst_t>
static void dequantize_block(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t k,
                             const sycl::nd_item<3> &item_ct1) {
    const int64_t i = 2 * (item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                       item_ct1.get_local_id(2));

    if (i >= k) {
        return;
    }

    const int64_t ib = i/qk; // block index
    const int64_t iqs = (i%qk)/qr; // quant index
    const int64_t iybs = i - i%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    dfloat2_t<use_fp16> v;
    dequantize_kernel(vx, ib, iqs, v);

    y[iybs + iqs + 0] = v.x();
    y[iybs + iqs + y_offset] = v.y();
}

template <bool use_fp16, int qk, int qr, dequantize_kernel_t<use_fp16> dequantize_kernel, typename dst_t>
static void dequantize_block_sycl(const void *__restrict__ vx,
                                  dst_t *__restrict__ y, const int64_t k,
                                  dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + 2*SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2*SYCL_DEQUANTIZE_BLOCK_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});
        stream->parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(1, 1, num_blocks) *
                    sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block<use_fp16, qk, qr, dequantize_kernel>(vx, y, k, item_ct1);
            });
    }
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q2_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q2_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q2_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q3_K(vx, y, item_ct1);
                             });
    }
#endif
}

template <typename dst_t>
static void dequantize_row_q3_K_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                             dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_q3_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb);
        });
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_0(vx, y, nb32, item_ct1);
                             });
    }
}

template <typename dst_t>
static void dequantize_row_q4_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // k % QK4_0 == 0 gives whole 32-element blocks, so the k/8 launch covers every row exactly.
    GGML_ASSERT(k % QK4_0 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_q4_0_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_q8_0_sycl_reorder(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {

    dpct::has_capability_or_fail(stream->get_device(),
                                    {sycl::aspect::fp16});

    // flat range<1>, two pairs (4 elements) per item: no nd_range/group math, one vectorized store.
    // k % QK8_0 == 0 implies k % 4 == 0, so the wide launch covers the row exactly (no tail).
    GGML_ASSERT(k % QK8_0 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 4)),
        [=](sycl::id<1> idx) {
            dequantize_block_q8_0_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_q4_1_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb32 = k / 32;
    const int64_t nb = (k + 255) / 256;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q4_1(vx, y, nb32, item_ct1);
                             });
    }
}


template <typename dst_t>
static void dequantize_row_q4_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q4_K_wide(vx, y, nb, it); });
}

template <typename dst_t>
static void dequantize_row_q4_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    const size_t  local_size  = 32;
    const size_t  global_size = nb * local_size;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(12), cgh);

        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(local_size)),
                         [=](sycl::nd_item<1> item_ct1) {
                             dequantize_block_q4_K_reorder(vx, y + item_ct1.get_group(0) * QK_K, item_ct1.get_group(0), get_pointer(scale_local_acc), item_ct1, nb);
                         });
    });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * SYCL_DEQK_WI_PER_BLOCK),
                                           sycl::range<1>((size_t) SYCL_DEQK_WI_PER_BLOCK)),
                         [=](sycl::nd_item<1> it) { dequantize_block_q5_K_wide(vx, y, nb, it); });
}

template <typename dst_t>
static void dequantize_row_q5_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint8_t, 1> scale_local_acc(sycl::range<1>(K_SCALE_SIZE), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
            [=](sycl::nd_item<3> item_ct1) {
                dequantize_block_q5_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), get_pointer(scale_local_acc), item_ct1, nb);
            });
    });
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl(const void *vx, dst_t *y, const int64_t k,
                                     dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
#if QK_K == 256
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 64),
                                               sycl::range<3>(1, 1, 64)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }
#else
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_q6_K(vx, y, item_ct1);
                             });
    }

#endif
}

template <typename dst_t>
static void dequantize_row_q6_K_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;

    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });

    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 64), sycl::range<3>(1, 1, 64)),
        [=](sycl::nd_item<3> item_ct1) { dequantize_block_q6_K_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb); });
}

template <typename dst_t>
static void dequantize_row_iq1_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_s(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq1_m_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq1_m(
                                     vx, y, item_ct1, iq1s_grid_gpu
                                     );
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xxs(
                                     vx, y, item_ct1, iq2xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_xs(
                                     vx, y, item_ct1, iq2xs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                      dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq2_s(vx, y, item_ct1);
                             });
        });
    }
}


template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_xxs(
                                     vx, y, item_ct1, iq3xxs_grid,
                                     ksigns_iq2xs, kmask_iq2xs);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_xxs_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                                dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_xxs_reorder(
                vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2), item_ct1, nb,
                iq3xxs_grid, ksigns_iq2xs, kmask_iq2xs);
        });
}

// a reordered iq2 expert slice of k values: one work-group of 32 a block, as the canonical launchers
template <typename dst_t, typename F>
static void dequantize_row_layout_reorder_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream,
                                               F block) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb * 32), sycl::range<3>(1, 1, 32)),
                         [=](sycl::nd_item<3> item_ct1) { block(vx, y, item_ct1, nb); });
}

template <typename dst_t>
static void dequantize_row_iq2_xxs_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    dequantize_row_layout_reorder_sycl(vx, y, k, stream, [](const void * x, dst_t * yy, const sycl::nd_item<3> & it,
                                                            int64_t nb) { dequantize_block_iq2_xxs_reorder(x, yy, it, nb); });
}

template <typename dst_t>
static void dequantize_row_iq2_xs_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    dequantize_row_layout_reorder_sycl(vx, y, k, stream, [](const void * x, dst_t * yy, const sycl::nd_item<3> & it,
                                                            int64_t nb) { dequantize_block_iq2_xs_reorder(x, yy, it, nb); });
}

template <typename dst_t>
static void dequantize_row_iq2_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    dequantize_row_layout_reorder_sycl(vx, y, k, stream, [](const void * x, dst_t * yy, const sycl::nd_item<3> & it,
                                                            int64_t nb) { dequantize_block_iq2_s_reorder(x, yy, it, nb); });
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl(const void *vx, dst_t *y, const int64_t k,
                                        dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                                   sycl::range<3>(1, 1, 32),
                                               sycl::range<3>(1, 1, 32)),
                             [=](sycl::nd_item<3> item_ct1) {
                                 dequantize_block_iq3_s(
                                     vx, y, item_ct1, kmask_iq2xs, iq3s_grid);
                             });
        });
    }
}

template <typename dst_t>
static void dequantize_row_iq3_s_sycl_reorder(const void * vx, dst_t * y, const int64_t k,
                                              dpct::queue_ptr stream) {
    const int64_t nb = k / QK_K;
    dpct::has_capability_or_fail(stream->get_device(), { sycl::aspect::fp16 });
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_iq3_s_reorder(vx, y + item_ct1.get_group(2) * QK_K, item_ct1.get_group(2),
                                           item_ct1, nb, kmask_iq2xs, iq3s_grid);
        });
}

template <typename dst_t>
static void dequantize_row_iq4_xs_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
#if QK_K == 64
    dequantize_row_iq4_nl_sycl(vx, y, k, stream);
#else
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_xs(vx, y, item_ct1);
                      });
            });
      }
#endif
}

template <typename dst_t>
static void dequantize_row_iq4_nl_sycl(const void *vx, dst_t *y, const int64_t k,
                                       dpct::queue_ptr stream) {
    const int64_t nb = (k + QK_K - 1) / QK_K;
      {
            dpct::has_capability_or_fail(stream->get_device(),
                                         {sycl::aspect::fp16});

            stream->submit([&](sycl::handler &cgh) {
                  cgh.parallel_for(
                      sycl::nd_range<3>(sycl::range<3>(1, 1, nb) *
                                            sycl::range<3>(1, 1, 32),
                                        sycl::range<3>(1, 1, 32)),
                      [=](sycl::nd_item<3> item_ct1) {
                            dequantize_block_iq4_nl(vx, y, item_ct1);
                      });
            });
      }
}

template <ggml_type type, typename dst_t>
static void dequantize_row_iq4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, four qs bytes (8 outputs) per item
    GGML_ASSERT(k % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_iq4_reorder_wide<type>(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    const int nb = (k + QK_K - 1) / QK_K;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> item_ct1) {
            dequantize_block_mxfp4(vx, y, item_ct1);
        });
}

template <typename dst_t>
static void dequantize_row_mxfp4_sycl_reorder(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    // flat range<1>, four qs bytes (8 outputs) per item: two vectorized stores.
    // Each 32-element block holds QK_MXFP4/2 = 16 qs bytes = 4 items, so the
    // k/8 launch covers the row exactly (k % QK_MXFP4 == 0 asserted).
    GGML_ASSERT(k % QK_MXFP4 == 0);
    stream->parallel_for(sycl::range<1>((size_t) (k / 8)),
        [=](sycl::id<1> idx) {
            dequantize_block_mxfp4_reorder_wide(vx, y, k, idx);
        });
}

template <typename dst_t>
static void dequantize_row_nvfp4_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr stream) {
    GGML_ASSERT(k % QK_NVFP4 == 0);
    const int nb = k / QK_NVFP4;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, nb) * sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32)),
        [=](sycl::nd_item<3> /*item_ct1*/) {
            dequantize_block_nvfp4(vx, y, k);
        });
}


template <bool use_fp16, int qk, int qr, dequantize_kernel_t<use_fp16> dequantize_kernel, typename dst_t>
static void dequantize_block_nc(const void * __restrict__ vx, dst_t * __restrict__ y,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t s01, const int64_t s02, const int64_t s03) {
    auto          item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i00 = 2 * (int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2));

    if (i00 >= ne00) {
        return;
    }

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    const int64_t ibx0 = i03*s03 + i02*s02 + i01*s01;

    const int64_t ib = ibx0 + i00/qk; // block index
    const int64_t iqs = (i00%qk)/qr; // quant index
    const int64_t iybs = i00 - i00%qk; // y block start index
    const int64_t y_offset = qr == 1 ? 1 : qk/2;

    // dequantize
    dfloat2_t<use_fp16> v;

    dequantize_kernel(vx, ib, iqs, v);

    const int64_t iy0 = ((i03*ne02 + i02)*ne01 + i01)*ne00 + iybs + iqs;
    y[iy0 + 0]        = ggml_sycl_cast<dst_t>(v.x());
    y[iy0 + y_offset] = ggml_sycl_cast<dst_t>(v.y());
}


template <bool use_fp16, int qk, int qr, dequantize_kernel_t<use_fp16> dequantize_kernel, typename dst_t>
static void dequantize_block_nc_sycl(const void *    vx,
                                  dst_t *         y,
                                  const int64_t   ne00,
                                  const int64_t   ne01,
                                  const int64_t   ne02,
                                  const int64_t   ne03,
                                  const int64_t   s01,
                                  const int64_t   s02,
                                  const int64_t   s03,
                                  dpct::queue_ptr stream) {
    const dpct::dim3 num_blocks((ne00 + 2 * SYCL_DEQUANTIZE_BLOCK_SIZE - 1) / (2 * SYCL_DEQUANTIZE_BLOCK_SIZE), ne01,
                                ne02 * ne03);
    stream->parallel_for(sycl::nd_range<3>(num_blocks * sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_DEQUANTIZE_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) {
                             GGML_UNUSED(item_ct1);
                             dequantize_block_nc<use_fp16, qk, qr, dequantize_kernel>(vx, y, ne00, ne01, ne02, s01, s02, s03);
                         });
}
template <typename src_t, typename dst_t>
static void convert_unary_nc(const void * __restrict__ vx, dst_t * __restrict__ y, const int64_t ne00, const int64_t ne01,
                          const int64_t ne02, const int64_t s01, const int64_t s02, const int64_t s03,
                          const sycl::nd_item<3> & item_ct1) {

    const int64_t work_group_size = item_ct1.get_local_range(2);
    const int64_t global_id       = item_ct1.get_local_id(2) + work_group_size * item_ct1.get_group(2);

    const int64_t i01 = item_ct1.get_group(1);
    const int64_t i02 = item_ct1.get_group(0) % ne02;
    const int64_t i03 = item_ct1.get_group(0) / ne02;

    // make each work-item deal with more elements since sycl global range can not exceed max int
    const src_t * x = static_cast<const src_t *>(vx);
    const int64_t ix = i03 * s03 + i02 * s02 + i01 * s01;
    const int64_t iy = ((i03 * ne02 + i02) * ne01 + i01) * ne00;

#pragma unroll
    for (int64_t i00 = global_id; i00 < ne00; i00 += work_group_size * item_ct1.get_group_range(2)) {
        y[iy + i00] = ggml_sycl_cast<dst_t>(x[ix + i00]);
    }
}

template <typename src_t, typename dst_t>
static void convert_unary_nc_sycl(const void * __restrict__ vx, dst_t * __restrict__ y,
                                  const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
                                  const int64_t s01, const int64_t s02, const int64_t s03, dpct::queue_ptr queue) {
    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, sycl::half>) {
        if (ne01 == 1 && ne02 == 1 && ne03 == 1 && ne00 > 0) {
            if ((ne00 % 8) == 0 && ((uintptr_t) vx & 15) == 0 && ((uintptr_t) y & 15) == 0) {
                const int64_t n8 = ne00 / 8;
                const size_t  g  = ((size_t) (n8 + 255) / 256) * 256;
                const sycl::float4 * x4 = static_cast<const sycl::float4 *>(vx);
                sycl::uint4 *        y8 = reinterpret_cast<sycl::uint4 *>(y);
                queue->parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(256)),
                    [=](sycl::nd_item<1> it) {
                        const int64_t i = (int64_t) it.get_global_id(0);
                        if (i >= n8) return;
                        const sycl::float4 a = x4[2 * i];
                        const sycl::float4 b = x4[2 * i + 1];
                        const sycl::half4 h0 = a.convert<sycl::half, sycl::rounding_mode::rte>();
                        const sycl::half4 h1 = b.convert<sycl::half, sycl::rounding_mode::rte>();
                        const sycl::uint2 lo = sycl::bit_cast<sycl::uint2>(h0);
                        const sycl::uint2 hi = sycl::bit_cast<sycl::uint2>(h1);
                        y8[i] = sycl::uint4(lo.x(), lo.y(), hi.x(), hi.y());
                    });
                return;
            }
            if ((ne00 % 4) == 0 && ((uintptr_t) vx & 15) == 0 && ((uintptr_t) y & 7) == 0) {
                const int64_t n4 = ne00 / 4;
                const size_t  g  = ((size_t) (n4 + 255) / 256) * 256;
                const sycl::float4 * x4 = static_cast<const sycl::float4 *>(vx);
                sycl::half4 *        y4 = reinterpret_cast<sycl::half4 *>(y);
                queue->parallel_for(sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(256)),
                    [=](sycl::nd_item<1> it) {
                        const int64_t i = (int64_t) it.get_global_id(0);
                        if (i >= n4) return;
                        y4[i] = x4[i].convert<sycl::half, sycl::rounding_mode::rte>();
                    });
                return;
            }
        }
        if (ne00 > 0 && ne01 > 0 && ne02 > 0 && ne03 > 0 &&
            (ne00 % 4) == 0 && (s01 % 4) == 0 && (s02 % 4) == 0 && (s03 % 4) == 0 &&
            ((uintptr_t) vx & 15) == 0 && ((uintptr_t) y & 7) == 0) {
            const int64_t n4   = ne00 / 4;
            const int64_t s1_4 = s01 / 4;
            const int64_t s2_4 = s02 / 4;
            const int64_t s3_4 = s03 / 4;
            sycl::range<3> global_size(ne02 * ne03, ne01, ceil_div(n4, (int64_t) SYCL_DEQUANTIZE_BLOCK_SIZE));
            int64_t downsized_workgroup = downsample_sycl_global_range(
                (int64_t) (global_size[0] * global_size[1] * global_size[2]), SYCL_DEQUANTIZE_BLOCK_SIZE);
            GGML_ASSERT(downsized_workgroup >= 1);
            sycl::range<3> workgroup_size(1, 1, downsized_workgroup);
            const sycl::float4 * x4 = static_cast<const sycl::float4 *>(vx);
            sycl::half4 *        y4 = reinterpret_cast<sycl::half4 *>(y);
            queue->parallel_for(sycl::nd_range<3>(global_size * workgroup_size, workgroup_size),
                [=](sycl::nd_item<3> item_ct1) {
                    const int64_t wg_sz = item_ct1.get_local_range(2);
                    const int64_t gid   = item_ct1.get_local_id(2) + wg_sz * item_ct1.get_group(2);
                    const int64_t i01   = item_ct1.get_group(1);
                    const int64_t i02   = item_ct1.get_group(0) % ne02;
                    const int64_t i03   = item_ct1.get_group(0) / ne02;
                    const int64_t ix    = i03 * s3_4 + i02 * s2_4 + i01 * s1_4;
                    const int64_t iy    = ((i03 * ne02 + i02) * ne01 + i01) * n4;
                    const int64_t step  = wg_sz * item_ct1.get_group_range(2);
                    for (int64_t i00 = gid; i00 < n4; i00 += step) {
                        y4[iy + i00] = x4[ix + i00].convert<sycl::half, sycl::rounding_mode::rte>();
                    }
                });
            return;
        }
    }

    sycl::range<3> global_size(ne02 * ne03, ne01, ceil_div(ne00, SYCL_DEQUANTIZE_BLOCK_SIZE));

    // decrease global range when it exceeds the max int
    // TODO: Downsample logic is separated from the kernel, a rewrite is desirable
    // count every dimension: the range is (ne02*ne03) x ne01 x blocks, so ne01 alone can push it past INT_MAX
    int64_t        downsized_workgroup = downsample_sycl_global_range(
        (int64_t) (global_size[0] * global_size[1] * global_size[2]), SYCL_DEQUANTIZE_BLOCK_SIZE);
    GGML_ASSERT(downsized_workgroup >= 1);
    sycl::range<3> workgroup_size(1, 1, downsized_workgroup);

    queue->parallel_for(sycl::nd_range<3>(global_size * workgroup_size, workgroup_size), [=](sycl::nd_item<3> item_ct1) {
        convert_unary_nc<src_t>(vx, y, ne00, ne01, ne02, s01, s02, s03, item_ct1);
    });
}

template <typename src_t, typename dst_t>
static void convert_unary_sycl(const void * vx, dst_t * y, const int64_t k, dpct::queue_ptr queue) {
    convert_unary_nc_sycl<src_t>(vx, y, k, 1, 1, 1, k, k, k, queue);
}


static bool is_reordered_src0(const ggml_tensor * dst) {
    return dst->src[0]->extra &&
           ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder;
}

template <bool use_fp16, typename dst_t>
static to_t_sycl_t<dst_t> ggml_get_dequant_sycl(ggml_type type, ggml_tensor * dst) {
    switch (type) {
        case GGML_TYPE_Q1_0:
            return dequantize_block_sycl<use_fp16, QK1_0, QR1_0, dequantize_q1_0<use_fp16>, dst_t>;
        case GGML_TYPE_Q2_0:
            return dequantize_block_sycl<use_fp16, QK2_0, QR2_0, dequantize_q2_0<use_fp16>, dst_t>;
        case GGML_TYPE_Q4_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_0_sycl_reorder;
            } else if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_0_sycl;
            } else {
                return dequantize_block_sycl<use_fp16, QK4_0, QR4_0, dequantize_q4_0<use_fp16>, dst_t>;
            }
        case GGML_TYPE_Q4_1:
            if constexpr (std::is_same_v<dst_t, float>) {
                return dequantize_row_q4_1_sycl;
            } else {
                return dequantize_block_sycl<use_fp16, QK4_1, QR4_1, dequantize_q4_1<use_fp16>, dst_t>;
            }
        case GGML_TYPE_Q5_0:
            return dequantize_block_sycl<use_fp16, QK5_0, QR5_0, dequantize_q5_0<use_fp16>, dst_t>;
        case GGML_TYPE_Q5_1:
            return dequantize_block_sycl<use_fp16, QK5_1, QR5_1, dequantize_q5_1<use_fp16>, dst_t>;
        case GGML_TYPE_Q8_0:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q8_0_sycl_reorder;
            } else {
                return dequantize_block_sycl<use_fp16, QK8_0, QR8_0, dequantize_q8_0<use_fp16>, dst_t>;
            }
        case GGML_TYPE_Q2_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q2_K_sycl_reorder;
            } else {
                return dequantize_row_q2_K_sycl;
            }
        case GGML_TYPE_Q3_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q3_K_sycl_reorder;
            } else {
                return dequantize_row_q3_K_sycl;
            }
        case GGML_TYPE_Q4_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q4_K_sycl_reorder;
            } else {
                return dequantize_row_q4_K_sycl;
            }
        case GGML_TYPE_Q5_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q5_K_sycl_reorder;
            } else {
                return dequantize_row_q5_K_sycl;
            }
        case GGML_TYPE_Q6_K:
            if (is_reordered_src0(dst)) {
                return dequantize_row_q6_K_sycl_reorder;
            } else {
                return dequantize_row_q6_K_sycl;
            }
        case GGML_TYPE_IQ1_S:
            return dequantize_row_iq1_s_sycl;
        case GGML_TYPE_IQ1_M:
            return dequantize_row_iq1_m_sycl;
        case GGML_TYPE_IQ2_XXS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_xxs_sycl_reorder;
            }
            return dequantize_row_iq2_xxs_sycl;
        case GGML_TYPE_IQ2_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_xs_sycl_reorder;
            }
            return dequantize_row_iq2_xs_sycl;
        case GGML_TYPE_IQ2_S:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq2_s_sycl_reorder;
            }
            return dequantize_row_iq2_s_sycl;
        case GGML_TYPE_IQ3_XXS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_xxs_sycl_reorder;
            } else {
                return dequantize_row_iq3_xxs_sycl;
            }
        case GGML_TYPE_IQ3_S:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq3_s_sycl_reorder;
            } else {
                return dequantize_row_iq3_s_sycl;
            }
        case GGML_TYPE_IQ4_XS:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_sycl_reorder<GGML_TYPE_IQ4_XS>;
            } else {
                return dequantize_row_iq4_xs_sycl;
            }
        case GGML_TYPE_IQ4_NL:
            if (is_reordered_src0(dst)) {
                return dequantize_row_iq4_sycl_reorder<GGML_TYPE_IQ4_NL>;
            } else {
                return dequantize_row_iq4_nl_sycl;
            }
        case GGML_TYPE_MXFP4:
            if (is_reordered_src0(dst)) {
                return dequantize_row_mxfp4_sycl_reorder;
            }
            return dequantize_row_mxfp4_sycl;
        case GGML_TYPE_NVFP4:
            return dequantize_row_nvfp4_sycl;
        case GGML_TYPE_F32:
            if constexpr (std::is_same_v<dst_t, sycl::half>) {
                return convert_unary_sycl<float>;
            }
            break;
        case GGML_TYPE_F16:
            if constexpr (std::is_same_v<dst_t, float>) {
                return convert_unary_sycl<sycl::half>;
            }
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
#endif
        case GGML_TYPE_F8_E4M3:
            return convert_unary_sycl<ggml_fp8_e4m3_t>;
        default:
            break;
    }
    GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
}

to_fp16_sycl_t ggml_get_to_fp16_sycl(ggml_type type, ggml_tensor * dst) {
    return g_ggml_sycl_fp16 ? ggml_get_dequant_sycl<true, sycl::half>(type, dst) :
                              ggml_get_dequant_sycl<false, sycl::half>(type, dst);
}

to_fp32_sycl_t ggml_get_to_fp32_sycl(ggml_type type, ggml_tensor *dst) {
    return g_ggml_sycl_fp16 ? ggml_get_dequant_sycl<true, float>(type, dst) :
                              ggml_get_dequant_sycl<false, float>(type, dst);
}


#ifdef GGML_SYCL_HAS_BF16
to_bf16_sycl_t ggml_get_to_bf16_sycl(ggml_type type, ggml_tensor * /*dst*/) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_sycl<float>;
        case GGML_TYPE_F16:
            return convert_unary_sycl<sycl::half>;
        case GGML_TYPE_BF16:
            return convert_unary_sycl<sycl::ext::oneapi::bfloat16>;
        default:
            GGML_ABORT("fatal error: unsupport data type=%s\n", ggml_type_name(type));
    }
}
#endif

to_fp16_nc_sycl_t ggml_get_to_fp16_nc_sycl(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return convert_unary_nc_sycl<float, sycl::half>;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            return convert_unary_nc_sycl<sycl::ext::oneapi::bfloat16, sycl::half>;
#endif
        case GGML_TYPE_Q1_0:
            return g_ggml_sycl_fp16 ? dequantize_block_nc_sycl<true, QK1_0, QR1_0, dequantize_q1_0<true>, sycl::half> :
                                      dequantize_block_nc_sycl<false, QK1_0, QR1_0, dequantize_q1_0<false>, sycl::half>;
        case GGML_TYPE_Q4_0:
            return g_ggml_sycl_fp16 ? dequantize_block_nc_sycl<true, QK4_0, QR4_0, dequantize_q4_0<true>, sycl::half> :
                                      dequantize_block_nc_sycl<false, QK4_0, QR4_0, dequantize_q4_0<false>, sycl::half>;
        case GGML_TYPE_Q4_1:
            return g_ggml_sycl_fp16 ? dequantize_block_nc_sycl<true, QK4_1, QR4_1, dequantize_q4_1<true>, sycl::half> :
                                      dequantize_block_nc_sycl<false, QK4_1, QR4_1, dequantize_q4_1<false>, sycl::half>;
        case GGML_TYPE_Q5_0:
            return g_ggml_sycl_fp16 ? dequantize_block_nc_sycl<true, QK5_0, QR5_0, dequantize_q5_0<true>, sycl::half> :
                                      dequantize_block_nc_sycl<false, QK5_0, QR5_0, dequantize_q5_0<false>, sycl::half>;
        case GGML_TYPE_Q5_1:
            return g_ggml_sycl_fp16 ? dequantize_block_nc_sycl<true, QK5_1, QR5_1, dequantize_q5_1<true>, sycl::half> :
                                      dequantize_block_nc_sycl<false, QK5_1, QR5_1, dequantize_q5_1<false>, sycl::half>;
        case GGML_TYPE_Q8_0:
            return g_ggml_sycl_fp16 ? dequantize_block_nc_sycl<true, QK8_0, QR8_0, dequantize_q8_0<true>, sycl::half> :
                                      dequantize_block_nc_sycl<false, QK8_0, QR8_0, dequantize_q8_0<false>, sycl::half>;
        default:
            return nullptr;
    }
}

#if GGML_SYCL_DNNL
static inline void quantize_tile_to_s8_gs256(sycl::sub_group sg, int l, const float (&vals)[16], float amax,
                                             int8_t * __restrict__ dst_tile, float * __restrict__ dst_sc) {
    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
    const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int8_t q8[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int iv = (int) sycl::rint(vals[i] * inv_sc);
        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
        q8[i] = (int8_t) iv;
    }
    *reinterpret_cast<sycl::int4 *>(dst_tile) = *reinterpret_cast<const sycl::int4 *>(q8);
    if (l == 0) {
        *dst_sc = sc_out;
    }
}

template <bool REORDERED>
static void dequantize_q4_K_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    using layout = ggml_sycl_layout<block_q4_K>;
    static_assert(sizeof(block_q4_K) == 144 &&
                  offsetof(block_q4_K, dm) == layout::seg[layout::DM].aos &&
                  offsetof(block_q4_K, scales) == layout::seg[layout::SC].aos &&
                  offsetof(block_q4_K, qs) == layout::seg[layout::QS].aos);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int g32 = l >> 1;

            const uint8_t * scp;
            const uint8_t * qsp;
            sycl::half2 dm_v;
            if constexpr (REORDERED) {
                qsp  = base + ib * layout::seg[layout::QS].size;
                scp  = base + nb * layout::seg[layout::QS].size + ib * layout::seg[layout::SC].size;
                dm_v = *reinterpret_cast<const sycl::half2 *>(
                    base + nb * (layout::seg[layout::QS].size + layout::seg[layout::SC].size) +
                    ib * layout::seg[layout::DM].size);
            } else {
                const uint8_t * blk = base + ib * sizeof(block_q4_K);
                dm_v = *reinterpret_cast<const sycl::half2 *>(blk + layout::seg[layout::DM].aos);
                scp  = blk + layout::seg[layout::SC].aos;
                qsp  = blk + layout::seg[layout::QS].aos;
            }

            const uint8_t sv = g32 < 4 ? (scp[g32] & 63) : ((scp[g32 + 4] & 0xF) | ((scp[g32 - 4] >> 6) << 4));
            const uint8_t mv = g32 < 4 ? (scp[g32 + 4] & 63) : ((scp[g32 + 4] >> 4) | ((scp[g32] >> 6) << 4));
            const float d  = (float) dm_v.x() * (float) sv;
            const float mn = (float) dm_v.y() * (float) mv;

            const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4 *>(qsp + (l >> 2) * 32 + (l & 1) * 16);
            const int sh = ((l >> 1) & 1) * 4;
            const uint32_t u[4] = { raw.x(), raw.y(), raw.z(), raw.w() };
            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v0 = d * (float) ((u[c] >> (0  + sh)) & 0xF) - mn;
                const float v1 = d * (float) ((u[c] >> (8  + sh)) & 0xF) - mn;
                const float v2 = d * (float) ((u[c] >> (16 + sh)) & 0xF) - mn;
                const float v3 = d * (float) ((u[c] >> (24 + sh)) & 0xF) - mn;
                vals[c * 4 + 0] = v0;
                vals[c * 4 + 1] = v1;
                vals[c * 4 + 2] = v2;
                vals[c * 4 + 3] = v3;
                amax = sycl::fmax(amax, sycl::fmax(sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                                                   sycl::fmax(sycl::fabs(v2), sycl::fabs(v3))));
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            quantize_tile_to_s8_gs256(sg, l, vals, amax,
                                      dst_s8 + row * (size_t) K + sb * QK_K + l * 16,
                                      dst_sc_ab + sb * (size_t) M + row);
        });
}

template <bool REORDERED>
static void dequantize_q5_K_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, dm) == 0 &&
                  offsetof(block_q5_K, scales) == 4 && offsetof(block_q5_K, qh) == 16 &&
                  offsetof(block_q5_K, qs) == 48);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int g32 = l >> 1;

            const uint8_t * scp;
            const uint8_t * qhp;
            const uint8_t * qsp;
            sycl::half2 dm_v;
            if constexpr (REORDERED) {
                qsp  = base + ib * (QK_K / 2);
                qhp  = base + nb * (QK_K / 2) + ib * (QK_K / 8);
                scp  = base + nb * (QK_K / 2 + QK_K / 8) + ib * K_SCALE_SIZE;
                dm_v = *reinterpret_cast<const sycl::half2 *>(
                    base + nb * (QK_K / 2 + QK_K / 8 + K_SCALE_SIZE) + ib * sizeof(sycl::half2));
            } else {
                const uint8_t * blk = base + ib * sizeof(block_q5_K);
                dm_v = *reinterpret_cast<const sycl::half2 *>(blk);
                scp  = blk + 4;
                qhp  = blk + 16;
                qsp  = blk + 48;
            }

            const uint8_t sv = g32 < 4 ? (scp[g32] & 63) : ((scp[g32 + 4] & 0xF) | ((scp[g32 - 4] >> 6) << 4));
            const uint8_t mv = g32 < 4 ? (scp[g32 + 4] & 63) : ((scp[g32 + 4] >> 4) | ((scp[g32] >> 6) << 4));
            const float d  = (float) dm_v.x() * (float) sv;
            const float mn = (float) dm_v.y() * (float) mv;

            const int off = (l & 1) * 16;
            const int sh  = ((l >> 1) & 1) * 4;
            const uint32_t hm = 1u << g32;
            const sycl::uint4 raw_s = *reinterpret_cast<const sycl::uint4 *>(qsp + (l >> 2) * 32 + off);
            const sycl::uint4 raw_h = *reinterpret_cast<const sycl::uint4 *>(qhp + off);
            const uint32_t us[4] = { raw_s.x(), raw_s.y(), raw_s.z(), raw_s.w() };
            const uint32_t uh[4] = { raw_h.x(), raw_h.y(), raw_h.z(), raw_h.w() };
            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t q4 = (us[c] >> (b * 8 + sh)) & 0xFu;
                    const uint32_t qh = ((uh[c] >> (b * 8)) & hm) ? 16u : 0u;
                    const float v = d * (float) (q4 + qh) - mn;
                    vals[c * 4 + b] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                }
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_q6_K_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, ql) == 0 &&
                  offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 &&
                  offsetof(block_q6_K, d) == 208);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int ip  = l >> 3;
            const int eh0 = (l & 7) * 16;

            const uint8_t * ql_base;
            const uint8_t * qh_base;
            const int8_t *  sc_base;
            float dv;
            if constexpr (REORDERED) {
                ql_base = base + ib * (QK_K / 2);
                qh_base = base + nb * (QK_K / 2) + ib * (QK_K / 4);
                sc_base = reinterpret_cast<const int8_t *>(base + nb * (QK_K / 2 + QK_K / 4) + ib * (QK_K / 16));
                dv      = (float) *reinterpret_cast<const sycl::half *>(
                    base + nb * (QK_K / 2 + QK_K / 4 + QK_K / 16) + ib * sizeof(sycl::half));
            } else {
                const uint8_t * blk = base + ib * sizeof(block_q6_K);
                ql_base = blk;
                qh_base = blk + 128;
                sc_base = reinterpret_cast<const int8_t *>(blk + 192);
                dv      = (float) *reinterpret_cast<const sycl::half *>(blk + 208);
            }

            const float d_sc  = dv * (float) sc_base[l];
            const int   shift = (eh0 >= 64) ? 4 : 0;
            const int   qb    = 2 * (eh0 / 32);
            const uint8_t * ql_p = ql_base + 64 * ip + (eh0 & 63);
            const uint8_t * qh_p = qh_base + 32 * ip + (eh0 & 31);

            float vals[16];
            float amax = 0.0f;
            if constexpr (REORDERED) {
                const sycl::uint4 rl = *reinterpret_cast<const sycl::uint4 *>(ql_p);
                const sycl::uint4 rh = *reinterpret_cast<const sycl::uint4 *>(qh_p);
                const uint32_t ul[4] = { rl.x(), rl.y(), rl.z(), rl.w() };
                const uint32_t uh[4] = { rh.x(), rh.y(), rh.z(), rh.w() };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int q6 = (int) (((ul[c] >> (b * 8 + shift)) & 0xFu) |
                                              (((uh[c] >> (b * 8 + qb)) & 3u) << 4)) - 32;
                        const float v = d_sc * (float) q6;
                        vals[c * 4 + b] = v;
                        amax = sycl::fmax(amax, sycl::fabs(v));
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int q6 = (int) (((ql_p[i] >> shift) & 0xFu) |
                                          (((qh_p[i] >> qb) & 3u) << 4)) - 32;
                    const float v = d_sc * (float) q6;
                    vals[i] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                }
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_iq4_xs_to_s8_gs256_impl(const void * __restrict__ src0,
                                               int8_t * __restrict__ dst_s8,
                                               float * __restrict__ dst_sc_ab,
                                               int64_t M, int64_t K, dpct::queue_ptr stream) {
    static_assert(sizeof(block_iq4_xs) == 136 && offsetof(block_iq4_xs, d) == 0 &&
                  offsetof(block_iq4_xs, scales_h) == 2 && offsetof(block_iq4_xs, scales_l) == 4 &&
                  offsetof(block_iq4_xs, qs) == 8);
    const size_t bpr = (size_t) (K / QK_K);
    const size_t nb  = (size_t) M * bpr;
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l   = (int) sg.get_local_id()[0];
            const int g32 = l >> 1;
            const int sh  = (l & 1) * 4;

            const uint8_t * qsp;
            const uint8_t * meta;
            if constexpr (REORDERED) {
                qsp  = base + ib * (QK_K / 2);
                meta = base + nb * (QK_K / 2) + ib * offsetof(block_iq4_xs, qs);
            } else {
                const uint8_t * blk = base + ib * sizeof(block_iq4_xs);
                meta = blk;
                qsp  = blk + offsetof(block_iq4_xs, qs);
            }

            const float    dh       = (float) *reinterpret_cast<const sycl::half *>(meta);
            const uint16_t scales_h = *reinterpret_cast<const uint16_t *>(meta + 2);
            const uint8_t  scales_l = meta[4 + (g32 >> 1)];
            const int      ls       = (int) (((scales_l >> (4 * (g32 & 1))) & 0xFu) |
                                             (((scales_h >> (2 * g32)) & 3u) << 4)) - 32;
            const float    d_g      = dh * (float) ls;
            const uint8_t * qp      = qsp + g32 * 16;

            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = d_g * (float) kvalues_iq4nl[(qp[i] >> sh) & 0xFu];
                vals[i] = v;
                amax = sycl::fmax(amax, sycl::fabs(v));
            }
            amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
            const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
            int8_t q8[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int iv = (int) sycl::rint(vals[i] * inv_sc);
                iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                q8[i] = (int8_t) iv;
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            *reinterpret_cast<sycl::int4 *>(dst_s8 + row * (size_t) K + sb * QK_K + l * 16) =
                *reinterpret_cast<const sycl::int4 *>(q8);
            if (l == 0) {
                dst_sc_ab[sb * (size_t) M + row] = sc_out;
            }
        });
}

template <bool REORDERED>
static void dequantize_q8_0_to_s8_gs256_impl(const void * __restrict__ src0,
                                             int8_t * __restrict__ dst_s8,
                                             float * __restrict__ dst_sc_ab,
                                             int64_t M, int64_t K, dpct::queue_ptr stream) {
    using layout = ggml_sycl_layout<block_q8_0>;
    static_assert(sizeof(block_q8_0) == 34 &&
                  offsetof(block_q8_0, d) == layout::seg[layout::D].aos &&
                  offsetof(block_q8_0, qs) == layout::seg[layout::QS].aos);
    const size_t bpr    = (size_t) (K / QK_K);
    const size_t nb     = (size_t) M * bpr;
    const size_t nb_q8  = nb * (QK_K / QK8_0);
    if (nb == 0) {
        return;
    }
    const size_t wg_sgs = 16;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((nb + wg_sgs - 1) / wg_sgs) * wg;
    const uint8_t * base = static_cast<const uint8_t *>(src0);
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t ib = it.get_global_id(0) >> 4;
            if (ib >= nb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l       = (int) sg.get_local_id()[0];
            const size_t iq8  = ib * (QK_K / QK8_0) + (size_t) (l >> 1);
            const int off     = (l & 1) * 16;

            float d_v;
            const int8_t * qp;
            if constexpr (REORDERED) {
                qp  = reinterpret_cast<const int8_t *>(base + iq8 * layout::seg[layout::QS].size + off);
                d_v = (float) reinterpret_cast<const sycl::half *>(base + nb_q8 * layout::seg[layout::QS].size)[iq8];
            } else {
                const uint8_t * blk = base + iq8 * sizeof(block_q8_0);
                d_v = (float) *reinterpret_cast<const sycl::half *>(blk + layout::seg[layout::D].aos);
                qp  = reinterpret_cast<const int8_t *>(blk + layout::seg[layout::QS].aos + off);
            }

            float vals[16];
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float v = d_v * (float) qp[i];
                vals[i] = v;
                amax = sycl::fmax(amax, sycl::fabs(v));
            }
            const size_t row = ib / bpr;
            const size_t sb  = ib - row * bpr;
            quantize_tile_to_s8_gs256(sg, l, vals, amax,
                                      dst_s8 + row * (size_t) K + sb * QK_K + l * 16,
                                      dst_sc_ab + sb * (size_t) M + row);
        });
}

bool ggml_sycl_w8a8_supports_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

void ggml_sycl_dequantize_to_s8_gs256(ggml_type type, const void * __restrict__ src0, bool reordered,
                                      int8_t * __restrict__ dst_s8, float * __restrict__ dst_sc_ab,
                                      int64_t M, int64_t K, dpct::queue_ptr stream) {
    GGML_ASSERT(K % QK_K == 0);
    switch (type) {
        case GGML_TYPE_Q4_K:
            if (reordered) dequantize_q4_K_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q4_K_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_Q5_K:
            if (reordered) dequantize_q5_K_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q5_K_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_Q6_K:
            if (reordered) dequantize_q6_K_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q6_K_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            if (reordered) dequantize_iq4_xs_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_iq4_xs_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        case GGML_TYPE_Q8_0:
            if (reordered) dequantize_q8_0_to_s8_gs256_impl<true>(src0, dst_s8, dst_sc_ab, M, K, stream);
            else           dequantize_q8_0_to_s8_gs256_impl<false>(src0, dst_s8, dst_sc_ab, M, K, stream);
            break;
        default:
            GGML_ABORT("ggml_sycl_dequantize_to_s8_gs256: unsupported type %s\n", ggml_type_name(type));
    }
}

template <bool ALIGNED>
static void quantize_f32_to_s8_gs256_impl(const float * __restrict__ src,
                                          int8_t * __restrict__ dst_s8,
                                          float * __restrict__ dst_sc_ab,
                                          int64_t N, int64_t K, dpct::queue_ptr stream) {
    const size_t bpr      = (size_t) (K / QK_K);
    const size_t total_sb = (size_t) N * bpr;
    if (total_sb == 0) {
        return;
    }
    const size_t wg_sgs = 8;
    const size_t wg     = wg_sgs * 16;
    const size_t global = ((total_sb + wg_sgs - 1) / wg_sgs) * wg;
    stream->parallel_for(sycl::nd_range<1>(global, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t sb_idx = it.get_global_id(0) >> 4;
            if (sb_idx >= total_sb) {
                return;
            }
            auto sg = it.get_sub_group();
            const int l     = (int) sg.get_local_id()[0];
            const size_t n  = sb_idx / bpr;
            const size_t sb = sb_idx - n * bpr;
            float vals[16];
            float amax = 0.0f;
            if constexpr (ALIGNED) {
                const sycl::float4 * xp4 = reinterpret_cast<const sycl::float4 *>(src + n * (size_t) K + sb * QK_K);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const sycl::float4 v = xp4[c * 16 + l];
                    vals[c * 4 + 0] = v.x();
                    vals[c * 4 + 1] = v.y();
                    vals[c * 4 + 2] = v.z();
                    vals[c * 4 + 3] = v.w();
                    amax = sycl::fmax(amax, sycl::fmax(sycl::fmax(sycl::fabs(v.x()), sycl::fabs(v.y())),
                                                       sycl::fmax(sycl::fabs(v.z()), sycl::fabs(v.w()))));
                }
                amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                const float sc_out = amax > 0.0f ? (amax / 127.0f) : 0.0f;
                const float inv_sc = amax > 0.0f ? (127.0f / amax) : 0.0f;
                uint32_t * out_u32 = reinterpret_cast<uint32_t *>(dst_s8 + n * (size_t) K + sb * QK_K);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t w = 0u;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int iv = (int) sycl::rint(vals[c * 4 + i] * inv_sc);
                        iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
                        w |= ((uint32_t) (uint8_t) (int8_t) iv) << (8 * i);
                    }
                    out_u32[c * 16 + l] = w;
                }
                if (l == 0) {
                    dst_sc_ab[n * bpr + sb] = sc_out;
                }
            } else {
                const float * xp = src + n * (size_t) K + sb * QK_K + l * 16;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const float v = xp[i];
                    vals[i] = v;
                    amax = sycl::fmax(amax, sycl::fabs(v));
                }
                quantize_tile_to_s8_gs256(sg, l, vals, amax,
                                          dst_s8 + n * (size_t) K + sb * QK_K + l * 16,
                                          dst_sc_ab + n * bpr + sb);
            }
        });
}

void ggml_sycl_quantize_f32_to_s8_gs256(const float * __restrict__ src,
                                        int8_t * __restrict__ dst_s8, float * __restrict__ dst_sc_ab,
                                        int64_t N, int64_t K, dpct::queue_ptr stream) {
    GGML_ASSERT(K % QK_K == 0);
    if ((((uintptr_t) src) & 15) == 0) {
        quantize_f32_to_s8_gs256_impl<true>(src, dst_s8, dst_sc_ab, N, K, stream);
    } else {
        quantize_f32_to_s8_gs256_impl<false>(src, dst_s8, dst_sc_ab, N, K, stream);
    }
}
#endif
