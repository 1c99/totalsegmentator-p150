// SPDX-License-Identifier: Apache-2.0
// Fused InstanceNorm + affine + residual + LeakyReLU for one part (n tile rows) of one tile column, all math in
// fp32 DEST on the SFPU.
//   pass 1: shifted sum over this part's valid rows (the two-pass statistics LLK skips the padding rows of the
//           column's last tile), mean_k = sum * (1/n_k)
//   pass 2: centred M2, var_k = M2 * (1/n_k); (mean_k, var_k) go to cb_part for the writer to send to the root
//   root:   mean = sum_k w_k mean_k, var = sum_k w_k (var_k + (mean_k - mean)^2) with w_k = n_k / R (Chan merge),
//           scale = rsqrt(var + eps) * gamma, shift = beta - mean * scale, to cb_scale / cb_shift
//   pass 3: (scale, shift) from cb_ss; y = x * scale + shift (row broadcast), + residual, LeakyReLU(slope)
// Defines (negative controls only): FUSED_NORM_SKIP_MEAN drops the mean from the shift; FUSED_NORM_SKIP_BETWEEN
// drops the between-part term (mean_k - mean)^2 from the merged variance.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/welford.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_res = get_compile_time_arg_val(1);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(2);
constexpr uint32_t cb_beta = get_compile_time_arg_val(3);
constexpr uint32_t cb_scale = get_compile_time_arg_val(4);
constexpr uint32_t cb_shift = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t cb_part = get_compile_time_arg_val(7);
constexpr uint32_t cb_gather = get_compile_time_arg_val(8);
constexpr uint32_t cb_ss = get_compile_time_arg_val(9);
constexpr uint32_t HAS_RES = get_compile_time_arg_val(10);
constexpr uint32_t HAS_ACT = get_compile_time_arg_val(11);
constexpr uint32_t ARG_W = 7;

constexpr uint32_t D_X = 0, D_MEAN = 1, D_VAR = 2, D_AUX = 3;

FORCE_INLINE void load(uint32_t cb, uint32_t dst, uint32_t idx = 0) {
    cb_wait_front(cb, idx + 1);
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, idx, dst);
}

FORCE_INLINE void stats_pass(uint32_t pass, uint32_t n, uint32_t last_rows) {
    for (uint32_t r = 0; r < n; ++r) {
        cb_wait_front(cb_x, 1);
        copy_tile(cb_x, 0, D_X);
        cb_pop_front(cb_x, 1);
        const uint32_t rows = (r == n - 1) ? last_rows : 32;
        if (pass == 0) {
            if (r == 0) {
                two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(D_X, 0, rows);
            } else {
                two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum>(D_X, 0, rows);
            }
        } else {
            two_pass_stats_update_rows(D_X, 0, rows);
        }
    }
}

// D_MEAN = sum_k w_k mean_k, then D_VAR = sum_k w_k (var_k + (mean_k - mean)^2); D_X and D_AUX are scratch.
FORCE_INLINE void merge_parts(uint32_t K) {
    cb_wait_front(cb_gather, 2 * K);
    fill_tile_init();
    fill_tile(D_MEAN, 0.0f);
    fill_tile(D_VAR, 0.0f);
    for (uint32_t k = 0; k < K; ++k) {
        load(cb_gather, D_X, 2 * k);
        binop_with_scalar_tile_init();
        mul_unary_tile(D_X, get_arg_val<uint32_t>(ARG_W + k));
        add_binary_tile_init();
        add_binary_tile(D_MEAN, D_X, D_MEAN);
    }
    for (uint32_t k = 0; k < K; ++k) {
        load(cb_gather, D_X, 2 * k);
        load(cb_gather, D_AUX, 2 * k + 1);
        sub_binary_tile_init();
        sub_binary_tile(D_X, D_MEAN, D_X);
        mul_binary_tile_init();
        mul_binary_tile(D_X, D_X, D_X);
#ifdef FUSED_NORM_SKIP_BETWEEN
        fill_tile_init();
        fill_tile(D_X, 0.0f);
#endif
        add_binary_tile_init();
        add_binary_tile(D_X, D_AUX, D_X);
        binop_with_scalar_tile_init();
        mul_unary_tile(D_X, get_arg_val<uint32_t>(ARG_W + k));
        add_binary_tile_init();
        add_binary_tile(D_VAR, D_X, D_VAR);
    }
    cb_pop_front(cb_gather, 2 * K);
}

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t last_rows = get_arg_val<uint32_t>(1);
    const uint32_t recip_bits = get_arg_val<uint32_t>(2);
    const uint32_t is_root = get_arg_val<uint32_t>(3);
    const uint32_t K = get_arg_val<uint32_t>(4);
    const uint32_t eps_bits = get_arg_val<uint32_t>(5);
    const uint32_t slope_bits = get_arg_val<uint32_t>(6);

    compute_kernel_hw_startup(cb_x, cb_out);
    // copy_init before the statistics init and not inside the passes: the two-pass LLK owns the address modes.
    reconfig_data_format_srca(cb_x);
    copy_init(cb_x);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(D_MEAN, 0.0f);
    fill_tile(D_VAR, 0.0f);
    two_pass_stats_init_shifted();
    stats_pass(0, n, last_rows);
    two_pass_stats_finish_shifted_mean(recip_bits);
    stats_pass(1, n, last_rows);
    two_pass_stats_finalize_to_row<true, true>(D_MEAN, recip_bits);
    tile_regs_commit();
    cb_reserve_back(cb_part, 2);
    tile_regs_wait();
    pack_reconfig_data_format(cb_part);
    pack_tile(D_MEAN, cb_part);
    pack_tile(D_VAR, cb_part);
    tile_regs_release();
    cb_push_back(cb_part, 2);

    if (is_root) {
        tile_regs_acquire();
        merge_parts(K);
        binop_with_scalar_tile_init();
        add_unary_tile(D_VAR, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(D_VAR);
        load(cb_gamma, D_X);
        cb_pop_front(cb_gamma, 1);
        mul_binary_tile_init();
        mul_binary_tile(D_VAR, D_X, D_VAR);
#ifndef FUSED_NORM_SKIP_MEAN
        mul_binary_tile(D_MEAN, D_VAR, D_MEAN);
#else
        fill_tile_init();
        fill_tile(D_MEAN, 0.0f);
#endif
        load(cb_beta, D_X);
        cb_pop_front(cb_beta, 1);
        sub_binary_tile_init();
        sub_binary_tile(D_X, D_MEAN, D_X);
        tile_regs_commit();
        cb_reserve_back(cb_scale, 1);
        cb_reserve_back(cb_shift, 1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_scale);
        pack_tile(D_VAR, cb_scale);
        pack_tile(D_X, cb_shift);
        tile_regs_release();
        cb_push_back(cb_scale, 1);
        cb_push_back(cb_shift, 1);
    }

    pack_reconfig_data_format(cb_out);
    for (uint32_t r = 0; r < n; ++r) {
        tile_regs_acquire();
        load(cb_x, D_X);
        cb_pop_front(cb_x, 1);
        load(cb_ss, D_MEAN, 0);
        load(cb_ss, D_VAR, 1);
        sfpu_mul_bcast_row_init();
        sfpu_mul_bcast_row(D_X, D_MEAN);
        sfpu_add_bcast_row_init();
        sfpu_add_bcast_row(D_X, D_VAR);
        if constexpr (HAS_RES) {
            load(cb_res, D_AUX);
            cb_pop_front(cb_res, 1);
            add_binary_tile_init();
            add_binary_tile(D_X, D_AUX, D_X);
        }
        if constexpr (HAS_ACT) {
            leaky_relu_tile_init();
            leaky_relu_tile(D_X, slope_bits);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out, 1);
        tile_regs_wait();
        pack_tile(D_X, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
    cb_pop_front(cb_ss, 2);
}
