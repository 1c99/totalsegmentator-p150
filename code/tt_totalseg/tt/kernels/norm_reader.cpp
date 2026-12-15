// SPDX-License-Identifier: Apache-2.0
// Fused InstanceNorm reader. x is [1, 1, R, C] TILE interleaved with Ct tile columns. This core owns tile rows
// [r0, r0 + n) of tile column `col` (one part of K). It streams those tiles twice for the statistics. The column's
// root (part 0) also reads gamma and beta and, once all K partial (mean, var) pairs have landed in its cb_gather
// (sem 0 == K), hands them to compute. Every part then waits for the root's (scale, shift) in cb_ss (sem 1) and
// streams its tiles a third time, with the residual, for the output pass.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_res = get_compile_time_arg_val(1);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(2);
constexpr uint32_t cb_beta = get_compile_time_arg_val(3);
constexpr uint32_t cb_gather = get_compile_time_arg_val(4);
constexpr uint32_t cb_ss = get_compile_time_arg_val(5);
constexpr uint32_t HAS_RES = get_compile_time_arg_val(6);
constexpr uint32_t X_BYTES = get_compile_time_arg_val(7);
constexpr uint32_t GB_BYTES = get_compile_time_arg_val(8);
constexpr auto x_args = TensorAccessorArgs<9>();
constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

template <typename Acc>
FORCE_INLINE void read_one(uint32_t cb, const Acc& acc, uint32_t tile, uint32_t bytes) {
    cb_reserve_back(cb, 1);
    noc_async_read(acc.get_noc_addr(tile), get_write_ptr(cb), bytes);
    noc_async_read_barrier();
    cb_push_back(cb, 1);
}

FORCE_INLINE void take(uint32_t cb, uint32_t ntiles, uint32_t sem_id, uint32_t count) {
    cb_reserve_back(cb, ntiles);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    noc_semaphore_wait(sem, count);
    noc_semaphore_set(sem, 0);
    cb_push_back(cb, ntiles);
}

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_arg_val<uint32_t>(2);
    const uint32_t r_addr = get_arg_val<uint32_t>(3);
    const uint32_t col = get_arg_val<uint32_t>(4);
    const uint32_t r0 = get_arg_val<uint32_t>(5);
    const uint32_t n = get_arg_val<uint32_t>(6);
    const uint32_t Ct = get_arg_val<uint32_t>(7);
    const uint32_t is_root = get_arg_val<uint32_t>(8);
    const uint32_t K = get_arg_val<uint32_t>(9);
    const auto xa = TensorAccessor(x_args, x_addr, X_BYTES);
    const auto ga = TensorAccessor(g_args, g_addr, GB_BYTES);
    const auto ba = TensorAccessor(b_args, b_addr, GB_BYTES);
    const auto ra = TensorAccessor(r_args, r_addr, X_BYTES);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t r = r0; r < r0 + n; ++r) {
            read_one(cb_x, xa, r * Ct + col, X_BYTES);
        }
    }
    if (is_root) {
        read_one(cb_gamma, ga, col, GB_BYTES);
        read_one(cb_beta, ba, col, GB_BYTES);
        take(cb_gather, 2 * K, 0, K);
    }
    take(cb_ss, 2, 1, 1);
    for (uint32_t r = r0; r < r0 + n; ++r) {
        read_one(cb_x, xa, r * Ct + col, X_BYTES);
        if constexpr (HAS_RES) {
            read_one(cb_res, ra, r * Ct + col, X_BYTES);
        }
    }
}
