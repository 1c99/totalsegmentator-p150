// SPDX-License-Identifier: Apache-2.0
// Fused InstanceNorm writer. Sends this part's (mean, var) tiles to slot `part` of the column root's cb_gather and
// bumps the root's sem 0. On the root it then sends (scale, shift) to cb_ss of every part of the column, sem 1 on
// each. Finally it writes the output pass's tiles to the same tile ids as x. CBs sit at the same L1 address on
// every core of the program, so this core's own get_write_ptr names the remote slot.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t cb_part = get_compile_time_arg_val(1);
constexpr uint32_t cb_gather = get_compile_time_arg_val(2);
constexpr uint32_t cb_scale = get_compile_time_arg_val(3);
constexpr uint32_t cb_shift = get_compile_time_arg_val(4);
constexpr uint32_t cb_ss = get_compile_time_arg_val(5);
constexpr uint32_t OUT_BYTES = get_compile_time_arg_val(6);
constexpr uint32_t PART_BYTES = get_compile_time_arg_val(7);
constexpr uint32_t SS_BYTES = get_compile_time_arg_val(8);
constexpr auto o_args = TensorAccessorArgs<9>();

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t col = get_arg_val<uint32_t>(1);
    const uint32_t r0 = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3);
    const uint32_t Ct = get_arg_val<uint32_t>(4);
    const uint32_t is_root = get_arg_val<uint32_t>(5);
    const uint32_t K = get_arg_val<uint32_t>(6);
    const uint32_t part = get_arg_val<uint32_t>(7);
    const uint32_t root_x = get_arg_val<uint32_t>(8);
    const uint32_t root_y = get_arg_val<uint32_t>(9);
    const uint32_t sem_gather = get_semaphore(0);
    const uint32_t sem_ss = get_semaphore(1);

    cb_wait_front(cb_part, 2);
    const uint32_t slot = get_write_ptr(cb_gather) + part * 2 * PART_BYTES;
    noc_async_write(get_read_ptr(cb_part), get_noc_addr(root_x, root_y, slot), 2 * PART_BYTES);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(root_x, root_y, sem_gather), 1);
    cb_pop_front(cb_part, 2);

    if (is_root) {
        cb_wait_front(cb_scale, 1);
        cb_wait_front(cb_shift, 1);
        const uint32_t ss = get_write_ptr(cb_ss);
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t px = get_arg_val<uint32_t>(10 + 2 * k), py = get_arg_val<uint32_t>(11 + 2 * k);
            noc_async_write(get_read_ptr(cb_scale), get_noc_addr(px, py, ss), SS_BYTES);
            noc_async_write(get_read_ptr(cb_shift), get_noc_addr(px, py, ss + SS_BYTES), SS_BYTES);
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t px = get_arg_val<uint32_t>(10 + 2 * k), py = get_arg_val<uint32_t>(11 + 2 * k);
            noc_semaphore_inc(get_noc_addr(px, py, sem_ss), 1);
        }
        cb_pop_front(cb_scale, 1);
        cb_pop_front(cb_shift, 1);
    }

    const auto oa = TensorAccessor(o_args, o_addr, OUT_BYTES);
    for (uint32_t r = r0; r < r0 + n; ++r) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), oa.get_noc_addr(r * Ct + col), OUT_BYTES);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
