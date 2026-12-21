/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_SCHEDULING_ADAPTER_H
#define NV_RS_SCHEDULING_ADAPTER_H
#include <linux/types.h>
u32 nv_rs_os_context(void);
void nv_rs_os_busy_ms(u32 ms);
void nv_rs_os_busy_us(u32 us);
void nv_rs_os_sleep_ms(u32 ms);
void nv_rs_os_schedule_tick(void);
void nv_rs_os_illegal_yield(void);
#endif
