/******************************************************************************
* Copyright (C) 2023 Advanced Micro Devices, Inc. All Rights Reserved.
* SPDX-License-Identifier: MIT
******************************************************************************/
/*
 * IMU_capture: dump a whole 4 s capture window from BRAM over UART.
 *
 * Hardware (block design data_capture):
 *   capture pin -> BRAM_IMU_con2.capture   (rising edge starts a 4 s window)
 *   BRAM_IMU_con2.frame_complete -> axi_gpio_0.gpio_io_i(0)
 *       LEVEL: '1' = window finished, BRAM valid; back to '0' on next capture
 *   BRAM word 6*k + 0..5 = Gx Gy Gz Ax Ay Az of frame k (16-bit signed),
 *   k = 0 .. 415 (104 Hz * 4 s). BRAM range must be >= 16K (32K is set) in the Address Editor.
 *
 * The CPU waits for the GPIO bit to go 0 -> 1, then prints the window:
 *   # START frames=416
 *   n Gx Gy Gz Ax Ay Az          one line per frame
 *   ...
 *   # END
 * Lines starting with '#' are ignored by capture_data.py / plot_imu.py.
 * Printing 416 lines at 115200 baud takes about 1.5 s.
 *
 * Scales: gyro  = value * 8.75 / 1000 deg/s              (+-250 dps)
 *         accel = value * 0.122 / 1000 * 9.80665 m/s^2   (+-4 g)
 */

#include <stdio.h>
#include "platform.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xil_io.h"

#define GPIO_DATA       (XPAR_AXI_GPIO_0_BASEADDR + 0x0)   /* channel 1 input value */
#define DONE_BIT        0x1U                               /* gpio_io_i(0) = frame_complete */

#define AXES            6U
#define WINDOW_FRAMES   416U                              /* 4 s at 104 Hz; must match (MAX_ADDR+1)/6 in BRAM_IMU_con2.vhd */
#define WINDOW_WORDS    (WINDOW_FRAMES * AXES)             /* 2496 */

static void dump_window(volatile u32 *bram)
{
    xil_printf("# START frames=%d\r\n", (int)WINDOW_FRAMES);

    for (u32 k = 0; k < WINDOW_FRAMES; k++) {
        volatile u32 *f = &bram[k * AXES];
        xil_printf("%d %d %d %d %d %d %d\r\n", (int)k,
                   (s16)f[0], (s16)f[1], (s16)f[2],
                   (s16)f[3], (s16)f[4], (s16)f[5]);
    }

    xil_printf("# END\r\n");
}

int main(void)
{
    volatile u32 * const bram = (volatile u32 *)XPAR_AXI_BRAM_CTRL_0_BASEADDR;
    u32 prev, now;

    init_platform();

    xil_printf("# IMU_capture ready - press capture to record 10 s\r\n");

    /* Start from the current level, so a window that was already finished
     * before this program started is not printed again. */
    prev = Xil_In32(GPIO_DATA) & DONE_BIT;

    while (1) {
        now = Xil_In32(GPIO_DATA) & DONE_BIT;

        if (now && !prev) {          /* 0 -> 1: a new window has just finished */
            dump_window(bram);
        } else if (!now && prev) {   /* 1 -> 0: next capture started */
            xil_printf("# capturing...\r\n");
        }
        prev = now;
    }

    cleanup_platform();
    return 0;
}
