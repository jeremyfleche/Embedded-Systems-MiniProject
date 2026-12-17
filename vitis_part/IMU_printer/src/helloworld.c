/******************************************************************************
* Copyright (C) 2023 Advanced Micro Devices, Inc. All Rights Reserved.
* SPDX-License-Identifier: MIT
******************************************************************************/
/*
 * helloworld.c: simple test application
 *
 * This application configures UART 16550 to baud rate 9600.
 * PS7 UART (Zynq) is not initialized by this application, since
 * bootrom/bsp configures it to baud rate 115200
 *
 * ------------------------------------------------
 * | UART TYPE   BAUD RATE                        |
 * ------------------------------------------------
 *   uartns550   9600
 *   uartlite    Configurable only in HW design
 *   ps7_uart    115200 (configured by bootrom/bsp)
 */

#include <stdio.h>
#include "platform.h"
#include "xil_printf.h"
#include "xparameters.h"
#include "xil_io.h"
#include "sleep.h"
#include "xiltimer.h"   /* XTime, XTime_GetTime(), COUNTS_PER_SECOND */

#define BRAM_WORDS     16U
#define ADDRESS_MASK   0xFU

#define SAMPLE_RATE_HZ 100U   /* IMU ODR is ~104 Hz, so 100 Hz gets fresh data each sample */

int main(void)
{
    volatile u32 * const bram = (volatile u32 *)XPAR_AXI_BRAM_CTRL_0_BASEADDR;
    const XTime period = (XTime)(COUNTS_PER_SECOND / SAMPLE_RATE_HZ);
    XTime next, now;
    u32 n = 0;

    init_platform();

    /* The Zynq global timer (used by XTime_GetTime) is only started by the
     * first sleep()/usleep() call in xiltimer - without this it stays at 0. */
    usleep(1);

    XTime_GetTime(&next);

    while (1) {
        /* Output line: n Gx Gy Gz Ax Ay Az
         *   n     = sample counter (detect dropped/duplicated lines on the PC)
         *   (s16) = IMU values are 16-bit two's complement; cast so negatives print correctly
         * gyro  = value * 8.75f / 1000.0f deg/s              (LSM6DSO32, +-250 dps)
         * accel = value * 0.122f / 1000.0f * 9.80665f m/s^2  (LSM6DSO32, +-4 g)
         */
        xil_printf("%d %d %d %d %d %d %d\r\n", (int)n++,
                   (s16)bram[0], (s16)bram[1], (s16)bram[2],
                   (s16)bram[3], (s16)bram[4], (s16)bram[5]);

        /* Fixed-rate schedule: wait until the next absolute tick, so print time
         * doesn't add up and the sample rate stays at exactly SAMPLE_RATE_HZ. */
        next += period;
        do {
            XTime_GetTime(&now);
        } while (now < next);
    }

    cleanup_platform();
    return 0;
}

