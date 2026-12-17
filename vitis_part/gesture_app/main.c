/* ============================================================================
 * gesture_app/main.c - bare-metal application of the gesture recogniser (MiniProject)
 *
 * PL (block design gesture_<filter>, vivado_part/scripts/build_gesture.tcl):
 *   IMU --SPI--> CTRL --> new_data_gate --> LH_combine --> FIR/IIR (or raw)
 *       --> BRAM_IMU_con2: capture button -> 4 s window, 416 frames x 6 axes
 *       --> GPIO bit 0 = frame_complete
 *   cnn1d_0, snn1d_0: HLS accelerators (AXI-Lite control, m_axi reads DDR)
 *
 * ARM (this file), for every captured window:
 *   1. copies frames 104..415 (3 s after the 1 s still lead-in) BRAM -> DDR
 *   2. runs the CNN, then the SNN (sequentially, same input), timing each
 *   3. prints one result line per model over UART (115200 8N1):
 *        P seq=<n> src=live filter=<F> model=CNN pred=<k> name=<class> t_ms=<ms since boot>
 *          lat_us=<accelerator> copy_us=<BRAM->DDR+flush> logits=<5 x value*256>
 *        P ... model=SNN ... spikes=<input>,<hidden1>,<hidden2>
 * PC commands (one byte, see py_code/gesture_client.py):
 *   'd'  toggle dumping of the whole 416-frame window ("W k gx gy gz ax ay az" lines)
 *   'r'  replay: followed by 312 x 6 int16 little-endian = one window; the window is
 *        run through both accelerators and answered with src=replay result lines
 *   'p'  ping -> "# pong"
 * Lines starting with '#' are comments for the PC.
 * ==========================================================================*/
#include <stdint.h>
#include "xparameters.h"
#include "xil_io.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xuartps_hw.h"

#if defined(__has_include)
#if __has_include("gesture_cfg.h")
#include "gesture_cfg.h"           /* written by build_app.py: #define FILTER_NAME "IIR" */
#endif
#endif
#ifndef FILTER_NAME
#define FILTER_NAME "IIR"          /* set to "RAW" / "FIR" to match the bitstream */
#endif

/* ------------------------------------------------------------ addresses */
#define BRAM_BASE   XPAR_AXI_BRAM_CTRL_0_BASEADDR
#define GPIO_DATA   (XPAR_AXI_GPIO_0_BASEADDR + 0x0)

#if defined(XPAR_CNN1D_0_S_AXI_CONTROL_BASEADDR)
#define CNN_BASE XPAR_CNN1D_0_S_AXI_CONTROL_BASEADDR
#elif defined(XPAR_XCNN1D_0_BASEADDR)
#define CNN_BASE XPAR_XCNN1D_0_BASEADDR
#elif defined(XPAR_CNN1D_0_BASEADDR)
#define CNN_BASE XPAR_CNN1D_0_BASEADDR
#else
#error "CNN base address not found: search CNN1D in xparameters.h and set CNN_BASE"
#endif
#if defined(XPAR_SNN1D_0_S_AXI_CONTROL_BASEADDR)
#define SNN_BASE XPAR_SNN1D_0_S_AXI_CONTROL_BASEADDR
#elif defined(XPAR_XSNN1D_0_BASEADDR)
#define SNN_BASE XPAR_XSNN1D_0_BASEADDR
#elif defined(XPAR_SNN1D_0_BASEADDR)
#define SNN_BASE XPAR_SNN1D_0_BASEADDR
#else
#error "SNN base address not found: search SNN1D in xparameters.h and set SNN_BASE"
#endif
#define UART_BASE   STDIN_BASEADDRESS

/* register map from the HLS drivers (xcnn1d_hw.h / xsnn1d_hw.h) */
#define REG_CTRL    0x00
#define REG_WIN_LO  0x10
#define REG_WIN_HI  0x14
#define REG_PRED    0x1C
#define REG_LOGITS  0x30
#define REG_SPIKES  0x40            /* SNN only */
#define AP_START    0x1u
#define AP_DONE     0x2u

/* ------------------------------------------------------------ sizes */
#define AXES        6
#define TAKE_FRAMES 416             /* must match BRAM_IMU_con2 (MAX_ADDR + 1) / 6 */
#define WIN_START   104             /* 1 s lead-in */
#define WIN_FRAMES  312
#define WIN_WORDS   (WIN_FRAMES * AXES)
#define N_CLASSES   5
static const char *CLASS_NAMES[N_CLASSES] = {"circle", "square", "triangle", "stroke", "idle"};

static int16_t window[WIN_WORDS] __attribute__((aligned(64)));   /* DDR, read by the IPs */

/* ------------------------------------------------------------ timing
 * Cortex-A9 global timer (0xF8F00200), 64 bit at CPU_CLK / 2 (same as assignment 2). */
#define GT_CNT_LO 0xF8F00200u
#define GT_CNT_HI 0xF8F00204u
#define GT_CTRL   0xF8F00208u
#if defined(XPAR_CPU_CORE_CLOCK_FREQ_HZ)
#define CPU_HZ ((uint64_t)XPAR_CPU_CORE_CLOCK_FREQ_HZ)
#elif defined(XPAR_PS7_CORTEXA9_0_CPU_CLK_FREQ_HZ)
#define CPU_HZ ((uint64_t)XPAR_PS7_CORTEXA9_0_CPU_CLK_FREQ_HZ)
#else
#define CPU_HZ 650000000ULL
#endif
#define TIMER_HZ (CPU_HZ / 2u)

static uint64_t now_ticks(void)
{
    uint32_t hi, lo, hi2;
    do {
        hi = Xil_In32(GT_CNT_HI);
        lo = Xil_In32(GT_CNT_LO);
        hi2 = Xil_In32(GT_CNT_HI);
    } while (hi != hi2);
    return ((uint64_t)hi << 32) | lo;
}
static uint32_t ticks_us(uint64_t dt) { return (uint32_t)((dt * 1000000ULL) / TIMER_HZ); }

/* ------------------------------------------------------------ accelerators */
typedef struct {
    int pred;
    int16_t logits[N_CLASSES];
    uint32_t spikes[3];
    uint32_t lat_us;
} result_t;

static void run_ip(uint32_t base, int is_snn, result_t *r)
{
    Xil_Out32(base + REG_WIN_LO, (uint32_t)(UINTPTR)window);
    Xil_Out32(base + REG_WIN_HI, 0);
    uint64_t t0 = now_ticks();
    Xil_Out32(base + REG_CTRL, AP_START);
    while ((Xil_In32(base + REG_CTRL) & AP_DONE) == 0) { }
    uint64_t t1 = now_ticks();
    r->lat_us = ticks_us(t1 - t0);
    r->pred = (int)Xil_In32(base + REG_PRED);
    for (int k = 0; k < N_CLASSES; k += 2) {            /* two int16 logits per word */
        uint32_t w = Xil_In32(base + REG_LOGITS + 2 * k);
        r->logits[k] = (int16_t)(w & 0xFFFF);
        if (k + 1 < N_CLASSES) r->logits[k + 1] = (int16_t)(w >> 16);
    }
    for (int k = 0; k < 3; k++)
        r->spikes[k] = is_snn ? Xil_In32(base + REG_SPIKES + 4 * k) : 0;
}

static void print_result(uint32_t seq, const char *src, const char *model, const result_t *r,
                         uint32_t t_ms, uint32_t copy_us, int is_snn)
{
    int p = (r->pred >= 0 && r->pred < N_CLASSES) ? r->pred : 0;
    xil_printf("P seq=%u src=%s filter=%s model=%s pred=%d name=%s t_ms=%u lat_us=%u copy_us=%u logits=%d,%d,%d,%d,%d",
               (unsigned)seq, src, FILTER_NAME, model, r->pred, CLASS_NAMES[p], (unsigned)t_ms,
               (unsigned)r->lat_us, (unsigned)copy_us, r->logits[0], r->logits[1], r->logits[2],
               r->logits[3], r->logits[4]);
    if (is_snn)
        xil_printf(" spikes=%u,%u,%u", (unsigned)r->spikes[0], (unsigned)r->spikes[1], (unsigned)r->spikes[2]);
    xil_printf("\r\n");
}

static void classify(uint32_t seq, const char *src, uint32_t copy_us)
{
    result_t c, s;
    uint32_t t_ms = (uint32_t)(now_ticks() / (TIMER_HZ / 1000u));
    run_ip(CNN_BASE, 0, &c);
    run_ip(SNN_BASE, 1, &s);
    print_result(seq, src, "CNN", &c, t_ms, copy_us, 0);
    print_result(seq, src, "SNN", &s, t_ms, copy_us, 1);
}

/* ------------------------------------------------------------ UART input */
static int rx_ready(void) { return XUartPs_IsReceiveData(UART_BASE); }
static int rx_byte_timeout(uint32_t ms)
{
    uint64_t t0 = now_ticks(), lim = (uint64_t)ms * (TIMER_HZ / 1000u);
    while (!rx_ready())
        if (now_ticks() - t0 > lim) return -1;
    return (int)XUartPs_ReadReg(UART_BASE, XUARTPS_FIFO_OFFSET);
}

/* ------------------------------------------------------------ main */
int main(void)
{
    Xil_ICacheEnable();
    Xil_DCacheEnable();
    uint32_t c = Xil_In32(GT_CTRL);
    if ((c & 1u) == 0) Xil_Out32(GT_CTRL, c | 1u);

    volatile uint32_t *bram = (volatile uint32_t *)BRAM_BASE;
    uint32_t prev = Xil_In32(GPIO_DATA) & 1u;   /* do not re-process an old window */
    uint32_t seq = 0, replay_seq = 0;
    int dump = 0;

    xil_printf("\r\n# gesture app ready: filter=%s, CNN 0x%08x, SNN 0x%08x, press capture\r\n",
               FILTER_NAME, (unsigned)CNN_BASE, (unsigned)SNN_BASE);

    while (1) {
        /* ---- live: a capture window has just finished (GPIO 0 -> 1) */
        uint32_t now = Xil_In32(GPIO_DATA) & 1u;
        if (now && !prev) {
            seq++;
            uint64_t t0 = now_ticks();
            for (int i = 0; i < WIN_WORDS; i++)
                window[i] = (int16_t)bram[WIN_START * AXES + i];
            Xil_DCacheFlushRange((UINTPTR)window, sizeof(window));
            uint32_t copy_us = ticks_us(now_ticks() - t0);
            classify(seq, "live", copy_us);
            if (dump) {
                xil_printf("# WINDOW seq=%u frames=%d filter=%s\r\n", (unsigned)seq, TAKE_FRAMES, FILTER_NAME);
                for (int k = 0; k < TAKE_FRAMES; k++) {
                    volatile uint32_t *f = &bram[k * AXES];
                    xil_printf("W %d %d %d %d %d %d %d\r\n", k, (int16_t)f[0], (int16_t)f[1],
                               (int16_t)f[2], (int16_t)f[3], (int16_t)f[4], (int16_t)f[5]);
                }
                xil_printf("# END\r\n");
            }
        } else if (!now && prev) {
            xil_printf("# capturing...\r\n");
        }
        prev = now;

        /* ---- commands from the PC */
        if (rx_ready()) {
            int cmd = (int)XUartPs_ReadReg(UART_BASE, XUARTPS_FIFO_OFFSET);
            if (cmd == 'd') {
                dump = !dump;
                xil_printf("# dump %s\r\n", dump ? "on" : "off");
            } else if (cmd == 'p') {
                xil_printf("# pong\r\n");
            } else if (cmd == 'r') {
                int ok = 1;
                uint64_t t0 = now_ticks();
                for (int i = 0; i < WIN_WORDS && ok; i++) {
                    int lo = rx_byte_timeout(200), hi = (lo < 0) ? -1 : rx_byte_timeout(200);
                    if (hi < 0) ok = 0;
                    else window[i] = (int16_t)(lo | (hi << 8));
                }
                if (!ok) {
                    xil_printf("# replay error: timeout\r\n");
                    continue;
                }
                Xil_DCacheFlushRange((UINTPTR)window, sizeof(window));
                classify(++replay_seq, "replay", ticks_us(now_ticks() - t0));
            }
        }
    }
    return 0;
}
