/* Stands in for libhackrf: a board that sends at the real pace, every sample the number of MHz it was
 * tuned to when it was heard. Like the real one it hands over
 * 256 KB at a time, through a buffer of its own. At 13 MHz somebody pulls the plug,
 * at 14 MHz the computer is busy for 0.3 s, at 16 MHz the stream breaks off.
 * At 18 MHz it hears a line, but its oscillator shakes until it was tuned there 20 times. */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define WHOLE 262144
#define PACKET 16384
#define BOARD 2                 /* packets in the board's own buffer */

typedef struct { void *device; uint8_t *buffer; int length, valid; void *rx_ctx, *tx_ctx; } transfer;
typedef int (*callback)(transfer *);

static struct {
    double rate;
    volatile uint64_t freq;
    volatile int running, gone;
    int lna, vga, amp, power, opened, started, looks, started_mhz, tries;
    unsigned dice;
    pthread_t thread;
    callback call;
    void *ctx;
} board;

static void *send(void *none) {
    static uint8_t buffer[WHOLE], waiting[BOARD][PACKET];
    struct timespec next;
    long n = 0;
    clock_gettime(CLOCK_MONOTONIC, &next);
    while (board.running) {
        uint8_t *packet = waiting[n % BOARD], *to = buffer + n % (WHOLE / PACKET) * PACKET;
        memcpy(to, packet, PACKET);
        memset(packet, (int)(board.freq / 1000000) % 256 - 128, PACKET);
        if (board.freq == 18000000)
            for (int i = 0; i < PACKET; i++) {
                int line = board.tries < 20 ? 0 : (n * PACKET + i) / 2 % 10 < 5 ? 20 : -20;
                packet[i] = (int8_t)(line + rand_r(&board.dice) % 41 - 20);
            }
        next.tv_nsec += (long)(PACKET / 2 / board.rate * 1e9);
        while (next.tv_nsec >= 1000000000) { next.tv_nsec -= 1000000000; next.tv_sec++; }
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        if (board.freq == 14000000) { usleep(300000); board.freq = 15000000; clock_gettime(CLOCK_MONOTONIC, &next); }
        if (board.freq == 16000000) { board.freq = 17000000; board.running = 0; break; }
        if (board.freq == 13000000) { board.gone = 1; board.running = 0; break; }
        if (++n % (WHOLE / PACKET) == 0) {
            transfer t = {&board, buffer, WHOLE, WHOLE, board.ctx, NULL};
            board.call(&t);
        }
    }
    return NULL;
}

static int ok(void) { return board.gone ? -1000 : 0; }

int hackrf_init(void) { return 0; }
int hackrf_exit(void) { return 0; }
int hackrf_open(void **d) { *d = &board; board.opened++; return ok(); }
int hackrf_is_streaming(void *d) { return board.running ? 1 : -1003; }
int hackrf_set_freq(void *d, uint64_t hz) { board.tries += hz == 18000000; board.freq = hz; return ok(); }
int hackrf_set_sample_rate(void *d, double rate) { board.rate = rate; return ok(); }
int hackrf_set_lna_gain(void *d, uint32_t db) { board.lna = db; return ok(); }
int hackrf_set_vga_gain(void *d, uint32_t db) { board.vga = db; return ok(); }
int hackrf_set_amp_enable(void *d, uint8_t on) { board.amp = on; return ok(); }
int hackrf_set_antenna_enable(void *d, uint8_t on) { board.power = on; return ok(); }
/* as on a computer whose USB is a little late: three times a second, above 16 MS/s */
int hackrf_get_m0_state(void *d, uint32_t *state) {
    memset(state, 0, 40);
    state[4] = board.rate > 16e6 ? board.looks++ : 0;
    return ok();
}
int hackrf_start_rx(void *d, callback call, void *ctx) {
    board.call = call; board.ctx = ctx; board.running = 1; board.started++;
    board.started_mhz = board.freq / 1000000;
    return pthread_create(&board.thread, NULL, send, NULL);
}
int hackrf_stop_rx(void *d) {
    if (board.started) { board.running = 0; if (board.thread) pthread_join(board.thread, NULL); }
    board.thread = 0;
    return ok();
}
int hackrf_close(void *d) { board.opened--; return 0; }
/* for the tests */
int fake_state(int what) {
    int all[] = {board.lna, board.vga, board.amp, board.power, board.opened, board.started, board.started_mhz};
    return all[what];
}
void fake_plug_in(void) { memset(&board, 0, sizeof board); }
