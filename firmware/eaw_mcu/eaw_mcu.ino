// eaw_mcu: embodied-ai-workloads on the Arduino Ventuno Q's STM32H5F5 (issue 79).
//
// The sketch is only the glue: the router bridge, the Monitor, and the command
// loop. The kernels are in the .cpp files, which do not include Arduino.h (its
// F(x) macro collides with MTL5's names). The host (eaw_mcu_run.py) sends one
// command line per run through the router's monitor (127.0.0.1:7500 on the
// Linux side) and reads the run's markers and its result line back.
#include <Arduino.h>
#include <Arduino_RouterBridge.h>

#include "workloads.hpp"

namespace eaw_mcu {
void write(const char* s) { Monitor.print(s); }
}

static eaw_mcu::samples samples;   // 16 KB: static, not on the 32 KB system heap
static char line[128];
static unsigned used = 0;
static bool overflowed = false;   // the line outgrew the buffer: refuse it whole

void setup() {
  Bridge.begin();
  Monitor.begin();
  eaw_mcu::start_cycle_counter();
}

void loop() {
  while (Monitor.available()) {
    const int c = Monitor.read();
    if (c < 0) break;
    if (c == '\n' || c == '\r') {
      if (overflowed) {
        eaw_mcu::write("eaw_mcu error command longer than 127 characters\n");
        overflowed = false;
        used = 0;
        continue;
      }
      if (used == 0) continue;
      line[used] = '\0';
      used = 0;
      if (strcmp(line, "hello") == 0)
        eaw_mcu::writef("eaw_mcu ready clock_hz=%lu\n", (unsigned long)eaw_mcu::clock_hz());
      else
        eaw_mcu::command(line, samples);
    } else if (used + 1 < sizeof line) {
      line[used++] = static_cast<char>(c);
    } else {
      overflowed = true;
    }
  }
  delay(1);
}
