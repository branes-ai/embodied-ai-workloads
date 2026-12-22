---
sidebar:
  label: "Energy"
  group: "Pipeline: ISR drone"
---
# Pipeline: ISR drone: energy

An intelligence, surveillance and reconnaissance (ISR) quadrotor's autonomy pipeline, stage by stage at its loop rates. Its endurance depends on the compute power: on a 2 kg airframe at about 300 W of flight power, going from 10 W to 40 W of compute costs flight time ([mission-capability](https://github.com/branes-ai/mission-capability)'s energy and endurance model). This view shows which stage takes the time and the power, and where each stage runs best (issue [#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).

Each stage on its run of least energy per update, per placement, among the runs with a power reading, a p50 and a p99 (its deadline is checked). How the view is composed, and the stages not measured yet: [Pipeline: ISR drone](README.md).

<style>.eaw-chart{--c1:#257de0;--c2:#f47230;--c3:#00b894;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--surface:#ffffff;max-width:100%;height:auto;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}:root[data-theme='dark'] .eaw-chart{--c1:#338ced;--c2:#e76624;--c3:#00a888;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--surface:#191919}.eaw-chart .s1{fill:var(--c1)}.eaw-chart .s2{fill:var(--c2)}.eaw-chart .s3{fill:var(--c3)}.eaw-chart .grid{stroke:var(--grid);stroke-width:1}.eaw-chart .axis{stroke:var(--axis);stroke-width:1}.eaw-chart text{fill:var(--ink2);font-size:11px}.eaw-chart text.title{fill:var(--ink);font-size:13px;font-weight:600}.eaw-chart text.machine{fill:var(--ink);font-weight:600}.eaw-chart .bar:hover{opacity:.8}.eaw-chart{--c4:#f2a600}:root[data-theme='dark'] .eaw-chart{--c4:#d28e05}.eaw-chart .s4{fill:var(--c4)}.eaw-chart .s5{fill:var(--ink2)}.eaw-chart .l5{stroke:var(--ink2);stroke-dasharray:6 3}.eaw-chart .l1{stroke:var(--c1)}.eaw-chart .l2{stroke:var(--c2)}.eaw-chart .l3{stroke:var(--c3)}.eaw-chart .l4{stroke:var(--c4)}.eaw-chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.eaw-chart .dot{stroke:var(--surface);stroke-width:2}.eaw-chart .budget{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}.eaw-chart text.panel{fill:var(--ink);font-weight:600}.eaw-chart .lead{stroke:var(--axis);stroke-width:1}.eaw-chart text.total{fill:var(--ink);font-weight:600}.eaw-chart text.seg{fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}.eaw-chart .xu{stroke-dasharray:6 3}.eaw-chart .xe{stroke-dasharray:2 3}.eaw-chart .key{stroke-width:2.5;fill:none}.eaw-chart .nominal{stroke:var(--ink2);stroke-width:1;stroke-dasharray:3 3}.eaw-chart{--t1:#2376d3;--t2:#be5925;--t3:#00866c}:root[data-theme='dark'] .eaw-chart{--t1:var(--c1);--t2:var(--c2);--t3:var(--c3)}.eaw-chart .t1{fill:var(--t1)}.eaw-chart .t2{fill:var(--t2)}.eaw-chart .t3{fill:var(--t3)}.eaw-chart .axt{font-weight:600}</style>

## Power at the mission rate

Each stage's energy per update above idle times its rate, stacked: the compute power the pipeline adds to the flight power. A row is marked not reachable where its runs cannot keep the rates: a stage past its deadline, or the stages needing more than 1000 ms a second of one executor; the [summary](README.md) says which. Compare rows of one machine freely; across machines, a `board` reading carries more than a `package` one.

<div class="eaw-figure"><svg class="eaw-chart" role="img" viewBox="0 0 680 424" width="680" xmlns="http://www.w3.org/2000/svg" aria-label="Pipeline: ISR drone: power at the mission rates, above idle"><text class="title" x="0" y="16">Pipeline: ISR drone: power at the mission rates, above idle</text><rect class="s1" x="0.0" y="28" width="10" height="10" rx="2"/><text x="14.0" y="37">IMU (200 Hz)</text><rect class="s2" x="106.4" y="28" width="10" height="10" rx="2"/><text x="120.4" y="37">VIO (20 Hz)</text><rect class="s3" x="206.6" y="28" width="10" height="10" rx="2"/><text x="220.6" y="37">Track (20 Hz)</text><rect class="s4" x="319.2" y="28" width="10" height="10" rx="2"/><text x="333.2" y="37">Control (100 Hz)</text><line class="grid" x1="176.0" x2="176.0" y1="50" y2="390.0"/><text x="176.0" y="404.0" text-anchor="middle">0</text><line class="grid" x1="262.8" x2="262.8" y1="50" y2="390.0"/><text x="262.8" y="404.0" text-anchor="middle">2.5</text><line class="grid" x1="349.6" x2="349.6" y1="50" y2="390.0"/><text x="349.6" y="404.0" text-anchor="middle">5</text><line class="grid" x1="436.4" x2="436.4" y1="50" y2="390.0"/><text x="436.4" y="404.0" text-anchor="middle">7.5</text><line class="grid" x1="523.2" x2="523.2" y1="50" y2="390.0"/><text x="523.2" y="404.0" text-anchor="middle">10</text><line class="grid" x1="610.0" x2="610.0" y1="50" y2="390.0"/><text x="610.0" y="404.0" text-anchor="middle">12.5</text><line class="axis" x1="176.0" x2="610.0" y1="390.0" y2="390.0"/><text x="393.0" y="419.0" text-anchor="middle">power above idle, W</text><text class="machine" x="0" y="69.0">Jetson Orin Nano (module)</text><text x="0" y="86.0">CPU</text><rect class="bar s1" x="176.0" y="78.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0258 W</title></rect><rect class="bar s2" x="176.9" y="78.0" width="1.4" height="8"><title>CPU: VIO (20 Hz), 0.0982 W</title></rect><rect class="bar s3" x="180.3" y="78.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00103 W</title></rect><path class="bar s4" d="M180.3 78.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.00537 W</title></path><text class="total" x="186.5" y="86.0">0.13 W</text><text x="0" y="104.0">device</text><rect class="bar s1" x="176.0" y="96.0" width="19.4" height="8"><title>device: IMU (200 Hz), 0.615 W</title></rect><rect class="bar s2" x="197.4" y="96.0" width="9.0" height="8"><title>device: VIO (20 Hz), 0.316 W</title></rect><rect class="bar s3" x="208.3" y="96.0" width="3.6" height="8"><title>device: Track (20 Hz), 0.161 W</title></rect><path class="bar s4" d="M213.9 96.0h3.1a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-3.1z"><title>device: Control (100 Hz), 0.205 W</title></path><text class="total" x="227.0" y="104.0">1.3 W not reachable</text><text class="machine" x="0" y="139.0">Jetson Orin Nano (fixed clocks) (module)</text><text x="0" y="156.0">CPU</text><rect class="bar s1" x="176.0" y="148.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0245 W</title></rect><rect class="bar s2" x="176.9" y="148.0" width="1.3" height="8"><title>CPU: VIO (20 Hz), 0.0938 W</title></rect><rect class="bar s3" x="180.1" y="148.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00095 W</title></rect><path class="bar s4" d="M180.1 148.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.0046 W</title></path><text class="total" x="186.3" y="156.0">0.124 W</text><text x="0" y="174.0">device</text><rect class="bar s1" x="176.0" y="166.0" width="13.9" height="8"><title>device: IMU (200 Hz), 0.458 W</title></rect><rect class="bar s2" x="191.9" y="166.0" width="11.4" height="8"><title>device: VIO (20 Hz), 0.387 W</title></rect><rect class="bar s3" x="205.3" y="166.0" width="2.8" height="8"><title>device: Track (20 Hz), 0.137 W</title></rect><path class="bar s4" d="M210.1 166.0h2.3a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-2.3z"><title>device: Control (100 Hz), 0.182 W</title></path><text class="total" x="222.4" y="174.0">1.16 W not reachable</text><text class="machine" x="0" y="209.0">Mac mini M2 (package)</text><text x="0" y="226.0">CPU</text><rect class="bar s1" x="176.0" y="218.0" width="1.4" height="8"><title>CPU: IMU (200 Hz), 0.0987 W</title></rect><rect class="bar s2" x="179.4" y="218.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 0.0761 W</title></rect><rect class="bar s3" x="182.1" y="218.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00242 W</title></rect><path class="bar s4" d="M182.2 218.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.0135 W</title></path><text class="total" x="188.6" y="226.0">0.191 W</text><text x="0" y="244.0">device</text><rect class="bar s1" x="176.0" y="236.0" width="132.8" height="8"><title>device: IMU (200 Hz), 3.88 W</title></rect><rect class="bar s2" x="310.8" y="236.0" width="82.7" height="8"><title>device: VIO (20 Hz), 2.44 W</title></rect><rect class="bar s3" x="395.5" y="236.0" width="52.2" height="8"><title>device: Track (20 Hz), 1.56 W</title></rect><path class="bar s4" d="M449.6 236.0h59.1a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-59.1z"><title>device: Control (100 Hz), 1.82 W</title></path><text class="total" x="518.7" y="244.0">9.7 W not reachable</text><text class="machine" x="0" y="279.0">Ventuno Q (board)</text><text x="0" y="296.0">CPU</text><rect class="bar s1" x="176.0" y="288.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0498 W</title></rect><rect class="bar s2" x="177.7" y="288.0" width="5.5" height="8"><title>CPU: VIO (20 Hz), 0.217 W</title></rect><rect class="bar s3" x="185.3" y="288.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00154 W</title></rect><path class="bar s4" d="M185.3 288.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.00796 W</title></path><text class="total" x="191.6" y="296.0">0.277 W</text><text x="0" y="314.0">device</text><rect class="bar s1" x="176.0" y="306.0" width="33.9" height="8"><title>device: IMU (200 Hz), 1.03 W</title></rect><rect class="bar s2" x="211.9" y="306.0" width="18.0" height="8"><title>device: VIO (20 Hz), 0.575 W</title></rect><rect class="bar s3" x="231.8" y="306.0" width="52.7" height="8"><title>device: Track (20 Hz), 1.58 W</title></rect><path class="bar s4" d="M286.5 306.0h29.9a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-29.9z"><title>device: Control (100 Hz), 0.976 W</title></path><text class="total" x="326.4" y="314.0">4.16 W not reachable</text><text class="machine" x="0" y="349.0">i7-12700K (package)</text><text x="0" y="366.0">CPU</text><rect class="bar s1" x="176.0" y="358.0" width="13.1" height="8"><title>CPU: IMU (200 Hz), 0.434 W</title></rect><rect class="bar s2" x="191.1" y="358.0" width="22.7" height="8"><title>CPU: VIO (20 Hz), 0.712 W</title></rect><rect class="bar s3" x="215.8" y="358.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.0129 W</title></rect><path class="bar s4" d="M216.2 358.0h0.0a2.3 2.3 0 0 1 2.3 2.3v3.3a2.3 2.3 0 0 1 -2.3 2.3h-0.0z"><title>CPU: Control (100 Hz), 0.0675 W</title></path><text class="total" x="224.6" y="366.0">1.23 W</text></svg></div>

## Energy per stage

### Jetson Orin Nano

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×6 · host, f32 | 0.129 mJ | 200 Hz | 0.0258 W |
| CPU | VIO | cpu simd · host, f64, schur | 4.91 mJ | 20 Hz | 0.0982 W |
| CPU | Track | cpu generic · host, f32, stacked | 0.0516 mJ | 20 Hz | 0.00103 W |
| CPU | Control | cpu openblas ×6 · host, f32, riccati | 0.0537 mJ | 100 Hz | 0.00537 W |
| device | IMU | cuda · device, f64 | 3.08 mJ | 200 Hz | 0.615 W |
| device | VIO | cuda · device, f64, schur | 15.8 mJ | 20 Hz | 0.316 W |
| device | Track | cuda · device, f32, stacked | 8.07 mJ | 20 Hz | 0.161 W |
| device | Control | cuda · device, f32, condensed | 2.05 mJ | 100 Hz | 0.205 W |

### Jetson Orin Nano (fixed clocks)

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×6 · host, f32 | 0.122 mJ | 200 Hz | 0.0245 W |
| CPU | VIO | cpu simd · host, f64, schur | 4.69 mJ | 20 Hz | 0.0938 W |
| CPU | Track | cpu generic · host, f32, stacked | 0.0475 mJ | 20 Hz | 0.00095 W |
| CPU | Control | cpu generic · host, f32, riccati | 0.046 mJ | 100 Hz | 0.0046 W |
| device | IMU | cuda · device, f32 | 2.29 mJ | 200 Hz | 0.458 W |
| device | VIO | cuda · device, f64, schur | 19.3 mJ | 20 Hz | 0.387 W |
| device | Track | cuda · device, f32, stacked | 6.85 mJ | 20 Hz | 0.137 W |
| device | Control | cuda · device, f32, condensed | 1.82 mJ | 100 Hz | 0.182 W |

### Mac mini M2

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu Accelerate · host, f32 | 0.494 mJ | 200 Hz | 0.0987 W |
| CPU | VIO | cpu Accelerate · host, f64, schur | 3.8 mJ | 20 Hz | 0.0761 W |
| CPU | Track | cpu Accelerate · host, f32, stacked | 0.121 mJ | 20 Hz | 0.00242 W |
| CPU | Control | cpu Accelerate · host, f32, riccati | 0.135 mJ | 100 Hz | 0.0135 W |
| device | IMU | metal · shared, f32 | 19.4 mJ | 200 Hz | 3.88 W |
| device | VIO | metal · shared, f32, qr | 122 mJ | 20 Hz | 2.44 W |
| device | Track | metal · shared, f32, stacked | 78 mJ | 20 Hz | 1.56 W |
| device | Control | metal · shared, f32, condensed | 18.2 mJ | 100 Hz | 1.82 W |

### Ventuno Q

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×8 · host, f32 | 0.249 mJ | 200 Hz | 0.0498 W |
| CPU | VIO | cpu simd · host, f64, schur | 10.9 mJ | 20 Hz | 0.217 W |
| CPU | Track | cpu generic · host, f32, loop | 0.0768 mJ | 20 Hz | 0.00154 W |
| CPU | Control | cpu openblas ×8 · host, f32, riccati | 0.0796 mJ | 100 Hz | 0.00796 W |
| device | IMU | vulkan · device, f32 | 5.16 mJ | 200 Hz | 1.03 W |
| device | VIO | vulkan · shared, f32, qr | 28.8 mJ | 20 Hz | 0.575 W |
| device | Track | vulkan · device, f32, stacked | 78.8 mJ | 20 Hz | 1.58 W |
| device | Control | vulkan · shared, f32, condensed | 9.76 mJ | 100 Hz | 0.976 W |

### i7-12700K

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×12 · host, f32 | 2.17 mJ | 200 Hz | 0.434 W |
| CPU | VIO | cpu simd · host, f64, schur | 35.6 mJ | 20 Hz | 0.712 W |
| CPU | Track | cpu openblas ×12 · host, f64, stacked | 0.645 mJ | 20 Hz | 0.0129 W |
| CPU | Control | cpu openblas ×12 · host, f32, riccati | 0.675 mJ | 100 Hz | 0.0675 W |

No power monitor was read on IQ-8275 EVK, so it has no power here.

Ventuno Q MCU has no power here: the board's only power monitor, the INA232 on its supply input, cannot resolve the microcontroller's draw (on a 20 s gemm the board read 8.52 W, against 8.66 W idle), so its results carry no power.

<!-- generated by scripts/results_page.py from results/: edit the script, not this page -->
