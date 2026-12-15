---
sidebar:
  label: "Energy"
  group: "Pipeline: ISR drone"
---
# Pipeline: ISR drone: energy

An intelligence, surveillance and reconnaissance (ISR) quadrotor's autonomy pipeline, stage by stage at its loop rates. Its endurance depends on the compute power: on a 2 kg airframe at about 300 W of flight power, going from 10 W to 40 W of compute costs flight time ([mission-capability](https://github.com/branes-ai/mission-capability)'s energy and endurance model). This view shows which stage takes the time and the power, and where each stage runs best (issue [#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).

Each stage on its run of least energy per update, per placement, among the runs with a power reading, a p50 and a p99 (its deadline is checked). How the view is composed, and the stages not measured yet: [Pipeline: ISR drone](README.md).

<style>.eaw-chart{--c1:#257de0;--c2:#f47230;--c3:#00b894;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--surface:#ffffff;max-width:100%;height:auto;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}:root[data-theme='dark'] .eaw-chart{--c1:#338ced;--c2:#e76624;--c3:#00a888;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--surface:#191919}.eaw-chart .s1{fill:var(--c1)}.eaw-chart .s2{fill:var(--c2)}.eaw-chart .s3{fill:var(--c3)}.eaw-chart .grid{stroke:var(--grid);stroke-width:1}.eaw-chart .axis{stroke:var(--axis);stroke-width:1}.eaw-chart text{fill:var(--ink2);font-size:11px}.eaw-chart text.title{fill:var(--ink);font-size:13px;font-weight:600}.eaw-chart text.machine{fill:var(--ink);font-weight:600}.eaw-chart .bar:hover{opacity:.8}.eaw-chart{--c4:#f2a600}:root[data-theme='dark'] .eaw-chart{--c4:#d28e05}.eaw-chart .s4{fill:var(--c4)}.eaw-chart .l1{stroke:var(--c1)}.eaw-chart .l2{stroke:var(--c2)}.eaw-chart .l3{stroke:var(--c3)}.eaw-chart .l4{stroke:var(--c4)}.eaw-chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.eaw-chart .dot{stroke:var(--surface);stroke-width:2}.eaw-chart .budget{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}.eaw-chart text.panel{fill:var(--ink);font-weight:600}.eaw-chart .lead{stroke:var(--axis);stroke-width:1}.eaw-chart text.total{fill:var(--ink);font-weight:600}.eaw-chart text.seg{fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}.eaw-chart .xu{stroke-dasharray:6 3}.eaw-chart .xe{stroke-dasharray:2 3}.eaw-chart .key{stroke-width:2.5;fill:none}.eaw-chart .nominal{stroke:var(--ink2);stroke-width:1;stroke-dasharray:3 3}.eaw-chart{--t1:#2376d3;--t2:#be5925;--t3:#00866c}:root[data-theme='dark'] .eaw-chart{--t1:var(--c1);--t2:var(--c2);--t3:var(--c3)}.eaw-chart .t1{fill:var(--t1)}.eaw-chart .t2{fill:var(--t2)}.eaw-chart .t3{fill:var(--t3)}.eaw-chart .axt{font-weight:600}</style>

## Power at the mission rate

Each stage's energy per update above idle times its rate, stacked: the compute power the pipeline adds to the flight power. A row is marked not reachable where its runs cannot keep the rates: a stage past its deadline, or the stages needing more than 1000 ms a second of one executor; the [summary](README.md) says which. Compare rows of one machine freely; across machines, a `board` reading carries more than a `package` one.

<svg class="eaw-chart" role="img" viewBox="0 0 680 354" width="680" xmlns="http://www.w3.org/2000/svg" aria-label="Pipeline: ISR drone: power at the mission rates, above idle"><text class="title" x="0" y="16">Pipeline: ISR drone: power at the mission rates, above idle</text><rect class="s1" x="0.0" y="28" width="10" height="10" rx="2"/><text x="14.0" y="37">IMU (200 Hz)</text><rect class="s2" x="106.4" y="28" width="10" height="10" rx="2"/><text x="120.4" y="37">VIO (20 Hz)</text><line class="grid" x1="176.0" x2="176.0" y1="50" y2="320.0"/><text x="176.0" y="334.0" text-anchor="middle">0</text><line class="grid" x1="284.5" x2="284.5" y1="50" y2="320.0"/><text x="284.5" y="334.0" text-anchor="middle">2</text><line class="grid" x1="393.0" x2="393.0" y1="50" y2="320.0"/><text x="393.0" y="334.0" text-anchor="middle">4</text><line class="grid" x1="501.5" x2="501.5" y1="50" y2="320.0"/><text x="501.5" y="334.0" text-anchor="middle">6</text><line class="grid" x1="610.0" x2="610.0" y1="50" y2="320.0"/><text x="610.0" y="334.0" text-anchor="middle">8</text><line class="axis" x1="176.0" x2="610.0" y1="320.0" y2="320.0"/><text x="393.0" y="349.0" text-anchor="middle">power above idle, W</text><text class="machine" x="0" y="69.0">Jetson Orin Nano (module)</text><text x="0" y="86.0">CPU</text><rect class="bar s1" x="176.0" y="78.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.027 W</title></rect><path class="bar s2" d="M177.5 78.0h1.5a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-1.5z"><title>CPU: VIO (20 Hz), 0.101 W</title></path><text class="total" x="188.9" y="86.0">0.128 W</text><text x="0" y="104.0">device</text><rect class="bar s1" x="176.0" y="96.0" width="32.0" height="8"><title>device: IMU (200 Hz), 0.626 W</title></rect><path class="bar s2" d="M210.0 96.0h15.1a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-15.1z"><title>device: VIO (20 Hz), 0.351 W</title></path><text class="total" x="235.0" y="104.0">0.978 W not reachable</text><text class="machine" x="0" y="139.0">Mac mini M2 (package)</text><text x="0" y="156.0">CPU</text><rect class="bar s1" x="176.0" y="148.0" width="3.4" height="8"><title>CPU: IMU (200 Hz), 0.0987 W</title></rect><path class="bar s2" d="M181.4 148.0h0.1a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-0.1z"><title>CPU: VIO (20 Hz), 0.0761 W</title></path><text class="total" x="191.5" y="156.0">0.175 W</text><text x="0" y="174.0">device</text><rect class="bar s1" x="176.0" y="166.0" width="208.6" height="8"><title>device: IMU (200 Hz), 3.88 W</title></rect><path class="bar s2" d="M386.6 166.0h128.3a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-128.3z"><title>device: VIO (20 Hz), 2.44 W</title></path><text class="total" x="524.9" y="174.0">6.32 W not reachable</text><text class="machine" x="0" y="209.0">Ventuno Q (board)</text><text x="0" y="226.0">CPU</text><rect class="bar s1" x="176.0" y="218.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0498 W</title></rect><path class="bar s2" d="M178.7 218.0h7.8a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-7.8z"><title>CPU: VIO (20 Hz), 0.217 W</title></path><text class="total" x="196.5" y="226.0">0.267 W</text><text x="0" y="244.0">device</text><rect class="bar s1" x="176.0" y="236.0" width="54.0" height="8"><title>device: IMU (200 Hz), 1.03 W</title></rect><path class="bar s2" d="M232.0 236.0h27.2a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-27.2z"><title>device: VIO (20 Hz), 0.575 W</title></path><text class="total" x="269.2" y="244.0">1.61 W not reachable</text><text class="machine" x="0" y="279.0">i7-12700K (package)</text><text x="0" y="296.0">CPU</text><rect class="bar s1" x="176.0" y="288.0" width="21.5" height="8"><title>CPU: IMU (200 Hz), 0.434 W</title></rect><path class="bar s2" d="M199.5 288.0h34.6a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-34.6z"><title>CPU: VIO (20 Hz), 0.712 W</title></path><text class="total" x="244.2" y="296.0">1.15 W</text></svg>

## Energy per stage

### Jetson Orin Nano

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×6 · host, f32 | 0.135 mJ | 200 Hz | 0.027 W |
| CPU | VIO | cpu simd · host, f64, schur | 5.05 mJ | 20 Hz | 0.101 W |
| device | IMU | cuda · device, f64 | 3.13 mJ | 200 Hz | 0.626 W |
| device | VIO | cuda · device, f64, schur | 17.6 mJ | 20 Hz | 0.351 W |

### Mac mini M2

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu Accelerate · host, f32 | 0.494 mJ | 200 Hz | 0.0987 W |
| CPU | VIO | cpu Accelerate · host, f64, schur | 3.8 mJ | 20 Hz | 0.0761 W |
| device | IMU | metal · shared, f32 | 19.4 mJ | 200 Hz | 3.88 W |
| device | VIO | metal · shared, f32, qr | 122 mJ | 20 Hz | 2.44 W |

### Ventuno Q

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×8 · host, f32 | 0.249 mJ | 200 Hz | 0.0498 W |
| CPU | VIO | cpu simd · host, f64, schur | 10.9 mJ | 20 Hz | 0.217 W |
| device | IMU | vulkan · device, f32 | 5.16 mJ | 200 Hz | 1.03 W |
| device | VIO | vulkan · shared, f32, qr | 28.8 mJ | 20 Hz | 0.575 W |

### i7-12700K

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×12 · host, f32 | 2.17 mJ | 200 Hz | 0.434 W |
| CPU | VIO | cpu simd · host, f64, schur | 35.6 mJ | 20 Hz | 0.712 W |

No power monitor was read on IQ-8275 EVK, so it has no power here.

<!-- generated by scripts/results_page.py from results/: edit the script, not this page -->
