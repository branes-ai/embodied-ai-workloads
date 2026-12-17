---
sidebar:
  label: "Latency"
  group: "Pipeline: ISR drone"
---
# Pipeline: ISR drone: latency

An intelligence, surveillance and reconnaissance (ISR) quadrotor's autonomy pipeline, stage by stage at its loop rates. Its endurance depends on the compute power: on a 2 kg airframe at about 300 W of flight power, going from 10 W to 40 W of compute costs flight time ([mission-capability](https://github.com/branes-ai/mission-capability)'s energy and endurance model). This view shows which stage takes the time and the power, and where each stage runs best (issue [#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).

Each stage on its run of least median latency, per placement. How the view is composed, and the stages not measured yet: [Pipeline: ISR drone](README.md).

<style>.eaw-chart{--c1:#257de0;--c2:#f47230;--c3:#00b894;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--surface:#ffffff;max-width:100%;height:auto;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}:root[data-theme='dark'] .eaw-chart{--c1:#338ced;--c2:#e76624;--c3:#00a888;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--surface:#191919}.eaw-chart .s1{fill:var(--c1)}.eaw-chart .s2{fill:var(--c2)}.eaw-chart .s3{fill:var(--c3)}.eaw-chart .grid{stroke:var(--grid);stroke-width:1}.eaw-chart .axis{stroke:var(--axis);stroke-width:1}.eaw-chart text{fill:var(--ink2);font-size:11px}.eaw-chart text.title{fill:var(--ink);font-size:13px;font-weight:600}.eaw-chart text.machine{fill:var(--ink);font-weight:600}.eaw-chart .bar:hover{opacity:.8}.eaw-chart{--c4:#f2a600}:root[data-theme='dark'] .eaw-chart{--c4:#d28e05}.eaw-chart .s4{fill:var(--c4)}.eaw-chart .l1{stroke:var(--c1)}.eaw-chart .l2{stroke:var(--c2)}.eaw-chart .l3{stroke:var(--c3)}.eaw-chart .l4{stroke:var(--c4)}.eaw-chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.eaw-chart .dot{stroke:var(--surface);stroke-width:2}.eaw-chart .budget{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}.eaw-chart text.panel{fill:var(--ink);font-weight:600}.eaw-chart .lead{stroke:var(--axis);stroke-width:1}.eaw-chart text.total{fill:var(--ink);font-weight:600}.eaw-chart text.seg{fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}.eaw-chart .xu{stroke-dasharray:6 3}.eaw-chart .xe{stroke-dasharray:2 3}.eaw-chart .key{stroke-width:2.5;fill:none}.eaw-chart .nominal{stroke:var(--ink2);stroke-width:1;stroke-dasharray:3 3}.eaw-chart{--t1:#2376d3;--t2:#be5925;--t3:#00866c}:root[data-theme='dark'] .eaw-chart{--t1:var(--c1);--t2:var(--c2);--t3:var(--c3)}.eaw-chart .t1{fill:var(--t1)}.eaw-chart .t2{fill:var(--t2)}.eaw-chart .t3{fill:var(--t3)}.eaw-chart .axt{font-weight:600}</style>

## Compute time per second

Each stage's mean latency times its rate, stacked: the time the stages keep their executor busy each second. Above 1000 ms they cannot keep up on one executor. A row that misses a deadline (p99 above the period) names the stage.

<div class="eaw-figure"><svg class="eaw-chart" role="img" viewBox="0 0 680 494" width="680" xmlns="http://www.w3.org/2000/svg" aria-label="Pipeline: ISR drone: compute time per second at the mission rates"><text class="title" x="0" y="16">Pipeline: ISR drone: compute time per second at the mission rates</text><rect class="s1" x="0.0" y="28" width="10" height="10" rx="2"/><text x="14.0" y="37">IMU (200 Hz)</text><rect class="s2" x="106.4" y="28" width="10" height="10" rx="2"/><text x="120.4" y="37">VIO (20 Hz)</text><rect class="s3" x="206.6" y="28" width="10" height="10" rx="2"/><text x="220.6" y="37">Track (20 Hz)</text><line class="grid" x1="176.0" x2="176.0" y1="50" y2="460.0"/><text x="176.0" y="474.0" text-anchor="middle">0</text><line class="grid" x1="284.5" x2="284.5" y1="50" y2="460.0"/><text x="284.5" y="474.0" text-anchor="middle">5000</text><line class="grid" x1="393.0" x2="393.0" y1="50" y2="460.0"/><text x="393.0" y="474.0" text-anchor="middle">10000</text><line class="grid" x1="501.5" x2="501.5" y1="50" y2="460.0"/><text x="501.5" y="474.0" text-anchor="middle">15000</text><line class="grid" x1="610.0" x2="610.0" y1="50" y2="460.0"/><text x="610.0" y="474.0" text-anchor="middle">20000</text><line class="axis" x1="176.0" x2="610.0" y1="460.0" y2="460.0"/><text x="393.0" y="489.0" text-anchor="middle">compute time per second of flight, ms</text><text class="machine" x="0" y="69.0">IQ-8275 EVK</text><text x="0" y="86.0">CPU</text><rect class="bar s1" x="176.0" y="78.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 36.1 ms</title></rect><rect class="bar s2" x="176.8" y="78.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 79.3 ms</title></rect><path class="bar s3" d="M178.5 78.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Track (20 Hz), 0.957 ms</title></path><text class="total" x="184.5" y="86.0">116 ms</text><text x="0" y="104.0">device</text><rect class="bar s1" x="176.0" y="96.0" width="161.5" height="8"><title>device: IMU (200 Hz), 7533 ms</title></rect><rect class="bar s2" x="339.5" y="96.0" width="18.5" height="8"><title>device: VIO (20 Hz), 946 ms</title></rect><path class="bar s3" d="M360.0 96.0h27.2a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-27.2z"><title>device: Track (20 Hz), 1439 ms</title></path><text class="total" x="397.2" y="104.0">9919 ms misses: IMU, VIO, Track</text><text class="machine" x="0" y="139.0">Jetson Orin Nano</text><text x="0" y="156.0">CPU</text><rect class="bar s1" x="176.0" y="148.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 62.7 ms</title></rect><rect class="bar s2" x="177.4" y="148.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 62.8 ms</title></rect><path class="bar s3" d="M178.7 148.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Track (20 Hz), 1.65 ms</title></path><text class="total" x="184.8" y="156.0">127 ms</text><text x="0" y="174.0">device</text><rect class="bar s1" x="176.0" y="166.0" width="23.0" height="8"><title>device: IMU (200 Hz), 1150 ms</title></rect><rect class="bar s2" x="201.0" y="166.0" width="15.1" height="8"><title>device: VIO (20 Hz), 786 ms</title></rect><path class="bar s3" d="M218.0 166.0h2.1a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-2.1z"><title>device: Track (20 Hz), 281 ms</title></path><text class="total" x="230.1" y="174.0">2217 ms misses: IMU</text><text class="machine" x="0" y="209.0">Jetson Orin Nano (fixed clocks)</text><text x="0" y="226.0">CPU</text><rect class="bar s1" x="176.0" y="218.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 62.7 ms</title></rect><rect class="bar s2" x="177.4" y="218.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 57.9 ms</title></rect><path class="bar s3" d="M178.6 218.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Track (20 Hz), 1.66 ms</title></path><text class="total" x="184.7" y="226.0">122 ms</text><text x="0" y="244.0">device</text><rect class="bar s1" x="176.0" y="236.0" width="11.8" height="8"><title>device: IMU (200 Hz), 635 ms</title></rect><rect class="bar s2" x="189.8" y="236.0" width="8.1" height="8"><title>device: VIO (20 Hz), 466 ms</title></rect><path class="bar s3" d="M199.9 236.0h0.8a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-0.8z"><title>device: Track (20 Hz), 219 ms</title></path><text class="total" x="210.7" y="244.0">1321 ms</text><text class="machine" x="0" y="279.0">Mac mini M2</text><text x="0" y="296.0">CPU</text><rect class="bar s1" x="176.0" y="288.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 27.8 ms</title></rect><rect class="bar s2" x="176.6" y="288.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 14.7 ms</title></rect><path class="bar s3" d="M176.9 288.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Track (20 Hz), 0.451 ms</title></path><text class="total" x="182.9" y="296.0">42.9 ms</text><text x="0" y="314.0">device</text><rect class="bar s1" x="176.0" y="306.0" width="60.4" height="8"><title>device: IMU (200 Hz), 2875 ms</title></rect><rect class="bar s2" x="238.4" y="306.0" width="18.7" height="8"><title>device: VIO (20 Hz), 952 ms</title></rect><path class="bar s3" d="M259.0 306.0h11.8a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-11.8z"><title>device: Track (20 Hz), 727 ms</title></path><text class="total" x="280.8" y="314.0">4553 ms misses: IMU</text><text class="machine" x="0" y="349.0">Ventuno Q</text><text x="0" y="366.0">CPU</text><rect class="bar s1" x="176.0" y="358.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 36.5 ms</title></rect><rect class="bar s2" x="176.8" y="358.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 77.8 ms</title></rect><path class="bar s3" d="M178.5 358.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Track (20 Hz), 0.978 ms</title></path><text class="total" x="184.5" y="366.0">115 ms</text><text x="0" y="384.0">device</text><rect class="bar s1" x="176.0" y="376.0" width="34.9" height="8"><title>device: IMU (200 Hz), 1700 ms</title></rect><rect class="bar s2" x="212.9" y="376.0" width="6.7" height="8"><title>device: VIO (20 Hz), 400 ms</title></rect><path class="bar s3" d="M221.6 376.0h26.6a4.0 4.0 0 0 1 4.0 4.0v0.0a4.0 4.0 0 0 1 -4.0 4.0h-26.6z"><title>device: Track (20 Hz), 1408 ms</title></path><text class="total" x="258.1" y="384.0">3509 ms misses: IMU, Track</text><text class="machine" x="0" y="419.0">i7-12700K</text><text x="0" y="436.0">CPU</text><rect class="bar s1" x="176.0" y="428.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 14.4 ms</title></rect><rect class="bar s2" x="176.3" y="428.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 22.4 ms</title></rect><path class="bar s3" d="M176.8 428.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Track (20 Hz), 0.367 ms</title></path><text class="total" x="182.8" y="436.0">37.2 ms</text></svg></div>

## Latency per stage

The median (p50), the 99th percentile and the worst update (max), in ms, against the stage's deadline.

### IQ-8275 EVK

| Placement | Stage | Run | p50 | p99 | max | Deadline | Compute time per second |
|---|---|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×8 · host, f32 | 0.179 | 0.185 | 0.775 | 5 ms | 36.1 ms |
| CPU | VIO | cpu openblas ×8 · host, f32, qr | 3.95 | 4.28 | 5.38 | 50 ms | 79.3 ms |
| CPU | Track | cpu generic · host, f64, stacked | 0.0477 | 0.0523 | 0.538 | 50 ms | 0.957 ms |
| device | IMU | vulkan · shared, f32 | 37.7 | 44.3 (misses) | 46.5 | 5 ms | 7533 ms |
| device | VIO | vulkan · shared, f32, qr | 46.1 | 60.7 (misses) | 62.5 | 50 ms | 946 ms |
| device | Track | vulkan · shared, f32, stacked | 73.9 | 107 (misses) | 108 | 50 ms | 1439 ms |

### Jetson Orin Nano

| Placement | Stage | Run | p50 | p99 | max | Deadline | Compute time per second |
|---|---|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×6 · host, f32 | 0.313 | 0.32 | 0.57 | 5 ms | 62.7 ms |
| CPU | VIO | cpu openblas ×6 · host, f64, schur | 2.97 | 4.06 | 23.6 | 50 ms | 62.8 ms |
| CPU | Track | cpu generic · host, f64, stacked | 0.0821 | 0.0883 | 0.421 | 50 ms | 1.65 ms |
| device | IMU | cuda · device, f32 | 5.73 | 6.17 (misses) | 8.56 | 5 ms | 1150 ms |
| device | VIO | cuda · device, f32, qr | 39.2 | 44.6 | 47.1 | 50 ms | 786 ms |
| device | Track | cuda · device, f32, stacked | 14.1 | 14.3 | 14.6 | 50 ms | 281 ms |

### Jetson Orin Nano (fixed clocks)

| Placement | Stage | Run | p50 | p99 | max | Deadline | Compute time per second |
|---|---|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×6 · host, f32 | 0.313 | 0.322 | 0.345 | 5 ms | 62.7 ms |
| CPU | VIO | cpu openblas ×6 · host, f64, schur | 2.79 | 3.57 | 8.55 | 50 ms | 57.9 ms |
| CPU | Track | cpu generic · host, f64, stacked | 0.0822 | 0.103 | 0.389 | 50 ms | 1.66 ms |
| device | IMU | cuda · device, f32 | 3.18 | 3.26 | 3.81 | 5 ms | 635 ms |
| device | VIO | cuda · device, f64, schur | 23.3 | 24.5 | 26.3 | 50 ms | 466 ms |
| device | Track | cuda · device, f32, stacked | 10.9 | 11.8 | 12.4 | 50 ms | 219 ms |

### Mac mini M2

| Placement | Stage | Run | p50 | p99 | max | Deadline | Compute time per second |
|---|---|---|---|---|---|---|---|
| CPU | IMU | cpu Accelerate · host, f64 | 0.138 | 0.157 | 0.317 | 5 ms | 27.8 ms |
| CPU | VIO | cpu Accelerate · host, f64, schur | 0.729 | 0.772 | 1.03 | 50 ms | 14.7 ms |
| CPU | Track | cpu generic · host, f32, stacked | 0.0224 | 0.0251 | 0.133 | 50 ms | 0.451 ms |
| device | IMU | metal · shared, f32 | 14.5 | 15.1 (misses) | 22 | 5 ms | 2875 ms |
| device | VIO | metal · shared, f32, qr | 47.9 | 48.4 | 48.5 | 50 ms | 952 ms |
| device | Track | metal · shared, f32, stacked | 36.6 | 44.7 | 44.8 | 50 ms | 727 ms |

### Ventuno Q

| Placement | Stage | Run | p50 | p99 | max | Deadline | Compute time per second |
|---|---|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×8 · host, f32 | 0.179 | 0.196 | 0.844 | 5 ms | 36.5 ms |
| CPU | VIO | cpu openblas ×8 · host, f32, qr | 3.84 | 4.24 | 13.3 | 50 ms | 77.8 ms |
| CPU | Track | cpu generic · host, f64, stacked | 0.0484 | 0.063 | 0.667 | 50 ms | 0.978 ms |
| device | IMU | vulkan · device, f32 | 7.5 | 21.4 (misses) | 26.6 | 5 ms | 1700 ms |
| device | VIO | vulkan · device, f32, qr | 19.7 | 24.8 | 26.4 | 50 ms | 400 ms |
| device | Track | vulkan · device, f32, stacked | 66.4 | 186 (misses) | 191 | 50 ms | 1408 ms |

### i7-12700K

| Placement | Stage | Run | p50 | p99 | max | Deadline | Compute time per second |
|---|---|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×12 · host, f32 | 0.0711 | 0.075 | 0.253 | 5 ms | 14.4 ms |
| CPU | VIO | cpu simd · host, f64, schur | 1.12 | 1.15 | 1.48 | 50 ms | 22.4 ms |
| CPU | Track | cpu openblas ×12 · host, f64, stacked | 0.0182 | 0.0201 | 1.83 | 50 ms | 0.367 ms |

<!-- generated by scripts/results_page.py from results/: edit the script, not this page -->
