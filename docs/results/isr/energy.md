---
sidebar:
  label: "Energy"
  group: "Pipeline: ISR drone"
---
# Pipeline: ISR drone: energy

An intelligence, surveillance and reconnaissance (ISR) quadrotor's autonomy pipeline, stage by stage at its loop rates. Its endurance depends on the compute power: on a 2 kg airframe at about 300 W of flight power, going from 10 W to 40 W of compute costs flight time ([mission-capability](https://github.com/branes-ai/mission-capability)'s energy and endurance model). This view shows which stage takes the time and the power, and where each stage runs best (issue [#47](https://github.com/branes-ai/embodied-ai-workloads/issues/47)).

Each stage on its run of least energy per update, per placement, among the runs with a power reading, a p50 and a p99 (its deadline is checked). How the view is composed, and the stages not measured yet: [Pipeline: ISR drone](README.md).

<style>.eaw-chart{--c1:#257de0;--c2:#f47230;--c3:#00b894;--ink:#191919;--ink2:#666666;--grid:#e7e7e7;--axis:#c2c2c2;--surface:#ffffff;max-width:100%;height:auto;font-family:system-ui,-apple-system,'Segoe UI',sans-serif;font-variant-numeric:tabular-nums}:root[data-theme='dark'] .eaw-chart{--c1:#338ced;--c2:#e76624;--c3:#00a888;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--surface:#191919}.eaw-chart .s1{fill:var(--c1)}.eaw-chart .s2{fill:var(--c2)}.eaw-chart .s3{fill:var(--c3)}.eaw-chart .grid{stroke:var(--grid);stroke-width:1}.eaw-chart .axis{stroke:var(--axis);stroke-width:1}.eaw-chart text{fill:var(--ink2);font-size:11px}.eaw-chart text.title{fill:var(--ink);font-size:13px;font-weight:600}.eaw-chart text.machine{fill:var(--ink);font-weight:600}.eaw-chart .bar:hover{opacity:.8}.eaw-chart{--c4:#f2a600}:root[data-theme='dark'] .eaw-chart{--c4:#d28e05}.eaw-chart .s4{fill:var(--c4)}.eaw-chart .s5{fill:var(--ink2)}.eaw-chart .l5{stroke:var(--ink2);stroke-dasharray:6 3}.eaw-chart{--c6:#ee7fac;--c7:#6a4ce2}:root[data-theme='dark'] .eaw-chart{--c6:#e24d8b;--c7:#9887ef}.eaw-chart .s6{fill:var(--c6)}.eaw-chart .s7{fill:var(--c7)}.eaw-chart .l1{stroke:var(--c1)}.eaw-chart .l2{stroke:var(--c2)}.eaw-chart .l3{stroke:var(--c3)}.eaw-chart .l4{stroke:var(--c4)}.eaw-chart .l7{stroke:var(--c7)}.eaw-chart .line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}.eaw-chart .dot{stroke:var(--surface);stroke-width:2}.eaw-chart .budget{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}.eaw-chart text.panel{fill:var(--ink);font-weight:600}.eaw-chart .lead{stroke:var(--axis);stroke-width:1}.eaw-chart text.total{fill:var(--ink);font-weight:600}.eaw-chart text.seg{fill:var(--ink);paint-order:stroke;stroke:var(--surface);stroke-width:4px;stroke-linejoin:round}.eaw-chart .xu{stroke-dasharray:6 3}.eaw-chart .xe{stroke-dasharray:2 3}.eaw-chart .key{stroke-width:2.5;fill:none}.eaw-chart .nominal{stroke:var(--ink2);stroke-width:1;stroke-dasharray:3 3}.eaw-chart{--t1:#2376d3;--t2:#be5925;--t3:#00866c}:root[data-theme='dark'] .eaw-chart{--t1:var(--c1);--t2:var(--c2);--t3:var(--c3)}.eaw-chart .t1{fill:var(--t1)}.eaw-chart .t2{fill:var(--t2)}.eaw-chart .t3{fill:var(--t3)}.eaw-chart .axt{font-weight:600}</style>

## Power at the mission rate

Each stage's energy per update above idle times its rate, stacked: the compute power the pipeline adds to the flight power. A row is marked not reachable where its runs cannot keep the rates: a stage past its deadline, or the stages needing more than 1000 ms a second of one executor; the [summary](README.md) says which. Compare rows of one machine freely; across machines, a `board` reading carries more than a `package` one.

<div class="eaw-figure"><svg class="eaw-chart" role="img" viewBox="0 0 680 408" width="680" xmlns="http://www.w3.org/2000/svg" aria-label="Pipeline: ISR drone: power at the mission rates, above idle"><text class="title" x="0" y="16">Pipeline: ISR drone: power at the mission rates, above idle</text><rect class="s1" x="0.0" y="28" width="10" height="10" rx="2"/><text x="14.0" y="37">IMU (200 Hz)</text><rect class="s2" x="106.4" y="28" width="10" height="10" rx="2"/><text x="120.4" y="37">VIO (20 Hz)</text><rect class="s7" x="206.6" y="28" width="10" height="10" rx="2"/><text x="220.6" y="37">Detect (30 Hz)</text><rect class="s3" x="325.4" y="28" width="10" height="10" rx="2"/><text x="339.4" y="37">Track (20 Hz)</text><rect class="s4" x="438.0" y="28" width="10" height="10" rx="2"/><text x="452.0" y="37">Map (1 Hz)</text><rect class="s6" x="532.0" y="28" width="10" height="10" rx="2"/><text x="546.0" y="37">Control (100 Hz)</text><line class="grid" x1="176.0" x2="176.0" y1="50" y2="374.0"/><text x="176.0" y="388.0" text-anchor="middle">0</text><line class="grid" x1="284.5" x2="284.5" y1="50" y2="374.0"/><text x="284.5" y="388.0" text-anchor="middle">2000</text><line class="grid" x1="393.0" x2="393.0" y1="50" y2="374.0"/><text x="393.0" y="388.0" text-anchor="middle">4000</text><line class="grid" x1="501.5" x2="501.5" y1="50" y2="374.0"/><text x="501.5" y="388.0" text-anchor="middle">6000</text><line class="grid" x1="610.0" x2="610.0" y1="50" y2="374.0"/><text x="610.0" y="388.0" text-anchor="middle">8000</text><line class="axis" x1="176.0" x2="610.0" y1="374.0" y2="374.0"/><text x="393.0" y="403.0" text-anchor="middle">power above idle, W</text><text class="machine" x="0" y="69.0">Jetson Orin Nano (module)</text><text x="0" y="86.0">CPU</text><rect class="bar s1" x="176.0" y="78.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0258 W</title></rect><rect class="bar s2" x="176.0" y="78.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 0.0982 W</title></rect><rect class="bar s7" x="176.0" y="78.0" width="130.2" height="8"><title>CPU: Detect (30 Hz), 2437 W</title></rect><rect class="bar s3" x="308.2" y="78.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00103 W</title></rect><rect class="bar s4" x="308.2" y="78.0" width="1.0" height="8"><title>CPU: Map (1 Hz), 0.789 W</title></rect><path class="bar s6" d="M308.3 78.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.00537 W</title></path><text class="total" x="314.3" y="86.0">2438 W not reachable</text><text x="0" y="104.0">device</text><rect class="bar s1" x="176.0" y="96.0" width="1.0" height="8"><title>device: IMU (200 Hz), 0.615 W</title></rect><rect class="bar s2" x="176.0" y="96.0" width="1.0" height="8"><title>device: VIO (20 Hz), 0.316 W</title></rect><rect class="bar s7" x="176.1" y="96.0" width="7.8" height="8"><title>device: Detect (30 Hz), 181 W</title></rect><rect class="bar s3" x="185.9" y="96.0" width="1.0" height="8"><title>device: Track (20 Hz), 0.161 W</title></rect><rect class="bar s4" x="185.9" y="96.0" width="1.0" height="8"><title>device: Map (1 Hz), 0.789 W</title></rect><path class="bar s6" d="M185.9 96.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>device: Control (100 Hz), 0.205 W</title></path><text class="total" x="191.9" y="104.0">183 W not reachable</text><text x="0" y="122.0">best per stage</text><rect class="bar s1" x="176.0" y="114.0" width="1.0" height="8"><title>best per stage: IMU (200 Hz), 0.0258 W</title></rect><rect class="bar s2" x="176.0" y="114.0" width="1.0" height="8"><title>best per stage: VIO (20 Hz), 0.0982 W</title></rect><rect class="bar s7" x="176.0" y="114.0" width="7.8" height="8"><title>best per stage: Detect (30 Hz), 181 W</title></rect><rect class="bar s3" x="185.8" y="114.0" width="1.0" height="8"><title>best per stage: Track (20 Hz), 0.00103 W</title></rect><rect class="bar s4" x="185.8" y="114.0" width="1.0" height="8"><title>best per stage: Map (1 Hz), 0.789 W</title></rect><path class="bar s6" d="M185.9 114.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>best per stage: Control (100 Hz), 0.00537 W</title></path><text class="total" x="191.9" y="122.0">182 W not reachable</text><text class="machine" x="0" y="157.0">Mac mini M2 (package)</text><text x="0" y="174.0">CPU</text><rect class="bar s1" x="176.0" y="166.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0987 W</title></rect><rect class="bar s2" x="176.0" y="166.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 0.0761 W</title></rect><rect class="bar s7" x="176.0" y="166.0" width="95.1" height="8"><title>CPU: Detect (30 Hz), 1790 W</title></rect><rect class="bar s3" x="273.1" y="166.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00242 W</title></rect><rect class="bar s4" x="273.1" y="166.0" width="1.0" height="8"><title>CPU: Map (1 Hz), 1.76 W</title></rect><path class="bar s6" d="M273.2 166.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.0135 W</title></path><text class="total" x="279.2" y="174.0">1792 W not reachable</text><text x="0" y="192.0">device</text><rect class="bar s1" x="176.0" y="184.0" width="1.0" height="8"><title>device: IMU (200 Hz), 3.88 W</title></rect><rect class="bar s2" x="176.2" y="184.0" width="1.0" height="8"><title>device: VIO (20 Hz), 2.44 W</title></rect><rect class="bar s7" x="176.3" y="184.0" width="8.8" height="8"><title>device: Detect (30 Hz), 198 W</title></rect><rect class="bar s3" x="187.1" y="184.0" width="1.0" height="8"><title>device: Track (20 Hz), 1.56 W</title></rect><rect class="bar s4" x="187.2" y="184.0" width="1.0" height="8"><title>device: Map (1 Hz), 1.76 W</title></rect><path class="bar s6" d="M187.3 184.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>device: Control (100 Hz), 1.82 W</title></path><text class="total" x="193.4" y="192.0">210 W not reachable</text><text x="0" y="210.0">best per stage</text><rect class="bar s1" x="176.0" y="202.0" width="1.0" height="8"><title>best per stage: IMU (200 Hz), 0.0987 W</title></rect><rect class="bar s2" x="176.0" y="202.0" width="1.0" height="8"><title>best per stage: VIO (20 Hz), 0.0761 W</title></rect><rect class="bar s7" x="176.0" y="202.0" width="8.8" height="8"><title>best per stage: Detect (30 Hz), 198 W</title></rect><rect class="bar s3" x="186.8" y="202.0" width="1.0" height="8"><title>best per stage: Track (20 Hz), 0.00242 W</title></rect><rect class="bar s4" x="186.8" y="202.0" width="1.0" height="8"><title>best per stage: Map (1 Hz), 1.76 W</title></rect><path class="bar s6" d="M186.9 202.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>best per stage: Control (100 Hz), 0.0135 W</title></path><text class="total" x="192.9" y="210.0">200 W not reachable</text><text class="machine" x="0" y="245.0">Ventuno Q (board)</text><text x="0" y="262.0">CPU</text><rect class="bar s1" x="176.0" y="254.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.0498 W</title></rect><rect class="bar s2" x="176.0" y="254.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 0.217 W</title></rect><rect class="bar s7" x="176.0" y="254.0" width="270.4" height="8"><title>CPU: Detect (30 Hz), 5022 W</title></rect><rect class="bar s3" x="448.4" y="254.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.00154 W</title></rect><rect class="bar s4" x="448.4" y="254.0" width="1.0" height="8"><title>CPU: Map (1 Hz), 0.892 W</title></rect><path class="bar s6" d="M448.5 254.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.00796 W</title></path><text class="total" x="454.5" y="262.0">5023 W not reachable</text><text x="0" y="280.0">device</text><rect class="bar s1" x="176.0" y="272.0" width="1.0" height="8"><title>device: IMU (200 Hz), 1.03 W</title></rect><rect class="bar s2" x="176.1" y="272.0" width="1.0" height="8"><title>device: VIO (20 Hz), 0.575 W</title></rect><rect class="bar s7" x="176.1" y="272.0" width="27.9" height="8"><title>device: Detect (30 Hz), 551 W</title></rect><rect class="bar s3" x="206.0" y="272.0" width="1.0" height="8"><title>device: Track (20 Hz), 1.58 W</title></rect><rect class="bar s4" x="206.1" y="272.0" width="1.0" height="8"><title>device: Map (1 Hz), 0.892 W</title></rect><path class="bar s6" d="M206.1 272.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>device: Control (100 Hz), 0.976 W</title></path><text class="total" x="212.2" y="280.0">556 W not reachable</text><text x="0" y="298.0">best per stage</text><rect class="bar s1" x="176.0" y="290.0" width="1.0" height="8"><title>best per stage: IMU (200 Hz), 0.0498 W</title></rect><rect class="bar s2" x="176.0" y="290.0" width="1.0" height="8"><title>best per stage: VIO (20 Hz), 0.217 W</title></rect><rect class="bar s7" x="176.0" y="290.0" width="27.9" height="8"><title>best per stage: Detect (30 Hz), 551 W</title></rect><rect class="bar s3" x="205.9" y="290.0" width="1.0" height="8"><title>best per stage: Track (20 Hz), 0.00154 W</title></rect><rect class="bar s4" x="205.9" y="290.0" width="1.0" height="8"><title>best per stage: Map (1 Hz), 0.892 W</title></rect><path class="bar s6" d="M205.9 290.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>best per stage: Control (100 Hz), 0.00796 W</title></path><text class="total" x="211.9" y="298.0">552 W not reachable</text><text class="machine" x="0" y="333.0">i7-12700K (package)</text><text x="0" y="350.0">CPU</text><rect class="bar s1" x="176.0" y="342.0" width="1.0" height="8"><title>CPU: IMU (200 Hz), 0.434 W</title></rect><rect class="bar s2" x="176.0" y="342.0" width="1.0" height="8"><title>CPU: VIO (20 Hz), 0.712 W</title></rect><rect class="bar s7" x="176.1" y="342.0" width="311.8" height="8"><title>CPU: Detect (30 Hz), 5785 W</title></rect><rect class="bar s3" x="489.9" y="342.0" width="1.0" height="8"><title>CPU: Track (20 Hz), 0.0129 W</title></rect><rect class="bar s4" x="489.9" y="342.0" width="1.0" height="8"><title>CPU: Map (1 Hz), 5.04 W</title></rect><path class="bar s6" d="M490.2 342.0h0.0a1.0 1.0 0 0 1 1.0 1.0v6.0a1.0 1.0 0 0 1 -1.0 1.0h-0.0z"><title>CPU: Control (100 Hz), 0.0675 W</title></path><text class="total" x="496.2" y="350.0">5791 W not reachable</text></svg></div>

## Energy per stage

### Jetson Orin Nano

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×6 · host, f32 | 0.129 mJ | 200 Hz | 0.0258 W |
| CPU | VIO | cpu simd · host, f64, schur | 4.91 mJ | 20 Hz | 0.0982 W |
| CPU | Detect | cpu simd ×6 · host, f32 | 81248 mJ | 30 Hz | 2437 W |
| CPU | Track | cpu generic · host, f32, stacked | 0.0516 mJ | 20 Hz | 0.00103 W |
| CPU | Map | cpu simd · host, f32, supernodal | 789 mJ | 1 Hz | 0.789 W |
| CPU | Control | cpu openblas ×6 · host, f32, riccati | 0.0537 mJ | 100 Hz | 0.00537 W |
| device | IMU | cuda · device, f64 | 3.08 mJ | 200 Hz | 0.615 W |
| device | VIO | cuda · device, f64, schur | 15.8 mJ | 20 Hz | 0.316 W |
| device | Detect | cuda · shared, f32 | 6039 mJ | 30 Hz | 181 W |
| device | Track | cuda · device, f32, stacked | 8.07 mJ | 20 Hz | 0.161 W |
| device | Map | cpu simd · host, f32, supernodal | 789 mJ | 1 Hz | 0.789 W |
| device | Control | cuda · device, f32, condensed | 2.05 mJ | 100 Hz | 0.205 W |
| best per stage | IMU | cpu openblas ×6 · host, f32 | 0.129 mJ | 200 Hz | 0.0258 W |
| best per stage | VIO | cpu simd · host, f64, schur | 4.91 mJ | 20 Hz | 0.0982 W |
| best per stage | Detect | cuda · shared, f32 | 6039 mJ | 30 Hz | 181 W |
| best per stage | Track | cpu generic · host, f32, stacked | 0.0516 mJ | 20 Hz | 0.00103 W |
| best per stage | Map | cpu simd · host, f32, supernodal | 789 mJ | 1 Hz | 0.789 W |
| best per stage | Control | cpu openblas ×6 · host, f32, riccati | 0.0537 mJ | 100 Hz | 0.00537 W |

### Mac mini M2

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu Accelerate · host, f32 | 0.494 mJ | 200 Hz | 0.0987 W |
| CPU | VIO | cpu Accelerate · host, f64, schur | 3.8 mJ | 20 Hz | 0.0761 W |
| CPU | Detect | cpu simd ×8 · host, f32 | 59674 mJ | 30 Hz | 1790 W |
| CPU | Track | cpu Accelerate · host, f32, stacked | 0.121 mJ | 20 Hz | 0.00242 W |
| CPU | Map | cpu simd ×8 · host, f32, supernodal | 1763 mJ | 1 Hz | 1.76 W |
| CPU | Control | cpu Accelerate · host, f32, riccati | 0.135 mJ | 100 Hz | 0.0135 W |
| device | IMU | metal · shared, f32 | 19.4 mJ | 200 Hz | 3.88 W |
| device | VIO | metal · shared, f32, qr | 122 mJ | 20 Hz | 2.44 W |
| device | Detect | metal · shared, f32 | 6610 mJ | 30 Hz | 198 W |
| device | Track | metal · shared, f32, stacked | 78 mJ | 20 Hz | 1.56 W |
| device | Map | cpu simd ×8 · host, f32, supernodal | 1763 mJ | 1 Hz | 1.76 W |
| device | Control | metal · shared, f32, condensed | 18.2 mJ | 100 Hz | 1.82 W |
| best per stage | IMU | cpu Accelerate · host, f32 | 0.494 mJ | 200 Hz | 0.0987 W |
| best per stage | VIO | cpu Accelerate · host, f64, schur | 3.8 mJ | 20 Hz | 0.0761 W |
| best per stage | Detect | metal · shared, f32 | 6610 mJ | 30 Hz | 198 W |
| best per stage | Track | cpu Accelerate · host, f32, stacked | 0.121 mJ | 20 Hz | 0.00242 W |
| best per stage | Map | cpu simd ×8 · host, f32, supernodal | 1763 mJ | 1 Hz | 1.76 W |
| best per stage | Control | cpu Accelerate · host, f32, riccati | 0.135 mJ | 100 Hz | 0.0135 W |

### Ventuno Q

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×8 · host, f32 | 0.249 mJ | 200 Hz | 0.0498 W |
| CPU | VIO | cpu simd · host, f64, schur | 10.9 mJ | 20 Hz | 0.217 W |
| CPU | Detect | cpu simd ×8 · host, f32 | 167385 mJ | 30 Hz | 5022 W |
| CPU | Track | cpu generic · host, f32, loop | 0.0768 mJ | 20 Hz | 0.00154 W |
| CPU | Map | cpu openblas ×8 · host, f64, cholmod | 892 mJ | 1 Hz | 0.892 W |
| CPU | Control | cpu openblas ×8 · host, f32, riccati | 0.0796 mJ | 100 Hz | 0.00796 W |
| device | IMU | vulkan · device, f32 | 5.16 mJ | 200 Hz | 1.03 W |
| device | VIO | vulkan · shared, f32, qr | 28.8 mJ | 20 Hz | 0.575 W |
| device | Detect | vulkan · shared, f32 | 18360 mJ | 30 Hz | 551 W |
| device | Track | vulkan · device, f32, stacked | 78.8 mJ | 20 Hz | 1.58 W |
| device | Map | cpu openblas ×8 · host, f64, cholmod | 892 mJ | 1 Hz | 0.892 W |
| device | Control | vulkan · shared, f32, condensed | 9.76 mJ | 100 Hz | 0.976 W |
| best per stage | IMU | cpu openblas ×8 · host, f32 | 0.249 mJ | 200 Hz | 0.0498 W |
| best per stage | VIO | cpu simd · host, f64, schur | 10.9 mJ | 20 Hz | 0.217 W |
| best per stage | Detect | vulkan · shared, f32 | 18360 mJ | 30 Hz | 551 W |
| best per stage | Track | cpu generic · host, f32, loop | 0.0768 mJ | 20 Hz | 0.00154 W |
| best per stage | Map | cpu openblas ×8 · host, f64, cholmod | 892 mJ | 1 Hz | 0.892 W |
| best per stage | Control | cpu openblas ×8 · host, f32, riccati | 0.0796 mJ | 100 Hz | 0.00796 W |

### i7-12700K

| Placement | Stage | Run | Energy per update | Rate | Power at the rate |
|---|---|---|---|---|---|
| CPU | IMU | cpu openblas ×12 · host, f32 | 2.17 mJ | 200 Hz | 0.434 W |
| CPU | VIO | cpu simd · host, f64, schur | 35.6 mJ | 20 Hz | 0.712 W |
| CPU | Detect | cpu simd ×12 · host, f32 | 192822 mJ | 30 Hz | 5785 W |
| CPU | Track | cpu openblas ×12 · host, f64, stacked | 0.645 mJ | 20 Hz | 0.0129 W |
| CPU | Map | cpu openblas ×12 · host, f64, cholmod | 5044 mJ | 1 Hz | 5.04 W |
| CPU | Control | cpu openblas ×12 · host, f32, riccati | 0.675 mJ | 100 Hz | 0.0675 W |

Jetson Orin Nano (fixed clocks) has no placement here: it has runs of IMU, VIO, Track and Control at the stages' sizes, but none of Detect and Map.

Ventuno Q MCU has no placement here: it has runs of IMU, VIO, Track and Control at the stages' sizes, but none of Detect and Map.

No power monitor was read on IQ-8275 EVK, so it has no power here.

<!-- generated by scripts/results_page.py from results/: edit the script, not this page -->
