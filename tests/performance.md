# Packed, shuffled burst performance

The stationary-burst measurements below were made on 2026-09-15 against application revision `4bfee7b`,
with zero initial speed. Moving-burst measurements follow in a separate section.

## Workload

- NVIDIA GeForce RTX 4080 SUPER, driver 610.57.04; clocks were not locked.
- Clang 22.1.8, Release / `-O3 -DNDEBUG`, C++23, CUDA target `sm_75`.
- Four million particles in a 3840×2160 physics world, radius 0.5.
- Production burst layout with packing and shuffled storage enabled: 1.001-diameter spacing, seed 12345.
- Fixed 1/60-second simulation step with eight substeps. Allocation, spawning and the first 120 frames are untimed.

The kernel harness uses the emitter's layout generator. The application measurements invoke `BurstEmitter::Tick` and
include the ordinary simulation, snapshot copy, CUDA–Vulkan synchronisation and rendering loop.

## Kernel improvements

Mean CUDA-event times for 100 consecutive frames after settling. The first spatial-buffer measurement precedes the three
subsequent optimisation iterations. Each row includes all preceding changes. The final result averages two runs.

| Implementation | Kernel ms/frame | Reduction from original |
| --- | ---: | ---: |
| Original solver | 36.64 | — |
| Spatial collision buffer, rebuilt each substep | 21.16 | 42.2% |
| Iteration 1: reuse working order across eight substeps | 20.73 | 43.4% |
| Iteration 2: store previous positions in working order | 18.40 | 49.8% |
| Iteration 3: reuse across eight frames, bound occupied cells, restore history only when needed | 14.49 | 60.5% |

The original particle indices still determine every cell-list traversal and coincident-particle tie break. All these
measurements produced the same canonical final-state hash, `b338dde62d48c939`, covering positions, previous positions and
cell links. Working-buffer allocation order does not determine arithmetic order.

## Full application

Offscreen framebuffer: 1920×1080. Each baseline/final pair used the same frame interval and generated an identical klvk
capture after timing. The three 300-frame pairs ran in alternating baseline/final order. These are completed-batch
throughput measurements, not physical display presentation measurements or per-frame latency percentiles.

| Measured interval | Original ms/frame | Optimised ms/frame | Time reduction | Optimised throughput |
| --- | ---: | ---: | ---: | ---: |
| 300 frames, mean of three runs | 39.574 | 18.095 | 54.3% | 55.3 FPS |
| 2,000 frames | 40.248 | 17.916 | 55.5% | 55.8 FPS |

The three optimised 300-frame means ranged from 18.090 to 18.101 ms. The 60 FPS target requires 16.667 ms including rendering;
these measurements do **not** establish stable 60 FPS. The kernel-only result must not be used as the application frame rate.

All three 300-frame captures matched each other and their baselines byte for byte, as did the 2,000-frame baseline/final
pair. Their respective SHA-256 values are:

- Frame 421: `05064f048b9aa661320ab7ebd3b2e7af8ae77c290b4d2ff659541d5286734adb`
- Frame 2121: `319b9df9f5e6d69f57a3d70e68ea23be645dabd1d294efbf0f8a918d5623f61a`

## Reproduce

Build the kernel benchmark using the [test instructions](readme.md#kernel-benchmark), with the larger world definitions.
Both backends are available in the same executable for comparisons:

```sh
/tmp/kernel-benchmark 4000000 burst evolve 100 direct 0 radial > /tmp/burst-direct.csv
/tmp/kernel-benchmark 4000000 burst evolve 100 cached 0 radial > /tmp/burst-cached.csv
```

Configure the application world as described in the [application instructions](readme.md#application-world-size-and-capacity),
then run the opt-in full application benchmark:

```sh
python3 tests/burst_benchmark.py --particles 4000000 --presentation offscreen --speed 0 --samples 300 --output /tmp/burst-300
python3 tests/burst_benchmark.py --particles 4000000 --presentation offscreen --speed 0 --samples 2000 --output /tmp/burst-2000
```

Repeat baseline and candidate runs in alternating order, and compare their PPM captures with `cmp`. Keep framebuffer size,
world dimensions, particle count, compiler flags, shuffle settings, warmup and sample count identical within each pair.

## Validation

The collision regression passed all 121 pair cases plus its multicell and integration checks. The existing determinism
regression passed 24 GPU/CPU grid comparisons and seven bitwise replays. The CPU burst-layout regression also passed.

Baseline and final kernel states matched for packed populations of one, one-and-a-half, two and four million particles,
and shuffled bursts of three and four million particles. Forced-cache comparisons with 100,000 coincident particles
also matched in both frame and sweep modes. The application uses the direct backend below three million particles.

## Further optimisation attempts

The next measurements start from the spatial-cache implementation above. The workload, compiler flags and fixed frame
intervals remain the same. Each retained approach has its own commit.

### Fused integration and grid population

The first substep builds the grid normally. Each subsequent substep integrates positions while building its grid, and a
final integration follows the last collision sweep. This preserves all eight integrations and their arithmetic order,
while removing seven separate integration launches and repeated position reads.

Two alternating kernel comparisons measured 14.538 ms for the starting implementation and 14.324 ms for fusion, a 1.5%
reduction. Both produced `b338dde62d48c939`. A fresh 300-frame application comparison measured 18.147 ms versus 17.790 ms,
and its klvk captures matched byte for byte. These are mean throughput results; they do not establish stable 60 FPS.

### Separate cached positions and links

The spatial cache now stores positions and linked-list indices in separate arrays. Collision traversal reads contiguous
positions without fetching interleaved link fields. Canonical particle storage, original-ID ordering and arithmetic remain
unchanged; the cache still costs 24 bytes per particle.

Two alternating comparisons measured 14.187 ms with fusion and 12.242 ms with separate arrays, a 13.7% kernel reduction.
All four runs produced `b338dde62d48c939`. The 300-frame application run measured 15.865 ms (63.0 FPS average), with a
byte-identical klvk capture. The collision and determinism regression suites passed. Frame pacing still needs separate
assessment before claiming stable 60 FPS.

### Final validation and frame cadence

Three further optimisation attempts were completed. Fusion and separate cached arrays were retained in separate commits;
cache-lifetime tuning did not establish a further repeatable application gain, so the eight-frame bound remains.

| Retained implementation | 300-frame application mean | Average throughput |
| --- | ---: | ---: |
| Starting spatial cache | 18.147 ms | 55.1 FPS |
| Fused integration and population (`9749ccf`) | 17.790 ms | 56.2 FPS |
| Separate cached positions and links (`8206553`) | 15.865 ms | 63.0 FPS |

A 2,000-frame run of the final solver measured 15.383 ms. A repeat with buffered frame-cadence recording measured
15.376 ms (65.0 FPS); a separate 300-frame repeat measured 15.882 ms. Recording is part of the explicitly requested
benchmark only, writes after timing, and adds no per-frame GPU drain.

| Final 2,000-frame cadence statistic | Result |
| --- | ---: |
| Median | 15.355 ms |
| p95 | 16.851 ms |
| p99 | 17.481 ms |
| Maximum | 18.703 ms |
| Intervals above 16.667 ms | 170 / 2,000 (8.5%) |

The final implementation meets the average 60 FPS budget for this workload, but **does not yet deliver stable 60 FPS**.
These are offscreen application intervals between `PostTick` calls, not physical presentation timestamps. The completed
batch mean includes the final GPU drain. Clocks were unlocked and these results describe this GPU and settling interval.

The final 300- and 2,000-frame klvk captures matched the original solver byte for byte, with the same SHA-256 values listed
above. The 121 collision cases, multicell/integration checks, 24 GPU grid comparisons and seven bitwise replays passed.
The forced-cache coincident-particle frame test also matched the direct backend (`27ce39aa4fb2a216`).

## Moving bursts (2026-09-17)

All comparisons use four million packed, shuffled particles with an initial speed of 80 world units per second.
Radial velocity points away from the bounding-box centre of the spawned group. The exact centre uses an upward direction.
The emitter records velocity through previous positions without moving the initial layout. All solver variants use the
same new emitter and diagnostic configuration; their solver revisions are listed below. The hardware, compiler,
3840×2160 physics world and 1920×1080 offscreen framebuffer match the stationary measurements above.

Each stage was measured twice for 300 consecutive frames after 120 settling frames, alternating solver variants.
Spawning is outside timing; simulation, rendering, snapshot copying and synchronisation remain inside it.

| Solver stage | Solver revision | Mean ms/frame | Average FPS | Frame-time reduction from original |
| --- | --- | ---: | ---: | ---: |
| Original | `4bfee7b` | 32.597 | 30.7 | — |
| Spatial cache | `f11a87d` | 17.940 | 55.7 | 45.0% |
| Fused integration and grid population | `9749ccf` | 17.479 | 57.2 | 46.4% |
| Separate cached positions and links | `8206553` | 15.172 | 65.9 | 53.5% |

Every capture in this comparison matched byte for byte. Frame 421 SHA-256:
`455cff5aec8bfb36e69a3853a88446fce3bf3e435541221ae37610fdec75cc0e`.

These are initial velocities, not sustained forces. The existing damping reduces motion during settling; the startup
comparison below also measures the first 300 frames after one untimed frame.

To reproduce the final solver measurements, explicitly select the moving burst:

```sh
python3 tests/burst_benchmark.py --particles 4000000 --speed 80 --motion radial --presentation offscreen --samples 300 --output /tmp/moving-burst
python3 tests/burst_benchmark.py --particles 4000000 --speed 80 --motion radial --presentation offscreen --samples 2000 --output /tmp/moving-burst-long
python3 tests/burst_benchmark.py --particles 4000000 --speed 80 --motion radial --presentation offscreen --warmup 1 --samples 300 --output /tmp/moving-burst-startup
```

### Longer run and alternative intervals

| Workload and measured interval | Original ms/frame | Final ms/frame | Final average FPS | Frame-time reduction |
| --- | ---: | ---: | ---: | ---: |
| Radial, 2,000 frames after 120 settling frames | 35.474 | 15.598 | 64.1 | 56.0% |
| Radial startup, 300 frames after one untimed frame | 31.032 | 14.034 | 71.3 | 54.8% |
| Linear, 300 frames after 120 settling frames | 30.789 | 10.391 | 96.2 | 66.3% |

The final radial 2,000-frame run had a median of 15.573 ms, p95 of 16.882 ms, p99 of 17.297 ms and maximum of
18.538 ms. 137 of 2,000 intervals (6.85%) exceeded 16.667 ms. Average throughput exceeds 60 FPS, but stable 60 FPS
remains unmet. These are application `PostTick` intervals, not physical display presentation times. The linear run had
a 12.017 ms p99 and no intervals above 16.667 ms in its 300-frame sample; that result does not generalise to radial motion.

All three additional baseline/final pairs matched byte for byte. Capture hashes:

- Radial, frame 2121: `7dcd06b8ccd5682ff9a56c4d466cd692ca8ed360ab792fac15198c849bfddbdb`.
- Radial startup, frame 302: `f162781152630dcac8c0b54e81ff89e9d62a4e9a43df9cab01750ce235cd9a54`.
- Linear, frame 421: `91f9a87b9b6e641fc65794ddfb4af14e34af31a163c4394a0188d4cb840c0ccf`.

The CPU burst regression covers velocity magnitude, direction, zero speed, the centre fallback and shuffle-independent
centre selection. The moving 100,000-particle frame check matched canonical state hashes for direct and forced-cache
backends (`d0f5a8dc63f9afcc`). An offscreen UI capture confirmed the speed field and Linear/Radial controls, with speed 80
and Radial selected by default.
