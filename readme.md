# Clone, Configure And Build

Install the CUDA toolkit. The simulation requires Vulkan 1.3 and a CUDA-visible NVIDIA adapter
that supports exporting vertex buffers as opaque file descriptors. OpenGL is rejected, including
for offscreen replay. On systems with multiple GPUs, startup matches Vulkan and CUDA by device
UUID before creating the simulation stream. `CUDA_VISIBLE_DEVICES` can restrict that choice.


# Clone

This project uses `yae` to clone dependencies, generate CMake files, configure CMake, build, format and run.

```bash
git clone https://github.com/Sunday111/yae
git clone https://github.com/Sunday111/verlet_cuda
cd verlet_cuda
```

You can invoke `yae` directly from its checkout:

```bash
../yae/yae configure
../yae/yae build
../yae/yae run
```

Or install a system symlink and call it as `yae`:

```bash
sudo ln -sf "$HOME/github/Sunday111/yae/yae" /usr/bin/yae
```

Compiler, generator, build directory, build targets and the default run target live in `yae_project.json` under
`default_configuration`.

Machine-specific overrides can go in ignored `local-config.json` next to `yae_project.json`.

# Configure and build

```bash
yae build
```

# Run

```bash
yae run
```

## Record and replay

Use `--` to forward arguments through YAE. Relative klvk paths resolve from the executable directory
(`build/bin` by default). Use an absolute path for a configuration in the checkout.

```bash
yae run verlet_cuda -- --help
yae run verlet_cuda -- --klvk help
yae run verlet_cuda -- --klvk record
yae run verlet_cuda -- --klvk record session.json
yae run verlet_cuda -- --klvk replay session.json
```

Omit the filename to save a random `record_<hex>.json` beside the executable. klvk retries if the name
is taken and prints the final path when the window closes.

Close the recording window to save the session. The default recording measures frame durations.
For MP4 export, record with a fixed clock and even framebuffer dimensions. Replay uses the saved
timing and dimensions. Video export runs offscreen and requires FFmpeg. AV1 is the default codec.
AV1 and H.264 use NVIDIA NVENC by default. Use `--device cpu` or set `video.device` to `"cpu"` in JSON
for software encoding. MPEG-4 always requires the CPU.

```bash
yae run verlet_cuda -- --klvk record fixed.json --size 1280x720 --fps 60
yae run verlet_cuda -- --klvk replay fixed.json --video
```

A bare `--video` saves a randomly named `replay_<hex>.mp4` beside the recording and prints the final path.
Use `--video fixed.mp4` to choose the filename yourself.

## Offscreen smoke check

```bash
yae run verlet_cuda -- --klvk run "$PWD/diagnostics/smoke.json"
```

The [version 2 configuration](diagnostics/smoke.json) sets `size` to 1280×720 and `clock.fps` to 60,
schedules mouse input and captures frames 30 and 60 without the UI. The application exits after
writing `settled.ppm` and `fallen.ppm` under `build/bin/verlet_cuda-smoke/`. Offscreen runs still require
a CUDA-capable GPU with Vulkan interop. The [application benchmark](tests/readme.md#burst-emitter-and-application-benchmark)
uses the same configuration format with an `application.burst_benchmark` object.

# Documentation

[Illustrated CUDA optimisation tutorial](documentation/optimisations.html) — a standalone HTML guide to the
particle solver, deterministic spatial caching and performance results, with interactive diagrams.
Open the HTML file in a browser.
