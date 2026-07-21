# Synthesizer

A high-performance, multithreaded C++ application that concurrently ingests live audio and video streams.

## Build

```bash
cmake -S . -B build
cmake --build build -j
```

## Run

```bash
./build/synthesizer
```

Press `q` (or `Esc`) to quit.

## Architecture

- **Audio callback thread (PortAudio):** Captures microphone input into a preallocated lock-free SPSC ring buffer.
- **DSP processing thread (FFTW):** Runs real-time FFT, then computes low/mid/high frequency energy buckets.
- **Video/render thread (OpenCV):** Captures webcam frames and drives blur, edge overlays, and red-channel shift from current audio band energy.

The runtime pipeline preallocates FFT buffers and frame matrices to minimize per-frame allocation and latency spikes.
