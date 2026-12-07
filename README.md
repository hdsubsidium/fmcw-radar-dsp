# FMCW Radar DSP

An educational, end-to-end FMCW radar signal-processing chain in Python. It
simulates the complex beat signal of several moving point targets, turns it
into a range-Doppler map with windowed FFTs, detects targets with 2D
cell-averaging CFAR, clusters the detections and reports range/velocity against
the ground truth.

Everything runs on the CPU with NumPy, SciPy and Matplotlib; no radar hardware
and no captured data are required.

![Range-Doppler map with CFAR detections](docs/range_doppler.png)

## Overview

A frequency-modulated continuous-wave (FMCW) radar transmits a sawtooth chirp
and mixes the echo with a copy of the transmit signal. The resulting beat tone
encodes target range in its fast-time frequency, while the phase progression
from chirp to chirp encodes radial velocity. This project implements that
chain at simulation level: a configurable 77 GHz sensor model, a coherent
multi-target beat-signal generator, range and Doppler FFT processing, a
constant-false-alarm-rate detector with a guarded training window, and peak
clustering with sub-bin interpolation. A CLI prints the derived radar
performance, the detection table and the error against truth, and saves the
figures shown here.

The signal model and processing steps follow standard open FMCW radar
literature (see [References](#references)).

## Features

- Validated radar configuration (carrier, bandwidth, chirp time, chirps,
  sample rate, FFT sizes, windows) with derived resolution, maximum range and
  maximum velocity.
- Coherent beat-signal simulation for any number of point targets with range,
  velocity, amplitude and phase, plus seeded complex Gaussian noise.
- Windowed range FFT and Doppler FFT with zero-padding; complex (I/Q) sampling
  gives a one-sided range axis.
- Normalised range-Doppler power map in dB.
- 2D CA-CFAR implemented with an integral image (cost independent of the
  training-window size), with configurable guard/training bands and a
  false-alarm-rate design formula.
- 8-connected clustering, minimum cluster size and peak-to-noise filters, and
  parabolic interpolation for sub-bin range/velocity estimates.
- Greedy truth association with independent range and velocity gates, plus
  per-target error reporting.
- CLI with human-readable tables or JSON, and PNG output for the range-Doppler
  map and the raw beat signal.
- 70 unit and integration tests and a GitHub Actions CI workflow.

## Signal model and processing

### Beat signal

The transmitter sweeps the carrier `f0` linearly over a bandwidth `B` in a
chirp time `T`, so the slope is

```
K = B / T
```

For a target at range `R`, the round-trip delay `tau = 2R/c` produces a beat
frequency proportional to range:

```
f_b = K * tau = 2 R K / c        ->        R = c f_b / (2 K)
```

A target moving with radial velocity `v` (positive = approaching) changes the
range between chirps, which adds a slow-time Doppler frequency

```
f_d = 2 v / lambda,              lambda = c / f0
```

With fast-time sample index `m` (`t_m = m / fs`), chirp index `n` (`t_n = n T`)
and constant phase `phi`, the simulated beat signal is

```
s[n, m] = A * exp(j * 2*pi * (f_b * t_m + f_d * t_n) + j * phi)
```

The simulator sums this phasor over all targets and optionally adds circular
complex Gaussian noise whose RMS magnitude is `sigma`. Each I/Q component has
standard deviation `sigma / sqrt(2)`, so `mean(|n|^2) = sigma^2`; `sigma` is
not a per-component standard deviation.

### Range FFT

Each chirp is multiplied by a window (Blackman by default) and zero-padded to
`N_r` points before the FFT. If `num_samples` is set below the ADC's
`samples_per_chirp`, only that many fast-time samples are synthesised and
processed (`samples_used`); the simulator and the range FFT share the same
length. For complex sampling the unambiguous beat band is `[0, fs)`, hence

```
R_max = c * fs / (2 K)
```

Three range scales matter, and only the middle one is the true resolution of
the processed data:

- **Nominal resolution** `Delta R_nom = c / (2 B)` — what the full swept
  bandwidth could deliver if the ADC observed the whole chirp. This is exposed
  as `nominal_range_resolution_m` and does not depend on `num_samples`.
- **Observed (effective) resolution** `Delta R = c / (2 B_obs)` with
  `B_obs = K * samples_used / fs`. If `num_samples` truncates the chirp, the
  processed band is narrower, so the resolution is coarser:
  `Delta R = Delta R_nom * samples_per_chirp / samples_used`. `RadarConfig`
  reports this as `range_resolution_m`.
- **Bin spacing** `range_bin_spacing_m = R_max / N_r` — FFT bin `k` maps to
  `R_k = k * R_max / N_r`. Zero-padding shrinks this grid step but does not
  improve the physical resolution; it only interpolates the spectrum onto a
  finer grid, which helps the peak interpolator and the CFAR grid.

With the default configuration `samples_used == samples_per_chirp`, so the
observed resolution equals the nominal `0.150 m`. At `num_samples=200` (half
the chirp) the observed bandwidth halves and the reported resolution doubles to
`0.300 m`.

### Doppler FFT

For every range bin, the slow-time samples are windowed (Hann by default) and
transformed with an `N_d`-point FFT, then `fftshift`ed so that zero velocity is
centred:

```
Delta v = lambda / (2 * N * T)
v_max   = lambda / (4 T)
```

The result is a complex range-Doppler cube; its squared magnitude, normalised
to the strongest cell, is the map shown in the figures.

### 2D CA-CFAR

For each cell under test, the detector averages the power in a rectangular
training ring, excluding a guard band around the cell. With `N` training cells
the cell-averaging threshold multiplier for a design false-alarm probability
`Pfa` is

```
alpha = N * (Pfa^(-1/N) - 1)
Pfa   = (1 + alpha / N)^(-N)
```

and a cell is declared a detection when `P > alpha * mean(training)`. The
default geometry is 8 guard / 8 training cells in range and 3 / 5 in Doppler
(`N = 442`, `alpha ~= 14` for `Pfa = 1e-6`). Box sums are computed from an
integral image, and cells without a complete window are not tested.

The wide range guard band is deliberate: a strong target's window mainlobe
must not leak into the noise estimate, and a low-sidelobe Blackman window keeps
its sidelobes below the CFAR threshold.

### Clustering and association

The CFAR mask is labelled with 8-connectivity. Each component becomes one
detection; components smaller than `min_cluster_size` or peaking less than
`min_snr_db` above the map median are discarded. The peak bin is refined by
fitting a parabola to the three log-power samples around it:

```
delta = 0.5 * (y[-1] - y[+1]) / (y[-1] - 2 y[0] + y[+1])    in [-0.5, 0.5]
```

Detections are then matched to the ground truth greedily: all pairs inside the
range and velocity gates are ranked by a normalised squared distance and
accepted one-to-one. This is an evaluation step, not a tracker.

## Project structure

```
fmcw-radar-dsp/
├── .github/workflows/ci.yml     # tests + demo on GitHub Actions
├── docs/                        # generated figures used in this README
├── src/fmcw_radar/
│   ├── config.py                # RadarConfig and derived quantities
│   ├── waveform.py              # Target and beat-signal simulation
│   ├── processing.py            # windows, range/Doppler FFT, RD map
│   ├── cfar.py                  # 2D CA-CFAR with integral image
│   ├── detection.py             # clustering, interpolation, association
│   ├── pipeline.py              # end-to-end scene processing
│   ├── plotting.py              # headless Matplotlib figures
│   └── cli.py                   # command-line demo
├── tests/                       # unit and end-to-end tests
├── pyproject.toml
└── uv.lock
```

## Installation

[uv](https://docs.astral.sh/uv/) manages the environment and fetches Python
3.12 locally; no global Python packages are needed.

```bash
cd fmcw-radar-dsp
uv sync
```

This creates `.venv/` from `uv.lock` and installs the package in editable mode.

## Usage

Run the demo (tables + figures written to `docs/`):

```bash
uv run fmcw-radar-demo
```

Useful options:

```bash
uv run fmcw-radar-demo --seed 11 --noise 0.08      # different noise realisation
uv run fmcw-radar-demo --pfa 1e-5 --no-plot        # looser CFAR, no PNGs
uv run fmcw-radar-demo --json                      # machine-readable result
uv run python -m fmcw_radar --no-plot              # same entry point
```

The process exits with status 1 if any truth target is missed or any false
alarm survives clustering, which makes the demo usable as a smoke test.

Programmatic use:

```python
from fmcw_radar import RadarConfig, Target, run_pipeline

result = run_pipeline(
    cfg=RadarConfig(bandwidth_hz=2e9),
    targets=(Target(range_m=20.0, velocity_mps=-4.0),),
    noise_std=0.05,
    seed=1,
)
print(result.detections, result.association.max_range_error_m)
```

## Sample output

Real output of `uv run fmcw-radar-demo` on the default scene:

```
FMCW radar DSP demo
===================

Radar settings
  carrier frequency              77.00 GHz
  swept bandwidth                 1.00 GHz
  chirp time                      40.00 us
  chirps per frame                     128
  ADC sample rate                10.00 MHz
  samples per chirp                    400

Derived performance
  chirp slope                 25.00 MHz/us
  range resolution                 0.150 m
  maximum range                    59.96 m
  velocity resolution            0.380 m/s
  maximum velocity               24.33 m/s
  range-Doppler map         512 x 128 bins

Ground truth (4 point targets)
  #   range (m)  velocity (m/s)   amplitude
  1       18.00            7.50        1.00
  2       25.00          -12.00        0.65
  3       40.00            2.00        0.45
  4       52.00           -5.00        0.30

CFAR detections (4)
  #   range (m)  velocity (m/s)  peak power   cells
  1       18.00            7.49      0.0 dB      27
  2       25.00          -12.00     -4.8 dB      24
  3       40.00            2.01     -7.2 dB      27
  4       52.00           -5.00     -9.9 dB      29

Truth association (4/4 targets matched)
   truth R   det R   dR (m)   truth v   det v  dv (m/s)
     18.00   18.00    -0.00      7.50    7.49     -0.01
     25.00   25.00    +0.00    -12.00  -12.00     +0.00
     40.00   40.00    -0.00      2.00    2.01     +0.01
     52.00   52.00    +0.00     -5.00   -5.00     -0.00

Summary: 4/4 targets detected, 0 false alarm(s), max range error 0.000 m, max velocity error 0.006 m/s
```

All four targets are recovered with sub-centimetre range error and a maximum
velocity error of 6 mm/s, without a single false alarm.

## Figures

The range-Doppler map with detections (white circles) and ground truth (red
crosses), next to the max-hold range profile:

![Range-Doppler map and range profile](docs/range_doppler.png)

Raw beat signal of the first chirp and the resulting range FFT:

![Beat signal and range FFT](docs/beat_signal.png)

## Testing

```bash
uv run pytest
```

Expected summary:

```
70 passed
```

The suite covers parameter validation, the analytic beat model, FFT bin
mapping and axis geometry, CFAR false-alarm behaviour on synthetic exponential
noise, clustering/interpolation edge cases, association gates, the full
end-to-end scene, the CLI and PNG generation.

CI runs `uv sync --locked`, `uv run pytest` and `uv run fmcw-radar-demo
--no-plot` on every push and pull request.

## Limitations and future work

This is a teaching model, not a radar design or signal-processing product.

- Targets are ideal point scatterers: no RCS fluctuation, antenna pattern, path
  loss, multipath, clutter or interference.
- Range migration across a frame and the range/Doppler coupling term are
  ignored; the target is assumed to stay in one range bin.
- A single transmit/receive pair means there is no angle information.
- I/Q data are ideal; ADC quantisation, phase noise, IQ imbalance and
  transmitter leakage are not modelled.
- CFAR theory assumes independent exponential noise powers. After 2D
  windowing and zero-padding the map is correlated, so the measured false
  alarm rate differs from the nominal `Pfa`; the detector is still a realistic
  illustration of the algorithm.
- Static zero-Doppler clutter is not removed.
- Truth association is a greedy evaluation helper, not a multi-target tracker.

Natural next steps: MIMO angle FFT / direction-of-arrival, MTI or clutter
removal before Doppler processing, OS/GO/SO-CFAR variants, a Kalman tracker, a
vectorised batch simulator, and an adapter for real FMCW capture files.

## References

- Texas Instruments, *The Fundamentals of Millimeter Wave Radar Sensors*
  (SPYY005A), <https://www.ti.com/lit/wp/spyy005a/spyy005a.pdf>
- Texas Instruments, *Programming Chirp Parameters in TI Radar Devices*
  (SWRA553A), <https://www.ti.com/lit/an/swra553a/swra553a.pdf>
- M. A. Richards, *Fundamentals of Radar Signal Processing*, 2nd ed.,
  McGraw-Hill, 2014 (range-Doppler processing and CFAR).

## License

MIT, copyright (c) 2026 Cem C. See [LICENSE](LICENSE).
