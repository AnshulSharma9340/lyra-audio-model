# Multi-Stage Audio Processing Model — Design Document

A from-scratch blueprint for a real-time speech enhancement engine that performs **Voice Activity Detection (VAD)**, **Acoustic Echo Cancellation (AEC)**, and **Surrounding Noise Cancellation** in a single pipeline. Reference implementation: [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet).

---

## 1. What This Model Is

A **hybrid DSP + Deep Learning pipeline** that takes a noisy microphone stream and outputs a clean voice stream in real time (target latency: <20 ms end-to-end). It operates in the **frequency domain** on full-band audio (48 kHz) and uses **Deep Filtering** — predicting complex-valued filters rather than simple gain masks — so it can fix both magnitude *and* phase of the speech signal.

**Why hybrid?** Pure DSP (e.g. NLMS) is fast but brittle. Pure neural nets are expressive but slow and struggle with shifting echo delays. Combining them gives real-time performance with quality close to large offline models.

---

## 2. Architecture: Three Stages

### Stage A — Acoustic Echo Cancellation (AEC)
Removes the loudspeaker signal that leaks back into the mic.

| Sub-step | Technique | Why |
|---|---|---|
| Linear echo removal | NLMS adaptive filter | Classical, fast, handles the bulk of the linear echo path |
| Residual echo suppression | Small neural post-filter | Cleans up non-linear distortion and room reflections the NLMS misses |

The far-end (loudspeaker) reference signal is required as a second input alongside the mic signal.

### Stage B — Voice Activity Detection (VAD)
Lightweight binary classifier (small CNN or GRU) over the spectrogram. Acts as a **gate**: if no speech is present, downstream heavy denoising is skipped, saving compute.

### Stage C — Surrounding Noise Cancellation (Deep Filtering)
The core of the model. Encoder–Decoder neural network with recurrent layers (GRU/LSTM) for temporal memory. Operates on ERB-compressed features and emits **complex filter coefficients** applied directly to the noisy spectrum.

---

## 3. The Processing Pipeline (Per Frame)

```
Mic input ──┐
            ├─► STFT ─► ERB features ─► Encoder ─► GRU ─► Decoder ─┐
Far-end ────┘                                                     │
                                                                  ▼
                                              Complex filter coefficients
                                                                  │
                                                  Apply to noisy spectrum
                                                                  │
                                                                ISTFT
                                                                  │
                                                              Overlap-add
                                                                  │
                                                            Clean output
```

### Step-by-step

**1. Framing & STFT**
Audio is sliced into 20–40 ms frames. Short-Time Fourier Transform converts each frame from the **time domain** (amplitude over time) to the **frequency domain**, producing a complex spectrogram with two parts:
- **Magnitude** — how loud each frequency is
- **Phase** — the timing/alignment of the waves

**2. ERB Feature Compression**
Frequencies are bucketed into **Equivalent Rectangular Bandwidth** bands — a perceptual scale matching how the human ear resolves pitch (fine resolution at low frequencies, coarse at high). This drops the feature dimensionality drastically while preserving everything that matters for speech.

**3. Neural Inference**
- **Encoder** — compresses features into a latent representation
- **Recurrent layers (GRU)** — carry temporal state across frames so the model can distinguish a constant fan hum from a transient voice onset (also helps VAD and AEC residual modelling)
- **Decoder** — reconstructs the filter prediction

**4. Deep Filtering — the output layer**
Instead of predicting a per-bin gain mask `m(t,k)` and computing `Y = m·X`, the model predicts a small set of **complex filter taps** `h_i(t,k)` and applies them as a convolution across time within each frequency bin:

```
Y(t,k) = Σ_{i=0..N} h_i(t,k) · X(t-i, k)
```

Where `X` is the noisy spectrum, `h` is the learned filter, `Y` is the cleaned spectrum. Because `h` is complex-valued, this corrects **both magnitude and phase**, eliminating the "watery" / "robotic" artefacts typical of gain-mask methods.

**5. ISTFT + Overlap-Add**
Inverse STFT converts the cleaned spectrum back to a time-domain waveform. Adjacent frames are cross-faded (overlap-add) so there are no clicks at frame boundaries.

---

## 4. Build Roadmap

### Step 1 — Data
You cannot train this without large, varied data. Build a **dynamic mixing pipeline**:

- **Clean speech** — VCTK, LibriSpeech
- **Noise** — DEMAND, AudioSet
- **Room Impulse Responses (RIRs)** — for simulating echo and reverb

The data loader convolves clean speech with a random RIR, mixes in random noise at a randomly sampled SNR, and yields `(noisy, clean)` pairs. The noisy signal is the input; the clean signal is the ground truth.

### Step 2 — Signal Processing Layer
Python + PyTorch + `torchaudio` (or `librosa` for offline analysis). Critical constraints for real-time:

- Frame size ≈ 20 ms (e.g. 960 samples @ 48 kHz)
- All network operations must be **causal** — no peeking at future frames
- Keep STFT hop size small for low latency

### Step 3 — Model & Loss
- Encoder–Decoder with GRU bottleneck (causal)
- Output head emits complex filter coefficients
- Loss: **SI-SDR** (Scale-Invariant Signal-to-Distortion Ratio) and/or an **asymmetric spectral loss** that penalises over-suppression of speech more heavily than residual noise

### Step 4 — Inference
Forward pass: noisy frame → STFT → ERB → network → complex filter → apply to spectrum → ISTFT → overlap-add → clean frame. Whole loop must fit under ~10–20 ms for live calls.

---

## 5. Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Domain | Frequency (STFT) | Far cheaper than raw-waveform models for the same quality |
| Feature scale | ERB bands | Perceptual relevance + dimensionality reduction |
| Output type | Complex deep filter | Fixes phase as well as magnitude — natural-sounding speech |
| Temporal model | Causal GRU | Streaming-friendly, has memory, small footprint |
| Echo path | NLMS + neural post-filter | Hybrid handles linear echo cheaply and residual echo well |
| VAD role | Gate before heavy denoise | Saves compute when no one is speaking |

---

## 6. The Latency Budget

Real-time = the entire loop (framing → STFT → inference → ISTFT → overlap-add) must complete inside a single frame interval. With 20 ms frames, every component has a tight budget:

- STFT + ISTFT: ~1 ms
- ERB feature extraction: <1 ms
- Network forward pass: ~5–10 ms (this is where most engineering goes — small layer widths, quantisation, ONNX/Rust deployment)
- AEC NLMS step: ~1 ms

This is what shapes nearly every architectural choice: small network, causal layers, low feature dimensionality.

---

## 7. Next Things to Pin Down

- Pick exact frame size, hop size, and FFT size
- Decide number of ERB bands (DeepFilterNet uses 32)
- Decide filter order `N` for the deep filtering convolution (typically 2–5)
- Pick GRU hidden size — directly trades quality for latency
- Choose whether to train AEC jointly with the denoiser or as a separate stage
