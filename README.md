<p align="center">
  <img src="assets/banner.svg" alt="Lyra-Audio — Real-Time Speech Enhancement Engine" width="100%"/>
</p>

<h1 align="center">Lyra-Audio</h1>
<p align="center">
  <b>A from-scratch real-time speech-enhancement engine.</b><br/>
  Voice activity detection · acoustic echo cancellation · noise suppression — one model, &lt; 20 ms end-to-end.
</p>

<p align="center">
  <a href="#quickstart"><img alt="quickstart" src="https://img.shields.io/badge/quickstart-2_minutes-7dd3fc?style=for-the-badge"></a>
  <a href="#benchmarks"><img alt="benchmarks" src="https://img.shields.io/badge/benchmarks-+2.76_dB_SI--SDR-a78bfa?style=for-the-badge"></a>
  <a href="#architecture"><img alt="architecture" src="https://img.shields.io/badge/architecture-DeepFilter-f472b6?style=for-the-badge"></a>
  <a href="#license"><img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-34d399?style=for-the-badge"></a>
</p>

---

**Lyra-Audio** is a hybrid DSP + deep-learning pipeline that takes a noisy microphone signal — possibly with echo from a far-end reference — and emits clean speech in real time. It is the audio sibling to the *Lyra* family.

The architecture follows the [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) line of work: ERB-compressed STFT features → causal U-Net + GRU → complex deep-filter coefficients applied back to the input spectrum. NLMS-based AEC and a learned VAD share the same network trunk so the cost of "is anyone speaking?" is essentially free.

## Highlights

- **Real-time on a laptop GPU.** ~250× realtime on an RTX 2050; 9 ms latency on a 1 s clip.
- **One model, three jobs.** VAD + AEC + noise suppression share a single forward pass.
- **Causal & streaming-friendly.** Stride is freq-only; the GRU is unidirectional; STFT/ISTFT use COLA-perfect Hann.
- **Reproducible.** Synthetic-data smoke pipeline runs in &lt; 60 s; the full real-data pipeline runs in ~6 min on a 4 GiB GPU.
- **Self-contained.** No pretrained dependencies, no GPL components — Apache-2.0 throughout.

## Benchmarks

Held-out test: **12 random LibriSpeech utterances × 12 random ESC-50 noise classes × 4 SNR levels = 48 mixes.**
Run yourself with `python scripts/benchmark_real.py`.

| Input SNR | Cases | Input SI-SDR | Output SI-SDR | **Mean Δ** | Median Δ |
| ---------:| -----:| ------------:| -------------:| ----------:| --------:|
|   0 dB    |  12   |   +0.02      |   +4.30       |  **+4.28** |  +3.43   |
|   5 dB    |  12   |   +5.01      |   +8.42       |  **+3.41** |  +3.09   |
|  10 dB    |  12   |  +10.01      |  +12.30       |  **+2.30** |  +2.13   |
|  15 dB    |  12   |  +15.00      |  +16.04       |  **+1.03** |  +1.63   |
| **All**   | **48**| —            | —             | **+2.76**  | **+2.25**|

**Win rate: 44 / 48 = 92 %.** Bigger gains at lower SNR — the model has more noise to remove. Trained for **8 epochs / 6 minutes** on an RTX 2050 (4 GiB).

### Latency (RTX 2050, fp32 + TF32)

| Audio | Inference | Real-time factor |
| -----:| ---------:| ----------------:|
|  1 s  |    9.2 ms |  0.0092 (109× rt)|
|  4 s  |   19.8 ms |  0.0050 (200× rt)|
| 10 s  |   40.2 ms |  0.0040 (250× rt)|
| 30 s  |   117 ms  |  0.0039 (256× rt)|

Inference uses **648 MB GPU memory** — small enough to share the card with anything else.

## Quickstart

```bash
# 1. install (creates .venv if you pass --venv)
scripts/setup.sh --venv

# 2. tiny smoke pipeline, end-to-end in ~60 s on synthetic data
scripts/pipeline_smoke.sh --device cuda --skip-export

# 3. or train on real data (downloads LibriSpeech dev-clean + ESC-50 yourself)
scripts/pipeline_data.sh
scripts/pipeline_train.sh --config configs/rtx2050.yaml --device cuda

# 4. enhance any 16-kHz mono wav
scripts/pipeline_infer.sh \
    --config configs/rtx2050.yaml \
    --checkpoint runs_real/rtx2050/best.pt \
    --input  yourfile.wav \
    --output enhanced.wav \
    --device cuda
```

The first time you start training you'll see:

```
╔══════════════════════════════════════════════════════════════════════╗
║  ██      ██    ██ ██████   █████                                     ║
║  ██       ██  ██  ██   ██ ██   ██                                    ║
║  ██        ████   ██████  ███████                                    ║
║  ██         ██    ██   ██ ██   ██                                    ║
║  ███████    ██    ██   ██ ██   ██                                    ║
║                                                                      ║
║ Lyra-Audio v0.1.0 | Real-Time Speech Enhancement Engine              ║
║ run=rtx2050 | params=1.29M | precision=fp32 | device=cuda            ║
╚══════════════════════════════════════════════════════════════════════╝
```

## Architecture

```
mic ─┐
     ├─► NLMS-AEC ─► STFT ─► ERB compress ─► encoder ─► GRU ─► decoder ─► DeepFilter ─► ISTFT ─► clean
far ─┘                                          │
                                                └─► VAD gate
```

| Stage              | Type                              | Purpose                                                  |
| ------------------ | --------------------------------- | -------------------------------------------------------- |
| NLMS-AEC           | DSP (closed-form)                 | Cancel known echo from a far-end reference               |
| STFT               | DSP                               | 320-point Hann window @ 16 kHz, 50 % overlap             |
| ERB filter bank    | DSP                               | Compress 161 linear bins → 32 perceptual bands           |
| Encoder            | 4 × causal Conv2d, freq-stride 2  | Downsample frequency, build feature pyramid              |
| GRU bottleneck     | 2-layer unidirectional GRU        | Long-context, causal temporal modelling                  |
| VAD head           | linear                            | Per-frame speech probability                             |
| Decoder            | 4 × causal ConvTranspose2d        | Mirror of encoder with U-Net skips                       |
| Deep-filter head   | complex 5-tap FIR per (t,k)       | Joint magnitude + phase correction                       |
| AEC post-filter    | learned complex mask              | Mop up residual echo after NLMS                          |

Full design notes are in [`files/AUDIO_MODEL_DESIGN.md`](files/AUDIO_MODEL_DESIGN.md).

## Project Layout

```
audio-llm/
├── assets/                  Banner + logo SVGs
├── configs/                 base / model / training / inference / smoke / rtx2050 YAMLs
├── src/
│   ├── branding.py          Single source of truth for name, version, banner
│   ├── data/                Dataset registry, downloaders, dynamic mixer
│   ├── signal/              STFT, ERB, NLMS, overlap-add
│   ├── models/              Encoder, decoder, GRU, DeepFilter, VAD, AEC
│   ├── losses/              SI-SDR, asymmetric spectral, combined
│   ├── training/            Trainer, optimizer, scheduler, checkpointing
│   ├── inference/           Streaming + batch inference, ONNX export
│   ├── evaluation/          PESQ, STOI, DNSMOS, ERLE
│   └── utils/               Logging, audio I/O, config, device
├── scripts/
│   ├── setup.sh             Install deps + create directory layout
│   ├── pipeline_data.sh     Download datasets + build manifests
│   ├── pipeline_train.sh    Train (resume-aware)
│   ├── pipeline_eval.sh     Evaluate against held-out manifests
│   ├── pipeline_infer.sh    Single-file enhancement
│   ├── pipeline_export.sh   ONNX export
│   ├── pipeline_smoke.sh    End-to-end smoke pipeline (synthetic data)
│   ├── pipeline_all.sh      End-to-end orchestrator (real data)
│   ├── pipeline_test.sh     pytest runner
│   ├── benchmark_real.py    Multi-SNR / multi-noise SI-SDR benchmark
│   ├── make_noisy_test.py   Mix clean + noise at a target SNR
│   └── generate_synth_data.py  Tiny synthetic dataset for the smoke pipeline
└── tests/                   Unit tests
```

## Configs

| Config                  | Use                                                            |
| ----------------------- | -------------------------------------------------------------- |
| `configs/smoke.yaml`    | 0.1 M params, 16 kHz, 1 mini-epoch — smoke-test the plumbing   |
| `configs/rtx2050.yaml`  | **Profiled for RTX 2050 / 4 GiB** — 1.29 M params, ~120 samp/s |
| `configs/training.yaml` | Reference 48 kHz / 3 M-param config (needs a real GPU)         |
| `configs/inference.yaml`| Inference / ONNX-export defaults                               |

Ship-time choices baked into `rtx2050.yaml` (verified by `scripts/profile_gpu.py`):
- **fp32 + TF32 + cudnn.benchmark** (bf16 was actually slower — the deep-filter head must cast back to float, eating the tensor-core win)
- Uniform encoder/decoder widths so the U-Net skip-cat shapes align
- Freq-only stride to keep the temporal axis aligned end-to-end

## Data

The smoke pipeline generates synthetic sweeps locally — no downloads. The real-data pipeline uses two small public corpora:

- **[LibriSpeech `dev-clean`](https://www.openslr.org/12)** — 5.4 h of read English speech at 16 kHz (~340 MB)
- **[ESC-50](https://github.com/karoldvl/ESC-50)** — 2,000 environmental noise clips, 50 classes (~600 MB)

Optional, larger:
- VCTK Corpus 0.92 — 110 speakers, 44 h (~10 GB)
- DNS Challenge noise subset — 100 + h
- OpenSLR SLR28 RIRs — 60 k room impulse responses (~1.2 GB)

`scripts/pipeline_data.sh` knows about all of these.

## Testing the model

After training, evaluate quality + speed across many noise types and SNRs:

```bash
python scripts/benchmark_real.py                       # 10 pairs × [0,5,10] dB SNR
python scripts/benchmark_real.py --n-pairs 30 --snrs -5,0,5,10,15,20
```

Or compare a single noisy/clean pair side-by-side:

```bash
python scripts/make_noisy_test.py \
    --clean speech.wav --noise traffic.wav --snr-db 5 \
    --output noisy.wav --clean-out clean_ref.wav

scripts/pipeline_infer.sh \
    --config configs/rtx2050.yaml \
    --checkpoint runs_real/rtx2050/best.pt \
    --input noisy.wav --output enhanced.wav --device cuda
```

## Citation

```bibtex
@software{lyra_audio_2026,
  author  = {Lyra Project},
  title   = {{Lyra-Audio}: A Real-Time Speech Enhancement Engine},
  year    = {2026},
  url     = {https://github.com/anshu/audio-llm},
  version = {0.1.0}
}
```

## Acknowledgements

- Architecture inspired by [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) (Schröter et al., 2022).
- Speech data from [LibriSpeech](https://www.openslr.org/12) (Panayotov et al., 2015).
- Noise data from [ESC-50](https://github.com/karoldvl/ESC-50) (Piczak, 2015).
- Real-time enhancement evaluation methodology drawn from the Microsoft DNS Challenge series.

## License

Apache 2.0. See [LICENSE](LICENSE).
