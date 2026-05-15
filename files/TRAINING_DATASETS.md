# Training Datasets

Datasets needed to train the multi-stage audio model (denoise + VAD + AEC). Grouped by role in the pipeline. All listed datasets are publicly available for research; double-check the license terms before any commercial use.

---

## 1. Clean Speech (target / ground-truth)




| Dataset | Size | Sample rate | Notes |
|---|---|---|---|
| **LibriSpeech** | ~1000 hrs English | 16 kHz | Audiobook reads; very large, clean, diverse speakers. The default starter set. |
| **VCTK** | ~44 hrs, 110 speakers | 48 kHz | Studio-quality, multi-accent English. Best match for a 48 kHz full-band model. |
| **DNS Challenge — Read Speech** | ~750 hrs | 16/48 kHz | Microsoft DNS Challenge clean set — already curated for denoising research. |
| **Common Voice (Mozilla)** | 1000s of hrs, many languages | 48 kHz | Crowdsourced; quality varies — filter by upvotes. Good for multilingual coverage. |
| **LibriTTS** | ~585 hrs | 24 kHz | LibriSpeech re-curated for TTS — cleaner, with punctuation/text alignment. |
| **AISHELL-3** | ~85 hrs Mandarin | 44.1 kHz | If non-English coverage matters. |

**Recommendation:** start with **VCTK + DNS Challenge clean** at 48 kHz. Add LibriSpeech (upsampled or downsampled depending on pipeline) for scale.

---

## 2. Noise (interferers)

Mixed into the clean speech at random SNRs. Cover stationary noise (fans, traffic), non-stationary (keyboard, dog bark), and music.

| Dataset | Size | Notes |
|---|---|---|
| **DEMAND** | 18 environments × 16 channels | High-quality real-world environmental recordings (kitchen, café, traffic, etc.). |
| **DNS Challenge — Noise** | ~180 hrs | Curated noise set bundled with the DNS Challenge — broad coverage. |
| **AudioSet** | ~2M YouTube clips, 632 classes | Google's huge weakly-labelled set. Filter classes to exclude speech; use as a long tail. |
| **MUSAN** | ~109 hrs | Music + speech + noise; the noise portion is widely used in ASR robustness work. |
| **FSD50K** | 51k clips, 200 classes (Freesound) | CC-licensed, well-labelled. Good replacement for AudioSet if you need clear licensing. |
| **ESC-50** | 2k clips, 50 classes | Small but well-balanced — useful for quick sanity checks. |
| **UrbanSound8K** | 8732 clips, 10 urban classes | Sirens, drilling, street music — good for urban scenarios. |

**Recommendation:** **DNS Challenge noise + DEMAND** as the core; mix in **FSD50K** for tail diversity.

---

## 3. Room Impulse Responses (RIRs)

Convolved with clean speech to simulate reverb / room acoustics, and used to generate the echo path for AEC training.

| Dataset | Size | Notes |
|---|---|---|
| **OpenSLR SLR28 — RIRs and Noises** | ~60k simulated + real RIRs | The de-facto standard. Bundles real RIRs + isotropic noise. |
| **BUT ReverbDB** | Real RIRs from 9 rooms | High-quality real-room measurements; useful for evaluation. |
| **MIT IR Survey** | 271 real-room IRs | Diverse spaces; smaller but real. |
| **ACE Challenge** | Real RIRs + noise | Originally for reverberation parameter estimation. |
| **Pyroomacoustics (generator)** | Unlimited synthetic | Python library that generates RIRs via image-source method. Use for on-the-fly augmentation. |

**Recommendation:** **OpenSLR SLR28** as the static corpus + **pyroomacoustics** for unlimited synthetic variation in the data loader.

---

## 4. Acoustic Echo Cancellation (AEC) Data

For AEC training you need **(far-end reference, mic signal with echo, clean near-end)** triplets.

| Dataset | Size | Notes |
|---|---|---|
| **Microsoft AEC Challenge dataset** | ~500 hrs real + synthetic | The standard for modern AEC research. Includes both real recordings (with device non-linearities, double-talk) and synthetic data. Strongly recommended. |
| **ICASSP AEC Challenge synthetic set** | Bundled with above | Useful for controlled ablations. |

If you only have clean speech + RIRs, you can **synthesise** AEC data yourself: convolve far-end audio with an RIR to create the echo, add it to the near-end mic signal, optionally add a non-linear loudspeaker model. But real recordings are essential for evaluating residual echo and double-talk performance.

---

## 5. VAD Data

VAD can largely be trained from the denoising data (label = "speech present in this frame"). If you want a dedicated VAD set:

| Dataset | Notes |
|---|---|
| **AVA-Speech** | YouTube clips with per-frame speech / no-speech / speech-with-noise labels. The standard VAD benchmark. |
| **DNS Challenge** | Has frame-level VAD labels you can derive from the clean speech track. |

For most pipelines, VAD labels are generated **on the fly** from the clean speech amplitude — no separate dataset required.

---

## 6. Evaluation / Test Sets (held out, never trained on)

Reserve these for measuring quality. Do not let any of these leak into training.

| Dataset | Used for |
|---|---|
| **DNS Challenge blind test set** | PESQ, STOI, DNSMOS on real device recordings |
| **VCTK test split** | Clean reference quality |
| **AEC Challenge blind test set** | ERLE, double-talk performance |
| **CHiME-4 / CHiME-6** | Real noisy speech in challenging acoustic conditions |

---

## 7. Storage / Compute Budget (rough)

| Component | Approx disk |
|---|---|
| LibriSpeech (16 kHz FLAC) | ~60 GB |
| DNS Challenge full | ~500 GB |
| VCTK | ~10 GB |
| AudioSet (subset, downloaded) | 100s of GB depending on filter |
| OpenSLR SLR28 | ~50 GB |
| AEC Challenge | ~300 GB |

Plan for **~1 TB** of staging space for a comfortable training setup, or stream from a remote bucket and cache locally.

---

## 8. Recommended Starting Bundle

If you want the smallest viable training set to get a working v0:

- **Clean:** VCTK (full) + LibriSpeech `train-clean-100` (~100 hrs)
- **Noise:** DEMAND + DNS noise subset
- **RIRs:** OpenSLR SLR28
- **AEC:** AEC Challenge synthetic subset
- **Eval:** VCTK test + DNS blind test

This bundle is ~150 GB and trains a credible v0 model on a single A100 in a few days.
