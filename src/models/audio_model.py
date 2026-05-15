"""Top-level audio enhancement model — wires together every component.

Forward pass:

    mic, far_end (raw waveforms, [B, T])
        │
        ├─► (optional) NLMS-AEC ─► residual waveform
        │
        ▼
    STFT ─► linear magnitude spectrum X
        │                              \
        ▼                               \
    ERB-compress ─► [B, 2, n_bands, T']  \   (features for the network)
        │                                 \
   Encoder ─► skips                        ─► VAD logits
        │
        ▼
    Causal GRU bottleneck
        │
        ▼
   Decoder (U-Net) ─► [B, C, n_freqs, T']
        │
        ▼
  DeepFilterHead ─► complex filter h_i(t, k) (+ optional high-band gain)
        │
        ▼
  apply_deep_filter on X ─► clean spectrum Y
        │
        ▼
    ISTFT ─► clean waveform

Returns a `ModelOutput` carrying the clean waveform, the predicted spectrum,
VAD logits, and (when AEC is enabled) the AEC residual + post-filter output —
so the loss module can compute every component without re-running anything.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..signal.erb import ERBFilterBank
from ..signal.nlms import NLMS
from ..signal.stft import ISTFT, STFT
from .aec_postfilter import AECPostFilter
from .decoder import Decoder
from .deep_filter import DeepFilterHead, apply_deep_filter
from .encoder import Encoder
from .recurrent import CausalGRU
from .vad import VADHead


@dataclass
class ModelOutput:
    clean_wav: torch.Tensor               # [B, T]
    clean_spec: torch.Tensor              # [B, F, T'] complex
    noisy_spec: torch.Tensor              # [B, F, T'] complex — the input STFT
    vad_logits: torch.Tensor              # [B, T']
    aec_residual_wav: torch.Tensor | None # [B, T]
    aec_postfilter_spec: torch.Tensor | None  # [B, F, T'] complex
    high_gain: torch.Tensor | None


class AudioEnhancementModel(nn.Module):
    def __init__(
        self,
        audio_cfg: Mapping,
        model_cfg: Mapping,
        erb_cfg: Mapping,
        aec_cfg: Mapping,
        vad_cfg: Mapping,
    ) -> None:
        super().__init__()
        self.sr = audio_cfg["sample_rate"]
        self.n_fft = audio_cfg["n_fft"]
        self.hop = audio_cfg["hop_length"]
        self.n_freqs = self.n_fft // 2 + 1

        self.stft = STFT(
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=audio_cfg["win_length"],
            window=audio_cfg["window"],
        )
        self.istft = ISTFT(
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=audio_cfg["win_length"],
            window=audio_cfg["window"],
        )
        self.erb = ERBFilterBank(
            n_fft=self.n_fft,
            sample_rate=self.sr,
            n_bands=erb_cfg["n_bands"],
            fmin=erb_cfg["fmin"],
            fmax=erb_cfg["fmax"],
        )

        # Encoder consumes [magnitude, log-magnitude] on ERB bands -> 2 channels in.
        enc_cfg = model_cfg["encoder"]
        self.encoder = Encoder(
            in_channels=enc_cfg["in_channels"],
            channels=enc_cfg["channels"],
            kernel_size=tuple(enc_cfg["kernel_size"]),
            stride=tuple(enc_cfg["stride"]),
            activation=enc_cfg["activation"],
            norm=enc_cfg["norm"],
            causal=enc_cfg["causal"],
        )

        # Determine bottleneck freq dim after the encoder strides.
        stride_f = enc_cfg["stride"][0]
        layers = len(enc_cfg["channels"])
        bottleneck_f = max(1, erb_cfg["n_bands"] // (stride_f ** layers))

        rnn_cfg = model_cfg["recurrent"]
        self.recurrent = CausalGRU(
            in_channels=self.encoder.out_channels,
            freq_bins=bottleneck_f,
            hidden_size=rnn_cfg["hidden_size"],
            num_layers=rnn_cfg["num_layers"],
            dropout=rnn_cfg["dropout"],
            rnn_type=rnn_cfg["type"],
        )

        self.vad = VADHead(
            in_channels=self.encoder.out_channels,
            freq_bins=bottleneck_f,
            hidden_size=model_cfg["vad_head"]["hidden_size"],
            dropout=model_cfg["vad_head"]["dropout"],
        )

        dec_cfg = model_cfg["decoder"]
        self.decoder = Decoder(
            in_channels=self.encoder.out_channels,
            channels=dec_cfg["channels"],
            kernel_size=tuple(dec_cfg["kernel_size"]),
            stride=tuple(dec_cfg["stride"]),
            activation=dec_cfg["activation"],
            skip_connections=dec_cfg["skip_connections"],
        )

        # Decoder ends with channels[-1] features over `n_bands` (approx) — we
        # broadcast back to the linear-FFT grid via a 1x1 conv before the head.
        df_cfg = model_cfg["deep_filter_head"]
        self.to_fft = nn.Conv2d(self.decoder.out_channels, self.decoder.out_channels, kernel_size=1)
        self.deep_filter_head = DeepFilterHead(
            in_channels=self.decoder.out_channels,
            n_fft=self.n_fft,
            order=df_cfg["order"],
            n_freqs_low=df_cfg["n_freqs_low"],
            upper_band_gain=df_cfg["upper_band_gain"],
        )

        self.aec_enabled = aec_cfg["enabled"]
        if self.aec_enabled:
            self.nlms = NLMS(
                filter_length=aec_cfg["nlms"]["filter_length"],
                step_size=aec_cfg["nlms"]["step_size"],
                regularization=aec_cfg["nlms"]["regularization"],
            )
            self.aec_postfilter = AECPostFilter(
                in_channels=model_cfg["aec_postfilter"]["in_channels"],
                hidden_size=model_cfg["aec_postfilter"]["hidden_size"],
                n_freqs=self.n_freqs,
            )
        else:
            self.nlms = None
            self.aec_postfilter = None

        self.vad_threshold = vad_cfg["threshold"]
        self.vad_enabled = vad_cfg["enabled"]

    # ---------- forward sub-stages -------------------------------------------

    def _erb_features(self, spec: torch.Tensor) -> torch.Tensor:
        mag = spec.abs()
        erb_mag = self.erb.to_erb(mag)                          # [B, K, T]
        erb_log = torch.log(erb_mag.clamp(min=1.0e-5))
        feat = torch.stack([erb_mag, erb_log], dim=1)           # [B, 2, K, T]
        return feat

    def _broadcast_decoder_to_fft(self, dec_out: torch.Tensor) -> torch.Tensor:
        """Decoder outputs are at ERB-band resolution. Upsample to linear FFT bins."""
        dec_out = self.to_fft(dec_out)
        return F.interpolate(dec_out, size=(self.n_freqs, dec_out.shape[-1]), mode="nearest")

    # ---------- top-level ----------------------------------------------------

    def forward(
        self,
        mic: torch.Tensor,
        far_end: torch.Tensor | None = None,
        rnn_state: torch.Tensor | None = None,
        aec_state: torch.Tensor | None = None,
    ) -> ModelOutput:
        """mic: [B, T] noisy microphone waveform. far_end: optional [B, T]."""
        B, T_samples = mic.shape

        # ----- Stage A: AEC -----
        aec_residual_wav = None
        if self.aec_enabled and far_end is not None and far_end.abs().sum() > 0:
            aec_residual_wav, _ = self.nlms(mic, far_end)
            mic_for_stage_c = aec_residual_wav
        else:
            mic_for_stage_c = mic

        noisy_spec = self.stft(mic_for_stage_c)                 # [B, F, T']

        # ----- AEC neural post-filter (operates on STFT) -----
        aec_post_spec = None
        if self.aec_enabled and far_end is not None and far_end.abs().sum() > 0:
            far_spec = self.stft(far_end)
            # NLMS doesn't expose its echo estimate directly here, so use mic - residual
            # as the implied echo (cheap, good enough for the post-filter features).
            mic_spec_pre = self.stft(mic)
            echo_estimate = mic_spec_pre - noisy_spec
            aec_post_spec, _ = self.aec_postfilter(
                noisy_spec, far_spec, echo_estimate, state=aec_state
            )
            noisy_spec_for_net = aec_post_spec
        else:
            noisy_spec_for_net = noisy_spec

        # ----- Stage C: neural denoiser -----
        erb_feat = self._erb_features(noisy_spec_for_net)
        enc_out, skips = self.encoder(erb_feat)
        rnn_out, _ = self.recurrent(enc_out, rnn_state)
        vad_logits = self.vad(rnn_out)
        dec_out = self.decoder(rnn_out, skips)
        dec_out = self._broadcast_decoder_to_fft(dec_out)
        df = self.deep_filter_head(dec_out)

        # ----- apply the filter to whichever spectrum is the model's input -----
        clean_spec = apply_deep_filter(
            noisy_spec_for_net,
            df["low_filter"],
            df["high_gain"],
            n_freqs_low=self.deep_filter_head.n_freqs_low,
        )

        # ----- optional VAD gate at inference -----
        if not self.training and self.vad_enabled:
            vad_prob = torch.sigmoid(vad_logits).unsqueeze(1)         # [B, 1, T']
            # Soft gate: blend cleaned spec with input spec when prob is low.
            gate = vad_prob.clamp(0.0, 1.0)
            clean_spec = clean_spec * gate + noisy_spec_for_net * (1.0 - gate)

        clean_wav = self.istft(clean_spec, length=T_samples)

        return ModelOutput(
            clean_wav=clean_wav,
            clean_spec=clean_spec,
            noisy_spec=noisy_spec,
            vad_logits=vad_logits,
            aec_residual_wav=aec_residual_wav,
            aec_postfilter_spec=aec_post_spec,
            high_gain=df["high_gain"],
        )


def build_model(cfg: Mapping) -> AudioEnhancementModel:
    return AudioEnhancementModel(
        audio_cfg=cfg["audio"],
        model_cfg=cfg["model"],
        erb_cfg=cfg["erb"],
        aec_cfg=cfg["aec"],
        vad_cfg=cfg["vad"],
    )
