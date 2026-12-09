"""Emuru model wrapper (Pippi et al., CVPR 2025, ``blowing-up-groundhogs/emuru``).

Architecture: a T5-Large encoder-decoder (~705M parameters) over the ByT5 UTF-8
byte tokenizer, autoregressively predicting latent columns of a 1-channel
handwriting AutoencoderKL with 8x spatial compression. Style is supplied as a
prefix: the VAE latents of a reference strip plus its transcription.

This module imports torch, diffusers and transformers at import time; import it
lazily from code paths that must stay light (the desktop backend, the CLI help).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from einops import repeat
from einops.layers.torch import Rearrange
from huggingface_hub import hf_hub_download
from PIL import Image, ImageFont
from safetensors.torch import load_file
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from .config import EMURU_REPO_ID

STRIP_HEIGHT = 64


def load_font(size: int = 15) -> ImageFont.ImageFont:
    """Load a Unicode-capable TrueType font for diagnostic sheets (falls back to PIL's default)."""
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def trim_x_u8(arr_u8: np.ndarray) -> np.ndarray:
    """Trim empty columns left and right of a grayscale strip (keeps a 3-4 px margin)."""
    ink = 255 - arr_u8
    xs = np.where((ink > 32).sum(axis=0) >= 2)[0]
    if xs.size < 2:
        xs = np.where(ink.max(axis=0) > 24)[0]
    if xs.size < 2:
        return arr_u8
    x0 = max(0, int(xs[0]) - 3)
    x1 = min(arr_u8.shape[1], int(xs[-1]) + 4)
    return arr_u8[:, x0:x1]


def enhance_ink_64(
    arr_u8: np.ndarray,
    scale_boost: float = 1.18,
    trim_x: bool = True,
    ink_gamma: float = 0.80,
    ink_gain: float = 1.14,
) -> np.ndarray:
    """Prepare a 64 px grayscale strip for the 1-channel VAE.

    Keeps letter-height proportions, gently zooms small writing (clamped so
    ascenders and descenders never clip) and lifts thin scanned ink to solid
    strokes so the VAE encodes and decodes unbroken lines.
    """
    arr = arr_u8
    if trim_x:
        ink = 255 - arr
        xs = np.where(ink.max(axis=0) > 28)[0]
        if xs.size >= 2:
            x0 = max(0, int(xs[0]) - 4)
            x1 = min(arr.shape[1], int(xs[-1]) + 5)
            arr = arr[:, x0:x1]

    if scale_boost > 1.01:
        ink = 255 - arr
        ys = np.where(ink.max(axis=1) > 32)[0]
        if ys.size >= 4:
            span_y = int(ys[-1] - ys[0] + 1)
            eff_scale = min(scale_boost, 58.0 / max(1, span_y))
            if eff_scale > 1.02:
                y_mid = 0.5 * (ys[0] + ys[-1])
                crop = arr[max(0, int(ys[0]) - 2) : min(STRIP_HEIGHT, int(ys[-1]) + 3), :]
                ch, cw = crop.shape
                nh = min(60, max(8, int(round(ch * eff_scale))))
                nw = max(8, int(round(cw * eff_scale)))
                rs = np.array(Image.fromarray(crop).resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
                out = np.full((STRIP_HEIGHT, nw), 255, dtype=np.uint8)
                dy_rel = int(round((y_mid - 32.0) * eff_scale))
                y0 = max(0, min(STRIP_HEIGHT - nh, (STRIP_HEIGHT - nh) // 2 + dy_rel))
                out[y0 : y0 + nh, :] = rs
                arr = out

    f = (255.0 - arr.astype(np.float32)) / 255.0
    f = np.clip((f ** ink_gamma) * ink_gain, 0.0, 1.0)
    f = np.where(f < 0.06, 0.0, f)
    return np.clip((1.0 - f) * 255.0, 0, 255).astype(np.uint8)


def strip_to_tensor(arr_u8: np.ndarray, pad_extra: int = 16, *, round_up: bool = False) -> torch.Tensor:
    """64 px uint8 strip -> ``[3, 64, W8]`` float tensor in ``[-1, 1]`` (width padded to a multiple of 8)."""
    if arr_u8.shape[0] != STRIP_HEIGHT:
        h, w = arr_u8.shape
        nw = max(8, int(round(w * STRIP_HEIGHT / float(max(1, h)))))
        arr_u8 = np.array(Image.fromarray(arr_u8).resize((nw, STRIP_HEIGHT), Image.Resampling.LANCZOS), dtype=np.uint8)
    w = arr_u8.shape[1]
    if round_up:
        pad_w = max(8, ((w + max(0, pad_extra) + 7) // 8) * 8)
    else:
        pad_w = max(8, ((w + max(0, pad_extra)) // 8) * 8)
        if pad_w < w:
            pad_w = ((w + 7) // 8) * 8
    full = np.full((STRIP_HEIGHT, pad_w), 255, dtype=np.uint8)
    full[:, :w] = arr_u8
    arr_f = (full.astype(np.float32) / 127.5) - 1.0
    return torch.from_numpy(arr_f).unsqueeze(0).repeat(3, 1, 1)


def make_style_tensor(img_path: Path, device: torch.device | str = "cpu", scale_boost: float = 1.22) -> torch.Tensor:
    """Load a style reference image as a ready-to-encode ``[3, 64, W]`` tensor."""
    with Image.open(img_path) as im:
        arr = enhance_ink_64(np.array(im.convert("L"), dtype=np.uint8), scale_boost=scale_boost, trim_x=True)
    return strip_to_tensor(arr).to(device)


def collate_emuru(batch):
    """Collate ``(image[3,64,W], text, raw_w)`` samples into a right-padded batch."""
    max_w = ((max(x[0].shape[2] for x in batch) + 7) // 8) * 8
    B = len(batch)
    imgs = torch.ones((B, 3, STRIP_HEIGHT, max_w), dtype=torch.float32)
    texts, raw_ws = [], []
    for i, (im, txt, rw) in enumerate(batch):
        imgs[i, :, :, : im.shape[2]] = im
        texts.append(txt)
        raw_ws.append(rw)
    return imgs, texts, raw_ws


class EmuruModel(nn.Module):
    """Version-agnostic loader and runner for the Emuru checkpoint on the Hugging Face Hub.

    ``load_pretrained_t5=False`` builds the architecture without downloading the
    pretrained T5 weights (use it when a fine-tuned checkpoint is loaded next).
    """

    def __init__(self, repo: str = EMURU_REPO_ID, load_pretrained_t5: bool = True) -> None:
        super().__init__()
        cfg = json.loads(Path(hf_hub_download(repo, "config.json")).read_text(encoding="utf-8"))
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_name_or_path"])
        t5_cfg = T5Config.from_pretrained(cfg["t5_name_or_path"])
        t5_cfg.vocab_size = len(self.tokenizer)
        self.T5 = T5ForConditionalGeneration(t5_cfg)
        self.T5.lm_head = nn.Identity()
        self.sos = nn.Embedding(1, t5_cfg.d_model)
        vae_latent_size = 8 * cfg["vae_channels"] * cfg["slices_per_query"]
        self.vae_to_t5 = nn.Linear(vae_latent_size, t5_cfg.d_model)
        self.t5_to_vae = nn.Linear(t5_cfg.d_model, vae_latent_size, bias=False)
        self.padding_token = nn.Parameter(torch.empty((1, vae_latent_size)), requires_grad=False)
        self.padding_token_threshold = nn.Parameter(torch.empty(1), requires_grad=False)
        self.query_rearrange = Rearrange("b c h (w q) -> b w (q c h)", q=cfg["slices_per_query"])
        self.z_rearrange = Rearrange("b w (q c h) -> b c h (w q)", c=cfg["vae_channels"], q=cfg["slices_per_query"])
        self.vae = AutoencoderKL.from_pretrained(cfg["vae_name_or_path"])

        if load_pretrained_t5:
            sd = load_file(hf_hub_download(repo, "model.safetensors"))
            self.load_state_dict(sd, strict=False)
        self._tie_t5_embeddings()
        self.freeze_vae()

    def _tie_t5_embeddings(self) -> None:
        self.T5.encoder.embed_tokens.weight = self.T5.shared.weight
        self.T5.decoder.embed_tokens.weight = self.T5.shared.weight

    def freeze_vae(self) -> None:
        self.vae.eval()
        for p in self.vae.parameters():
            p.requires_grad = False

    def load_personal_weights(
        self,
        ckpt_path: Path,
        map_location: str | torch.device = "cpu",
        *,
        load_vae_decoder: bool = True,
    ) -> bool:
        """Load a fine-tuned checkpoint saved by :func:`save_emuru_checkpoint`.

        Set ``load_vae_decoder=False`` when warm-starting training so the VAE
        decoder stays on the clean pretrained weights until VAE polishing.
        Returns ``True`` when the checkpoint was trained on tight-cropped strips.
        """
        ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        sd = ckpt.get("state_dict_bf16") or ckpt.get("state_dict") or ckpt
        self.load_state_dict(sd, strict=False)
        self._tie_t5_embeddings()
        if load_vae_decoder:
            vae_dec = ckpt.get("vae_decoder_fp16")
            if isinstance(vae_dec, dict) and vae_dec:
                self.vae.load_state_dict({k: v.float() for k, v in vae_dec.items()}, strict=False)
        return bool(ckpt.get("tight_crops", ckpt.get("tight_v4", True)))

    @torch.inference_mode()
    def generate_batch_strips(
        self,
        texts: list[str],
        style_z_seq: torch.Tensor,
        *,
        max_new_tokens: int = 160,
        stopping_after: int = 8,
        ink_thresh: float = 0.84,
        stop_thresh: float = 0.89,
        blank_abort_step: int = 28,
        blank_abort_min_sim: float | None = None,
        step_noises: torch.Tensor | None = None,
        step_noise_until: int = 26,
    ) -> list[np.ndarray]:
        """Autoregressively decode a batch of 64 px grayscale strips from pre-encoded style latents."""
        self.eval()
        batch_size = len(texts)
        device = style_z_seq.device
        style_len = int(style_z_seq.size(1))
        input_ids = self.tokenizer(texts, return_tensors="pt", padding=True).input_ids.to(device)
        canvas = style_z_seq.float()
        sos = repeat(self.sos.weight, "1 d -> b 1 d", b=batch_size)
        pad_tok = repeat(self.padding_token.float(), "1 d -> b 1 d", b=batch_size)

        use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.T5.config.use_cache = False
        seen_ink = [False] * batch_size
        min_sim = [1.0] * batch_size
        white_run = [0] * batch_size
        stop_idx = [-1] * batch_size

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            enc_out = self.T5.encoder(input_ids=input_ids)
            for step in range(max_new_tokens):
                dec_in = torch.cat([sos, self.vae_to_t5(canvas.to(sos.dtype))], dim=1)
                out = self.T5(encoder_outputs=enc_out, decoder_inputs_embeds=dec_in, use_cache=False)
                nxt = self.t5_to_vae(out.logits[:, -1:]).float()
                if step_noises is not None and step < step_noise_until:
                    nxt = nxt + torch.randn_like(nxt) * step_noises
                canvas = torch.cat([canvas, nxt], dim=1)

                sims = F.cosine_similarity(nxt, pad_tok, dim=-1).squeeze(1).tolist()
                for i, sim in enumerate(sims):
                    if stop_idx[i] != -1:
                        continue
                    if sim < min_sim[i]:
                        min_sim[i] = sim
                    if sim < ink_thresh:
                        seen_ink[i] = True
                        white_run[i] = 0
                    elif seen_ink[i] and sim > stop_thresh:
                        white_run[i] += 1
                        if white_run[i] >= stopping_after:
                            stop_idx[i] = canvas.size(1) - white_run[i] + 1
                    elif not seen_ink[i] and step >= blank_abort_step:
                        if blank_abort_min_sim is None or min_sim[i] > blank_abort_min_sim:
                            stop_idx[i] = style_len + 1
                        else:
                            seen_ink[i] = True
                if all(st != -1 for st in stop_idx):
                    break

        rec = self.vae.decode(self.z_rearrange(canvas).float()).sample.float().clamp(-1.0, 1.0)
        strips: list[np.ndarray] = []
        for i in range(batch_size):
            end_col = stop_idx[i] if stop_idx[i] > style_len + 1 else canvas.size(1)
            gen_u8 = ((rec[i, 0, :, style_len * 8 : end_col * 8] + 1.0) * 127.5).clamp(0, 255).cpu().numpy().astype(np.uint8)
            strips.append(gen_u8)
        return strips

    @torch.inference_mode()
    def generate(
        self,
        style_text: str,
        gen_text: str,
        style_img: torch.Tensor,
        max_new_tokens: int = 160,
        stopping_after: int = 8,
    ) -> Image.Image:
        """Generate a single strip for ``gen_text`` in the style of ``style_img`` / ``style_text``."""
        self.eval()
        if style_img.ndim == 3:
            style_img = style_img.unsqueeze(0)
        z = self.vae.encode(style_img.float()).latent_dist.mean
        z_seq = self.query_rearrange(z)
        strips = self.generate_batch_strips(
            [f"{style_text} {gen_text}".strip()],
            z_seq,
            max_new_tokens=max_new_tokens,
            stopping_after=stopping_after,
        )
        return Image.fromarray(strips[0])


def save_emuru_checkpoint(
    model: EmuruModel,
    path: Path,
    stage: str,
    epoch: int,
    include_vae_decoder: bool = False,
    extra: Optional[dict] = None,
) -> None:
    """Save trainable weights in BF16 (VAE excluded) plus, optionally, an FP16 polished VAE decoder.

    The resulting file (~1.4 GB) is what :meth:`EmuruModel.load_personal_weights` expects.
    """
    sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items() if not k.startswith("vae.")}
    payload: dict[str, object] = {"state_dict_bf16": sd, "stage": stage, "epoch": epoch, "tight_crops": True}
    if include_vae_decoder:
        payload["vae_decoder_fp16"] = {
            k: v.detach().cpu().to(torch.float16)
            for k, v in model.vae.state_dict().items()
            if k.startswith("decoder.") or k.startswith("post_quant_conv.")
        }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
