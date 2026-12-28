"""Detectors: LFCC-LCNN (after Wang & Yamagishi, Interspeech 2021) and AASIST / AASIST-L
(official code of Jung et al., ICASSP 2022, fetched at a pinned commit).
Both return two logits per utterance: index 1 = bona fide, index 0 = spoof."""
from __future__ import annotations

import importlib.util
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
AASIST_COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
AASIST_DIR = ROOT / "third_party" / f"aasist-{AASIST_COMMIT}"


# ---------------------------------------------------------------- LFCC-LCNN

class MaxFeatureMap(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def _mfm_conv(cin, cout, k, pad):
    return nn.Sequential(nn.Conv2d(cin, 2 * cout, k, 1, pad), MaxFeatureMap())


class LFCCLCNN(nn.Module):
    def __init__(self, n_lfcc: int = 20, sr: int = 16000):
        super().__init__()
        self.lfcc = torchaudio.transforms.LFCC(
            sample_rate=sr, n_filter=20, n_lfcc=n_lfcc,
            speckwargs={"n_fft": 512, "win_length": 320, "hop_length": 160, "center": False})
        self.cnn = nn.Sequential(
            _mfm_conv(1, 32, 5, 2), nn.MaxPool2d(2, 2),
            _mfm_conv(32, 32, 1, 0), nn.BatchNorm2d(32, affine=False),
            _mfm_conv(32, 48, 3, 1), nn.MaxPool2d(2, 2), nn.BatchNorm2d(48, affine=False),
            _mfm_conv(48, 48, 1, 0), nn.BatchNorm2d(48, affine=False),
            _mfm_conv(48, 64, 3, 1), nn.MaxPool2d(2, 2),
            _mfm_conv(64, 64, 1, 0), nn.BatchNorm2d(64, affine=False),
            _mfm_conv(64, 32, 3, 1), nn.BatchNorm2d(32, affine=False),
            _mfm_conv(32, 32, 1, 0), nn.BatchNorm2d(32, affine=False),
            _mfm_conv(32, 32, 3, 1), nn.MaxPool2d(2, 2),
            nn.Dropout(0.7),
        )
        feat = 32 * ((3 * n_lfcc) // 16)
        self.blstm1 = nn.LSTM(feat, feat // 2, batch_first=True, bidirectional=True)
        self.blstm2 = nn.LSTM(feat, feat // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(feat, 2)

    def features(self, wav):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            c = self.lfcc(wav.float())                      # (B, n_lfcc, T)
            d1 = torchaudio.functional.compute_deltas(c)
            d2 = torchaudio.functional.compute_deltas(d1)
            f = torch.cat([c, d1, d2], dim=1)              # (B, 3*n_lfcc, T)
        return f.transpose(1, 2).unsqueeze(1)              # (B, 1, T, F)

    def forward(self, wav):
        x = self.cnn(self.features(wav))                    # (B, C, T', F')
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        h1, _ = self.blstm1(x)
        h2, _ = self.blstm2(h1)
        return self.out((h2 + x).mean(dim=1))


# ---------------------------------------------------------------- AASIST

def fetch_aasist() -> Path:
    """Download the official AASIST repository at the pinned commit (MIT licence)."""
    if (AASIST_DIR / "models" / "AASIST.py").exists():
        return AASIST_DIR
    url = f"https://github.com/clovaai/aasist/archive/{AASIST_COMMIT}.zip"
    print(f"[aasist] downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    AASIST_DIR.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(AASIST_DIR.parent)
    if not (AASIST_DIR / "models" / "AASIST.py").exists():
        raise RuntimeError("unexpected layout of the AASIST archive")
    return AASIST_DIR


class _AASISTWrapper(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, wav):
        _, logits = self.net(wav)
        return logits


def build_aasist(light: bool) -> nn.Module:
    root = fetch_aasist()
    conf = json.loads((root / "config" / ("AASIST-L.conf" if light else "AASIST.conf")).read_text())
    spec = importlib.util.spec_from_file_location("aasist_model", root / "models" / "AASIST.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _AASISTWrapper(mod.Model(conf["model_config"]))


def build(name: str) -> nn.Module:
    if name == "lcnn":
        return LFCCLCNN()
    if name == "aasist_l":
        return build_aasist(light=True)
    if name == "aasist":
        return build_aasist(light=False)
    raise ValueError(name)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
