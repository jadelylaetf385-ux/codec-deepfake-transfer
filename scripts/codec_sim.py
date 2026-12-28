"""Telephony / VoIP / media codec simulation and packet-loss simulation.

All functions take and return float32 mono waveforms at 16 kHz.
Codecs are applied with an encode -> decode round trip through ffmpeg.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field

import numpy as np

SR = 16000
MAX_LAG = 2400  # samples searched when removing codec delay (150 ms)


@dataclass(frozen=True)
class Codec:
    name: str
    family: str          # NB, WB, VOIP, MEDIA
    encoder: str         # ffmpeg encoder name
    fmt: str             # container used for the encoded stream
    enc_sr: int          # sample rate the encoder runs at
    bitrates: tuple      # kbit/s; empty tuple = fixed-rate codec
    extra: tuple = field(default_factory=tuple)
    dec_fmt: str | None = None  # demuxer used for decoding, if different


CODECS = {
    "g711a": Codec("g711a", "NB", "pcm_alaw", "alaw", 8000, ()),
    "gsm":   Codec("gsm", "NB", "libgsm", "gsm", 8000, ()),
    "amrnb": Codec("amrnb", "NB", "libopencore_amrnb", "amr", 8000, (4.75, 7.95, 12.2)),
    "g722":  Codec("g722", "WB", "g722", "g722", 16000, ()),
    "amrwb": Codec("amrwb", "WB", "libvo_amrwbenc", "amr", 16000, (6.6, 12.65, 23.85)),
    "opus":  Codec("opus", "VOIP", "libopus", "ogg", 16000, (8, 16, 32), ("-application", "voip")),
    "speex": Codec("speex", "VOIP", "libspeex", "ogg", 16000, (8, 16, 24)),
    "mp3":   Codec("mp3", "MEDIA", "libmp3lame", "mp3", 16000, (32, 64, 128)),
    "aac":   Codec("aac", "MEDIA", "aac", "adts", 16000, (32, 64, 128), (), "aac"),
}

FAMILIES = ("NB", "WB", "VOIP", "MEDIA")
RAW_FORMATS = {"alaw", "mulaw"}  # headerless streams need rate/channels on decode


def ffmpeg_bin() -> str:
    """Locate ffmpeg: $FFMPEG, then PATH, then the winget links folder on Windows."""
    import os
    from pathlib import Path
    cand = [os.environ.get("FFMPEG"), shutil.which("ffmpeg")]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        cand.append(str(Path(local) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"))
        pk = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if pk.is_dir():
            cand += [str(p) for p in pk.glob("Gyan.FFmpeg*/**/bin/ffmpeg.exe")]
    for c in cand:
        if c and Path(c).is_file():
            return c
    raise RuntimeError("ffmpeg not found (PATH, $FFMPEG or the winget folder)")


def _run(cmd: list[str], data: bytes) -> bytes:
    proc = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-600:])
    return proc.stdout


def _to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _from_pcm16(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<i2").astype(np.float32) / 32768.0


def _bitrate_args(codec: Codec, bitrate) -> list[str]:
    if not codec.bitrates:
        return []
    if bitrate is None:
        bitrate = codec.bitrates[len(codec.bitrates) // 2]
    if bitrate not in codec.bitrates:
        raise ValueError(f"{codec.name}: bitrate {bitrate} not in {codec.bitrates}")
    if codec.name in ("amrnb", "amrwb"):
        return ["-b:a", f"{int(round(bitrate * 1000))}"]
    return ["-b:a", f"{bitrate}k"]


def _remove_delay(ref: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Align y to ref using FFT cross-correlation within +/- MAX_LAG samples."""
    n = len(ref) + len(y)
    nfft = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(y, nfft) * np.conj(np.fft.rfft(ref, nfft)), nfft)
    lags = np.concatenate([np.arange(0, MAX_LAG + 1), np.arange(-MAX_LAG, 0)])
    vals = np.concatenate([corr[: MAX_LAG + 1], corr[-MAX_LAG:]])
    lag = int(lags[np.argmax(vals)])
    if lag > 0:
        y = y[lag:]
    elif lag < 0:
        y = np.concatenate([np.zeros(-lag, dtype=y.dtype), y])
    return y


def _match_length(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) >= n:
        return y[:n]
    return np.concatenate([y, np.zeros(n - len(y), dtype=y.dtype)])


def apply_codec(x: np.ndarray, codec_name: str, bitrate=None) -> np.ndarray:
    """Encode and decode x (16 kHz float32) with the given codec; output keeps len(x)."""
    codec = CODECS[codec_name]
    ff = ffmpeg_bin()
    enc = [ff, "-hide_banner", "-loglevel", "error",
           "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
           "-ar", str(codec.enc_sr), "-ac", "1", "-c:a", codec.encoder,
           *_bitrate_args(codec, bitrate), *codec.extra, "-f", codec.fmt, "pipe:1"]
    coded = _run(enc, _to_pcm16(x))
    raw_in = ["-ar", str(codec.enc_sr), "-ac", "1"] if codec.fmt in RAW_FORMATS else []
    dec = [ff, "-hide_banner", "-loglevel", "error",
           "-f", codec.dec_fmt or codec.fmt, *raw_in, "-i", "pipe:0",
           "-ar", str(SR), "-ac", "1", "-f", "s16le", "pipe:1"]
    y = _from_pcm16(_run(dec, coded))
    y = _remove_delay(x.astype(np.float32), y)
    return _match_length(y, len(x)).astype(np.float32)


# ---------------------------------------------------------------- packet loss

def gilbert_elliott_mask(n_frames: int, loss_rate: float, mean_burst: float,
                         rng: np.random.Generator) -> np.ndarray:
    """Return a boolean mask (True = lost) from a two-state Gilbert-Elliott chain.

    loss_rate is the stationary probability of the bad state; mean_burst is the
    expected run length of consecutive lost frames.
    """
    if loss_rate <= 0.0:
        return np.zeros(n_frames, dtype=bool)
    if not 0.0 < loss_rate < 1.0 or mean_burst < 1.0:
        raise ValueError("need 0 < loss_rate < 1 and mean_burst >= 1")
    p_bg = 1.0 / mean_burst                          # bad -> good
    p_gb = loss_rate * p_bg / (1.0 - loss_rate)      # good -> bad
    if p_gb > 1.0:
        raise ValueError("loss_rate too high for this mean_burst")
    lost = np.zeros(n_frames, dtype=bool)
    bad = rng.random() < loss_rate
    for i in range(n_frames):
        lost[i] = bad
        bad = (rng.random() >= p_bg) if bad else (rng.random() < p_gb)
    return lost


def packet_loss(x: np.ndarray, loss_rate: float, rng: np.random.Generator,
                frame_ms: int = 20, mean_burst: float = 2.0,
                concealment: str = "repeat") -> np.ndarray:
    """Erase frames following a Gilbert-Elliott model and conceal them.

    concealment="zero" leaves silence; "repeat" repeats the last received frame
    with 6 dB attenuation per consecutive loss. Short linear fades are applied at
    every received/lost boundary to avoid clicks. This is a codec-agnostic
    approximation, not the native PLC of any specific codec.
    Returns (concealed_signal, lost_frame_mask).
    """
    if concealment not in ("zero", "repeat"):
        raise ValueError("concealment must be 'zero' or 'repeat'")
    flen = SR * frame_ms // 1000
    n_frames = int(np.ceil(len(x) / flen))
    mask = gilbert_elliott_mask(n_frames, loss_rate, mean_burst, rng)
    pad = n_frames * flen - len(x)
    y = np.concatenate([x.astype(np.float32), np.zeros(pad, dtype=np.float32)])
    out = y.copy()
    last = np.zeros(flen, dtype=np.float32)
    run = 0
    for i in range(n_frames):
        s = slice(i * flen, (i + 1) * flen)
        if mask[i]:
            run += 1
            out[s] = 0.0 if concealment == "zero" else last * (0.5 ** run)
        else:
            run = 0
            last = y[s].copy()
    fade = min(32, flen // 4)
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    for i in np.flatnonzero(mask[1:] != mask[:-1]) + 1:
        b = i * flen
        out[b - fade:b] *= ramp[::-1]
        out[b:b + fade] *= ramp
    return out[: len(x)], mask


# ---------------------------------------------------------------- utilities

def check_codecs() -> dict[str, bool]:
    """Return {codec_name: encoder available} for the local ffmpeg build."""
    out = subprocess.run([ffmpeg_bin(), "-hide_banner", "-encoders"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode()
    names = {line.split()[1] for line in out.splitlines()[10:] if len(line.split()) > 1}
    return {c.name: c.encoder in names for c in CODECS.values()}


def codecs_in(families) -> list[str]:
    fams = set(families)
    return [c.name for c in CODECS.values() if c.family in fams]
