# codec_deepfake_local

Leave-one-codec-family-out generalization of speech deepfake detectors under
telephony / VoIP / media codecs and packet loss. Everything runs locally
(Windows 11, VS Code, free and open-source tools only).

## Step 1 - environment (this release)

Run in a VS Code terminal (PowerShell) from `E:\pi_detection\codec_deepfake_local`:

```powershell
# 1) ffmpeg full build (includes AMR-NB/AMR-WB, Opus, Speex, GSM, LAME)
winget install --id Gyan.FFmpeg -e
# close and reopen the VS Code terminal so PATH is refreshed, then:
ffmpeg -version

# 2) virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3) PyTorch with CUDA 12.8 (needed for RTX 50-series), then the rest
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 4) checks
python scripts\check_env.py
python tests\test_codecs.py
```

Expected: `PROBLEMS: none` and `FAILURES: none`.

## Layout

| Path | Purpose |
|---|---|
| `scripts/codec_sim.py` | ffmpeg encode/decode round trip for 9 codecs in 4 families; Gilbert-Elliott packet loss with concealment |
| `scripts/check_env.py` | Versions, GPU test, ffmpeg encoder availability, disk space |
| `scripts/download.py` | Resumable download with Zenodo md5 verification |
| `scripts/get_data.py` | Per-dataset download, stratified sampling, selective extraction |
| `scripts/audio_io.py` | Loading (mono, 16 kHz, fixed 64,600 samples) and FLAC writing |
| `scripts/build_coded.py` | Parallel, resumable creation of codec-processed copies |
| `scripts/cache.py` | int16 memory-mapped caches of fixed-length audio |
| `scripts/detectors.py` | LFCC-LCNN; AASIST / AASIST-L loader (pinned commit) |
| `scripts/train.py` | Training with codec-family augmentation, resume, timing pilot |
| `scripts/metrics.py` | EER, AUC, spoof detection at fixed bona fide rejection |
| `scripts/run_all.py` | Runs all configurations and seeds for one detector |
| `scripts/evaluate.py` | Scores finished runs on all test conditions |
| `scripts/ssl_features.py` | One-off extraction of frozen SSL features |
| `scripts/train_ssl.py` | SSL back-end training + evaluation |
| `scripts/aggregate.py` | Tables, transfer matrix, packet-loss figure, speaker-level bootstrap contrasts |
| `tests/test_codecs.py` | Length, narrowband limit, correlation and packet-loss-rate checks |

Codec families: NB (G.711 A-law, GSM-FR, AMR-NB), WB (G.722, AMR-WB),
VOIP (Opus, Speex), MEDIA (MP3, AAC).

Packet loss is codec-agnostic frame erasure (20 ms frames, Gilbert-Elliott
bursts, mean burst 2 frames) with repetition-based concealment; it is not the
native PLC of any particular codec.

## Step 2 - data (download, sample, extract only the sampled files)

One dataset at a time so the downloaded archive can be deleted before the next
one starts (peak disk use is about one archive, 8 GB, plus the extracted subset):

```powershell
python scripts\get_data.py asv19 --delete-archive
python scripts\get_data.py asv21 --delete-archive
python scripts\get_data.py itw   --delete-archive
```

Downloads resume after an interrupted connection; just run the same command
again. Zenodo archives are verified against the md5 published by Zenodo.

| Split | Source | Size | Composition |
|---|---|---|---|
| train | ASVspoof 2019 LA train | 10,000 | all 2,580 bona fide + spoofs balanced over A01-A06 |
| dev_sel | ASVspoof 2019 LA dev | 2,000 | 500 bona fide + 1,500 spoofs balanced over A01-A06 |
| eval19 | ASVspoof 2019 LA eval | 4,000 | 1,000 bona fide + 3,000 spoofs balanced over A07-A19 |
| eval21 | ASVspoof 2021 LA eval | 7,000 | 1,000 per transmission codec (250 bona fide + 750 spoof) |
| itw | In-the-Wild | 8,000 | 4,000 bona fide + 4,000 spoof |

Sampling seed 42. Speaker disjointness between train, dev and eval is asserted.
Split files go to `data/splits/*.csv`, provenance to `data/splits/*_manifest.json`.

## Step 3 - codec-processed copies

```powershell
python scripts\build_coded.py --workers 4
```

| Split | Copies |
|---|---|
| train, dev_sel | one per codec family (NB, WB, VOIP, MEDIA); codec and bitrate drawn per utterance (seeded) |
| eval19 | all 9 codecs at the middle bitrate |
| eval21, itw | none (real channel conditions already present) |

All audio is cut to the first 64,600 samples (about 4.04 s; short files are
tiled), as in the AASIST recipe. Packet loss is applied on the fly with a
per-utterance seed, so it is not stored. The script is resumable: run it again
after an interruption. Output: `data/coded/<split>/<codec>/*.flac` and
`data/coded/<split>_coded.csv`. Expected size about 7 GB.

## Step 4 - timing pilot (decides epochs and batch size for this GPU)

```powershell
python scripts\train.py --detector lcnn     --config all --max_steps 100
python scripts\train.py --detector aasist_l --config all --max_steps 100
```

The first call builds int16 memory-mapped caches in `data/cache` (about 6.5 GB
for train and dev). Each call prints minutes per epoch and peak GPU memory. If
the GPU runs out of memory, halve `--bs` and set `--accum 2` (same effective
batch). AASIST (`--detector aasist`, official code at a pinned commit, MIT) is
downloaded automatically into `third_party/` on first use.

## Step 5 - training runs

```powershell
python scripts\train.py --detector lcnn --config no_VOIP --seed 1
```

Configurations: `clean`, `all`, `no_NB`, `no_WB`, `no_VOIP`, `no_MEDIA`, `all_pl`
(all families + on-the-fly packet loss). Runs resume from `last.pt` and are
skipped once `run.json` exists. Outputs: `runs/<detector>/<config>/seed<k>/`.

## Step 6 - evaluation of the LFCC-LCNN runs

```powershell
python scripts\evaluate.py --detector lcnn
```

eval19: clean + 9 codecs x packet loss {0, 5, 10, 20 %}; eval21 per transmission
codec and pooled; In-the-Wild. Threshold fixed at the clean-dev EER point.
Per run: `results.csv`, `scores.npz`.

## Step 7 - second detector: frozen SSL front-end + light back-end

```powershell
pip install transformers
python scripts\ssl_features.py --model xlsr300m --time 50     # speed test
python scripts\ssl_features.py --model xlsr300m               # all features (resumable)
python scripts\train_ssl.py --model xlsr300m --all            # 7 configs x 3 seeds, incl. evaluation
```

The SSL model (wav2vec 2.0 XLS-R 300M, Apache-2.0; `w2v2base` as a lighter
alternative) is never fine-tuned: time-averaged hidden states of 13 layers are
stored once (fp16) and a back-end with learnable layer weights and a small MLP
is trained on them.

## Step 8 - tables, figures and statistics

```powershell
python scripts\aggregate.py --detector lcnn
python scripts\aggregate.py --detector ssl_xlsr300m
```

Writes `results/<detector>/`: summary.csv (mean/sd over seeds), transfer_matrix.csv/.png,
packet_loss.png, contrasts.csv (paired speaker-level bootstrap, 1,000 resamples,
95 % CI, two-sided bootstrap p) for: no_F vs all on each codec of F; all_pl vs all
under packet loss; augmented vs clean training on eval21 and In-the-Wild.

## Step 9 - bandwidth experiment (is the narrowband failure a band-limit effect?)

```powershell
python scripts\bandwidth.py build                                   # codec-free band-limited copies (CPU)
python scripts\run_all.py --detector lcnn --configs no_NB_bw         # 3 new LCNN runs
python scripts\evaluate.py --detector lcnn                           # evaluates only the new runs
python scripts\bandwidth.py score --detector lcnn                    # all LCNN runs on lp4k / tel
python scripts\ssl_features.py --model xlsr300m                      # only the 4 new feature sets
python scripts\train_ssl.py --model xlsr300m --all                   # only the 3 new runs
python scripts\bandwidth.py score --detector ssl_xlsr300m
python scripts\aggregate.py --detector lcnn
python scripts\aggregate.py --detector ssl_xlsr300m
```

`lp4k` = 16 -> 8 -> 16 kHz resampling (4 kHz band limit, no codec); `tel` = 300-3400 Hz
band-pass. `no_NB_bw` withholds the NB codecs but adds lp4k copies as family BW.

## Step 10 - extra statistics (no new training or scoring)

```
python scripts/extra_stats.py --detector lcnn
python scripts/extra_stats.py --detector ssl_xlsr300m
```

Per-condition EER contrasts on ASVspoof 2021 LA (no_NB, no_NB_bw, all) and the
fixed-operating-point analysis (bona fide rejection, spoof acceptance and their
mean at each run's clean-dev EER threshold, pooled over eval19, per packet-loss
rate; all_pl vs all), with the same speaker-level bootstrap and Holm correction.
Outputs: `results/<detector>/eval21_per_condition.csv`, `fixed_threshold.csv`,
`extra_contrasts.csv`.

## Step 11 - release files

```
python scripts/make_release.py
```

Writes `SHA256SUMS.txt` (split lists and result tables), `ENVIRONMENT.txt`
(versions used) and `release/scores_<detector>.zip` (raw scores of every run,
for the Zenodo archive). Audio, caches, features and model weights are not
included: the three datasets are public and are re-created by Steps 2-3 from
the split lists in `data/splits/`.

## Data and licences

- ASVspoof 2019 LA: Zenodo record 6906306. ASVspoof 2021 LA evaluation: Zenodo
  record 4837263, keys from asvspoof.org. In-the-Wild: Hugging Face
  `mueller91/In-The-Wild`. Each keeps its own licence; this repository holds
  only the lists of utterance IDs used.
- XLS-R 300M (`facebook/wav2vec2-xls-r-300m`): Apache-2.0.
- Code: MIT (see `LICENSE`).
