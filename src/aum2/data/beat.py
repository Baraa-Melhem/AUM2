"""BEAT v0.2.1 (English) as a speech-emotion corpus of 3 s windows.

BEAT (Liu et al., ECCV 2022) has 30 speakers reading roughly one-minute texts in one of eight
emotions, recorded at 16 kHz in a motion-capture studio. Every take carries a single label, so
it is cut into the windows a deployed recogniser actually sees: 3 s windows, conditioned one
by one with :func:`aum2.data.audio.condition`, skipping windows whose loudest 25 ms frame is
more than ``SILENCE_DB`` below the take's loudest (the Fervox analyser's rule). Windows do not
overlap here (training rows from one take are already strongly correlated).

* Classes: ``04_contempt`` has no counterpart in the other corpora and is left out; the other
  seven map onto ``ALL_EMOTIONS`` (``00_netural`` is BEAT's own spelling).
* Read-speech takes only (type ``0``); the conversation takes are neutral-only and ten minutes
  long. Neutral takes outnumber every emotion about 8:1, so only ``neutral_per_speaker`` of
  each speaker's neutral takes are used (a seeded choice).
* Speakers come from a fixed, shared split file (``split.json``: test speakers, five dev
  folds) so every model trained on BEAT holds out the same people.
* **Scripts are held out too.** Take index *N* is the same text, with one fixed emotion, for
  every speaker, so a speaker split alone lets a model recognise the *words* of an emotion's
  script. ``held_out_scripts`` (the last two scripts of every emotion, read only by the ten
  full-set speakers) are flagged ``held_out_script`` and never trained on; scores on them are
  the content-free estimate.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from aum2.config import DataConfig, to_dict
from aum2.data.audio import condition, frame_rms_db
from aum2.logging_utils import get_logger

logger = get_logger(__name__)

BEAT_TO_CLASS: dict[str, str] = {
    "00_netural": "neutral",
    "01_happiness": "happy",
    "02_anger": "angry",
    "03_sadness": "sad",
    "05_surprise": "surprise",
    "06_fear": "fear",
    "07_disgust": "disgust",
}
WINDOW_S = 3.0
SILENCE_DB = 35.0
MIN_LEVEL_DBFS = -60.0
_INT16_SCALE = 32767.0
_CACHE_FORMAT = 1


@dataclass(frozen=True)
class BeatSplit:
    """Fixed speaker partition: ``fold_of[speaker_id]`` is -1 for test, else 0..K-1."""

    fold_of: dict[int, int]
    neutral_only: frozenset[int]
    held_out_scripts: frozenset[int] = frozenset()

    @classmethod
    def load(cls, path: str | Path) -> BeatSplit:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        fold_of = {int(s): -1 for s in spec["test_speakers"]}
        for k, speakers in enumerate(spec["dev_folds"]):
            for s in speakers:
                if int(s) in fold_of:
                    raise ValueError(f"speaker {s} appears twice in {path}")
                fold_of[int(s)] = k
        return cls(fold_of, frozenset({25, 27}), frozenset(int(n) for n in spec.get("held_out_scripts", ())))


def select_takes(beat_dir: Path, split: BeatSplit, neutral_per_speaker: int, seed: int) -> pd.DataFrame:
    """Read-speech takes with a usable label and audio: every held-out-script take (for
    scoring) plus the trainable ones, neutral subsampled per speaker among trainable takes."""
    rows = []
    for label_file in sorted((beat_dir / "labels").glob("*.csv")):
        sid, _, kind, *_ = label_file.stem.split("_")
        emotion = label_file.read_text(encoding="utf-8").strip().split(",")[0]
        audio = beat_dir / "audio" / f"{label_file.stem}.flac"
        if kind != "0" or emotion not in BEAT_TO_CLASS or not audio.exists():
            continue
        if int(sid) not in split.fold_of:
            raise ValueError(f"speaker {sid} is not in the split file")
        script = int(label_file.stem.split("_")[3])
        rows.append({"take": label_file.stem, "sid": int(sid), "emotion": BEAT_TO_CLASS[emotion],
                     "held_out": script in split.held_out_scripts})
    takes = pd.DataFrame(rows, columns=["take", "sid", "emotion", "held_out"])
    rng = np.random.default_rng(seed)
    keep = []
    for sid, group in takes.groupby("sid", sort=True):
        neutral = sorted(group.loc[(group["emotion"] == "neutral") & ~group["held_out"], "take"])
        chosen = set(rng.permutation(neutral)[:neutral_per_speaker].tolist()) if neutral else set()
        keep.extend(t for t, e, h in zip(group["take"], group["emotion"], group["held_out"], strict=True)
                    if h or e != "neutral" or t in chosen)
    return takes[takes["take"].isin(keep)].sort_values(["sid", "take"]).reset_index(drop=True)


def take_windows(samples: np.ndarray, cfg: DataConfig) -> list[tuple[int, int, np.ndarray]]:
    """(start, end, conditioned int16 window) for the non-silent 3 s windows of one take."""
    rate = cfg.sample_rate
    frame, hop = int(0.025 * rate), int(0.010 * rate)
    if len(samples) < frame:
        return []
    level = frame_rms_db(samples, frame, hop)
    loudest = float(level.max())
    if loudest < MIN_LEVEL_DBFS:
        return []
    floor = loudest - SILENCE_DB
    size = int(WINDOW_S * rate)
    out = []
    for start in range(0, len(samples) - size + 1, size):
        first = start // hop
        n = 1 + (size - frame) // hop
        if float(level[first : first + n].max()) < floor:
            continue
        window = condition(samples[start : start + size], rate, cfg)
        if len(window) < cfg.min_seconds * rate or not np.isfinite(window).all():
            continue
        out.append((start, start + size, np.round(np.clip(window, -1, 1) * _INT16_SCALE).astype(np.int16)))
    return out


def _process(path: Path, cfg: DataConfig) -> list[tuple[int, int, np.ndarray]]:
    samples, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if rate != cfg.sample_rate:
        raise ValueError(f"{path.name}: {rate} Hz, expected {cfg.sample_rate}")
    return take_windows(samples.mean(axis=1), cfg)


@dataclass
class BeatCorpus:
    """Same surface as :class:`aum2.data.dataset.CorpusData` (manifest, waveform, key)."""

    manifest: pd.DataFrame
    samples: np.ndarray
    offsets: np.ndarray
    sample_rate: int
    key: str
    cache_dir: str = ""      # where its feature cache goes ("" = the config's cache_dir)

    def __len__(self) -> int:
        return len(self.manifest)

    def waveform(self, index: int) -> np.ndarray:
        return self.samples[self.offsets[index] : self.offsets[index + 1]].astype(np.float32) / _INT16_SCALE


def load_beat(
    beat_dir: str | Path,
    split_path: str | Path,
    cfg: DataConfig,
    neutral_per_speaker: int = 6,
    seed: int = 0,
    n_jobs: int = 4,
    speakers: frozenset[int] | None = None,
    cache_dir: str | Path | None = None,
) -> BeatCorpus:
    """Build (or reuse) the conditioned window cache; manifest columns match AUM2's plus
    ``take``, ``window``, ``start_s`` and ``fold`` (from the split file)."""
    beat_dir = Path(beat_dir)
    split = BeatSplit.load(split_path)
    takes = select_takes(beat_dir, split, neutral_per_speaker, seed)
    if speakers is not None:                                   # dry runs only
        takes = takes[takes["sid"].isin(speakers)].reset_index(drop=True)
    params = {k: v for k, v in to_dict(cfg).items() if k not in {"raw_dir", "cache_dir", "corpora", "classes"}}
    payload = json.dumps({"params": params, "format": _CACHE_FORMAT, "window": WINDOW_S, "silence": SILENCE_DB,
                          "split": {str(k): v for k, v in sorted(split.fold_of.items())},
                          "held_out_scripts": sorted(split.held_out_scripts)}, sort_keys=True)
    key = hashlib.sha256((payload + "\n".join(takes["take"])).encode()).hexdigest()[:16]
    cache = Path(cache_dir or cfg.cache_dir) / f"beat_windows_{key}"
    if not (cache / "manifest.csv").exists():
        logger.info("Cutting %d BEAT takes into 3 s windows -> %s (one-off) ...", len(takes), cache)
        results = Parallel(n_jobs=n_jobs, batch_size=4)(
            delayed(_process)(beat_dir / "audio" / f"{t}.flac", cfg) for t in takes["take"]
        )
        rows, waves = [], []
        for take, wins in zip(takes.itertuples(index=False), results, strict=True):
            for w, (start, end, wave) in enumerate(wins):
                rows.append({
                    "utt_id": f"beat_{take.take}_w{w:03d}",
                    "path": f"audio/{take.take}.flac",
                    "corpus": "beat",
                    "speaker": f"beat_{take.sid:02d}",
                    "gender": "unknown",
                    "emotion": take.emotion,
                    "text_id": take.take,
                    "intensity": "XX",
                    "take": take.take,
                    "window": w,
                    "start_s": start / cfg.sample_rate,
                    "fold": split.fold_of[take.sid],
                    "held_out_script": bool(take.held_out),
                    "num_samples": len(wave),
                    "duration": len(wave) / cfg.sample_rate,
                    "audio_sha1": hashlib.sha1(wave.tobytes()).hexdigest(),
                })
                waves.append(wave)
        cache.mkdir(parents=True, exist_ok=True)
        offsets = np.concatenate([[0], np.cumsum([len(w) for w in waves])]).astype(np.int64)
        np.save(cache / "samples.npy", np.concatenate(waves))
        np.save(cache / "offsets.npy", offsets)
        pd.DataFrame(rows).to_csv(cache / "manifest.csv", index=False)  # written last
    table = pd.read_csv(cache / "manifest.csv", dtype={"text_id": str, "intensity": str})
    samples = np.load(cache / "samples.npy", mmap_mode="r")
    offsets = np.load(cache / "offsets.npy")
    logger.info("BEAT: %d windows from %d takes, %d speakers (cache %s)", len(table), table["take"].nunique(),
                table["speaker"].nunique(), cache)
    return BeatCorpus(table, samples, offsets, cfg.sample_rate, key, str(cache_dir or ""))
