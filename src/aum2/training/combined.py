"""Seven-class WavLM head on AUM2's four corpora plus BEAT (branch ``beat-7class``).

What changes against the published ``wavlm`` run, and what deliberately does not:

* **Classes**: the six AUM2 emotions plus *surprise* (RAVDESS 08, TESS ``ps``, SAVEE ``su``,
  BEAT ``05_surprise``), so the voice model speaks the same seven-class vocabulary as the
  face and text models of the app. Surprise is appended last; the six old labels keep their
  indices.
* **Data**: BEAT 3 s windows (:mod:`aum2.data.beat`) are added; ``beat_windows_per_take``
  limits how many evenly spaced windows of a take are used for *training* (0 = BEAT is not
  trained on at all). Out-of-fold scoring always uses every window.
* **Split**: unchanged for the four AUM2 corpora (each speaker keeps the fold or test slot it
  had in ``runs/wavlm/manifest.csv``; the new surprise clips follow their speaker). BEAT
  speakers follow the shared ``split.json``. Speaker-disjointness is checked across corpora.
* **Features and recipe**: the cached 25-layer WavLM-Large mean‖std statistics are reused for
  the 11 311 old clips; only the new clips are encoded. Head, optimiser and temperature
  scaling are AUM2's (``configs/wavlm.yaml``).

Test rows are predicted only with ``--final``, after the variant has been chosen on dev.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aum2 import __version__
from aum2.config import ExperimentConfig, load_config, save_config, to_dict
from aum2.data.beat import BeatCorpus, load_beat
from aum2.data.dataset import CorpusData, load_corpus
from aum2.data.splits import TEST_FOLD, check_speaker_disjoint
from aum2.evaluation.calibration import apply_temperature, fit_temperature, save_temperature
from aum2.evaluation.metrics import uar
from aum2.logging_utils import get_logger, setup_logging
from aum2.reproducibility import resolve_device, seed_everything

logger = get_logger(__name__)
COLUMNS = ("utt_id", "path", "corpus", "speaker", "gender", "emotion", "take", "fold", "held_out_script", "part", "row")


class StackedFeatures:
    """Read-only row-gather over several cached ``(n, layers, dim)`` float16 arrays."""

    def __init__(self, parts: list[np.ndarray], part: np.ndarray, row: np.ndarray) -> None:
        self.parts, self.part, self.row = parts, part, row
        self.shape = (len(part), *parts[0].shape[1:])
        if any(p.shape[1:] != parts[0].shape[1:] for p in parts):
            raise ValueError("feature parts disagree in shape")

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        out = np.empty((len(idx), *self.shape[1:]), dtype=np.float16)
        for p, array in enumerate(self.parts):
            sel = np.flatnonzero(self.part[idx] == p)
            if len(sel):
                rows = self.row[idx[sel]]
                order = np.argsort(rows, kind="stable")      # sorted reads are much faster on a memmap
                out[sel[order]] = array[rows[order]]
        return out


@dataclasses.dataclass(frozen=True)
class Variant:
    beat_windows_per_take: int = 12
    neutral_per_speaker: int = 6


@dataclasses.dataclass
class Combined:
    """Duck-types the parts of ``CorpusData`` a learner uses (``classes``, ``labels``)."""

    manifest: pd.DataFrame
    classes: tuple[str, ...]
    features: StackedFeatures
    feature_files: list[str]

    @property
    def labels(self) -> np.ndarray:
        return self.manifest["label"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.manifest)


def _features(cfg: ExperimentConfig, corpus: CorpusData | BeatCorpus, device: torch.device) -> tuple[np.ndarray, Path]:
    from aum2.features.ssl import SSLEncoder, cache_path, load_or_extract

    folder = Path(getattr(corpus, "cache_dir", None) or cfg.data.cache_dir)
    path = cache_path(folder, cfg.model.ssl.backbone, corpus.key)
    return load_or_extract(lambda: SSLEncoder(cfg.model.ssl.backbone, device), corpus.waveform, len(corpus), path), path


def build(cfg: ExperimentConfig, base_run: Path, beat_dir: Path, split_path: Path, variant: Variant,
          device: torch.device, n_jobs: int = 4, beat_speakers: frozenset[int] | None = None,
          beat_cache: str | None = None) -> Combined:
    classes = cfg.data.classes
    six = tuple(c for c in classes if c != "surprise")
    old = load_corpus(dataclasses.replace(cfg.data, classes=six), n_jobs)
    if old.key != json.loads((base_run / "bundle.json").read_text())["corpus_key"]:
        raise SystemExit("the six-class corpus cache differs from the base run's; refusing to mix splits")
    fold_by_speaker = pd.read_csv(base_run / "manifest.csv").groupby("speaker")["fold"].first().to_dict()
    surprise = load_corpus(dataclasses.replace(cfg.data, classes=("surprise",)), n_jobs)
    beat = load_beat(beat_dir, split_path, cfg.data, variant.neutral_per_speaker, cfg.seed, n_jobs,
                     beat_speakers, beat_cache)
    if overlap := set(old.manifest["audio_sha1"]) & (set(surprise.manifest["audio_sha1"]) | set(beat.manifest["audio_sha1"])):
        raise SystemExit(f"{len(overlap)} new clips duplicate AUM2 clips")
    extracted = [_features(cfg, c, device) for c in (old, surprise, beat)]
    parts = [f for f, _ in extracted]
    tables = []
    for p, table in enumerate((old.manifest, surprise.manifest, beat.manifest)):
        t = table.copy()
        if "fold" not in t:
            t["fold"] = t["speaker"].map(fold_by_speaker)
            if t["fold"].isna().any():
                raise SystemExit(f"speakers without a fold: {sorted(t.loc[t.fold.isna(), 'speaker'].unique())[:5]}")
        t["take"] = t["take"] if "take" in t else t["utt_id"]
        t["held_out_script"] = t["held_out_script"].astype(bool) if "held_out_script" in t else False
        t["part"], t["row"] = p, np.arange(len(t))
        tables.append(t[list(COLUMNS)])
    manifest = pd.concat(tables, ignore_index=True)
    manifest["fold"] = manifest["fold"].astype(int)
    manifest["label"] = manifest["emotion"].map({c: i for i, c in enumerate(classes)}).astype(int)
    check_speaker_disjoint(manifest, manifest["fold"].to_numpy())
    feats = StackedFeatures(parts, manifest["part"].to_numpy(), manifest["row"].to_numpy())
    return Combined(manifest, classes, feats, [str(Path(p).resolve()) for _, p in extracted])


def training_rows(data: Combined, k: int, variant: Variant) -> np.ndarray:
    m = data.manifest
    rows = (m["fold"] != TEST_FOLD) & (m["fold"] != k) & ~m["held_out_script"].astype(bool)
    is_beat = (m["corpus"] == "beat").to_numpy()
    if variant.beat_windows_per_take <= 0:
        return np.flatnonzero(rows & ~is_beat)
    keep = np.zeros(len(m), bool)
    for _, idx in m[is_beat].groupby("take").indices.items():
        rows_of_take = m.index[is_beat][idx]
        pick = np.unique(np.linspace(0, len(rows_of_take) - 1, variant.beat_windows_per_take).round().astype(int))
        keep[rows_of_take[pick]] = True
    return np.flatnonzero(rows & (~is_beat | keep))


def run(cfg: ExperimentConfig, args: argparse.Namespace) -> Path:
    from aum2.training.learners import SSLHeadLearner

    variant = Variant(args.beat_windows_per_take, args.neutral_per_speaker)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    device = resolve_device(cfg.train.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.9)
    speakers = frozenset(int(x) for x in args.beat_speakers.split(",")) if args.beat_speakers else None
    data = build(cfg, Path(args.base_run), Path(args.beat_dir), Path(args.split), variant, device, args.jobs,
                 speakers, args.beat_cache)
    m = data.manifest
    m.to_csv(run_dir / "manifest.csv", index=False)
    logger.info("Rows by corpus/partition:\n%s",
                m.assign(part=np.where(m.fold == TEST_FOLD, "test", "dev"))
                .groupby(["corpus", "part"]).size().unstack(fill_value=0).to_string())
    test_idx = np.flatnonzero(m["fold"].to_numpy() == TEST_FOLD)
    corpus_like = CorpusData(m, np.zeros(0, np.int16), np.zeros(1, np.int64), cfg.data.sample_rate, data.classes)
    for k in cfg.fold_ids:
        fold_dir = run_dir / f"fold{k}"
        done = fold_dir / "predictions.npz"
        if done.exists() and (not args.final or "test_probs" in np.load(done).files):
            logger.info("[fold %d] finished, skipping", k)
            continue
        seed_everything(cfg.seed * 100 + k, cfg.train.deterministic)
        train_idx, val_idx = training_rows(data, k, variant), np.flatnonzero(m["fold"].to_numpy() == k)
        t0 = time.time()
        learner = SSLHeadLearner(cfg, corpus_like, device, data.features)
        history = learner.fit(train_idx, val_idx, log_prefix=f"[fold {k}] ")
        val_probs = learner.predict_proba(val_idx)
        temperature = fit_temperature(val_probs, data.labels[val_idx])
        fold_dir.mkdir(parents=True, exist_ok=True)
        learner.save(fold_dir)
        save_temperature(fold_dir, temperature)
        (fold_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        arrays = {"val_idx": val_idx, "val_probs": val_probs, "train_idx": train_idx}
        if args.final:
            arrays |= {"test_idx": test_idx, "test_probs": learner.predict_proba(test_idx)}
        np.savez_compressed(done, **arrays)
        logger.info("[fold %d] %d train / %d val rows, T=%.3f, %.0f s", k, len(train_idx), len(val_idx),
                    temperature, time.time() - t0)
        del learner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    bundle = {"aum2_version": __version__, "family": "ssl_head", "classes": list(data.classes),
              "folds": sorted(int(p.name[4:]) for p in run_dir.glob("fold*") if (p / "predictions.npz").exists()),
              "data": to_dict(cfg.data), "variant": dataclasses.asdict(variant),
              "base_run": str(args.base_run), "split": str(args.split), "feature_files": data.feature_files}
    (run_dir / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    scores = score_oof(run_dir)
    (run_dir / "oof_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    logger.info("OOF: %s", json.dumps(scores))
    return run_dir


def calibrated(run_dir: Path, which: str) -> tuple[np.ndarray, np.ndarray]:
    """(row indices, temperature-scaled probabilities): OOF for ``val``, fold mean for ``test``."""
    bundle = json.loads((run_dir / "bundle.json").read_text())
    idx_all, probs_all = [], []
    for k in bundle["folds"]:
        z = np.load(run_dir / f"fold{k}" / "predictions.npz")
        t = json.loads((run_dir / f"fold{k}" / "calibration.json").read_text())["temperature"]
        idx_all.append(z[f"{which}_idx"])
        probs_all.append(apply_temperature(z[f"{which}_probs"], t))
    if which == "test":
        return idx_all[0], np.mean(probs_all, axis=0)
    return np.concatenate(idx_all), np.concatenate(probs_all)


def take_level(m: pd.DataFrame, rows: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BEAT take-level (labels, mean window probabilities, speakers) for the rows given."""
    frame = pd.DataFrame(probs, index=rows).assign(take=m["take"].to_numpy()[rows])
    mean = frame.groupby("take").mean()
    first = m.iloc[rows].groupby("take").first().loc[mean.index]
    return first["label"].to_numpy(), mean.to_numpy(), first["speaker"].to_numpy()


def restrict6(labels: np.ndarray, probs: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Drop surprise rows and renormalise over the six old classes (comparison with 6-class models)."""
    if "surprise" not in classes:
        return labels, probs
    s = classes.index("surprise")
    keep = labels != s
    p = np.delete(probs[keep], s, axis=1)
    return labels[keep], p / p.sum(1, keepdims=True)


def score_oof(run_dir: Path, which: str = "val") -> dict[str, float]:
    """AUM2 clip-level and BEAT take-level UAR (7 and 6 classes) on OOF or test rows."""
    bundle = json.loads((run_dir / "bundle.json").read_text())
    classes = bundle["classes"]
    m = pd.read_csv(run_dir / "manifest.csv")
    idx, probs = calibrated(run_dir, which)
    is_beat = m["corpus"].to_numpy()[idx] == "beat"
    scorable = ~m["speaker"].isin(["beat_25", "beat_27"]).to_numpy()[idx]
    out: dict[str, float] = {}
    a_rows, a_probs = idx[~is_beat], probs[~is_beat]
    y = m["label"].to_numpy()[a_rows]
    out["aum2_uar7"] = uar(y, a_probs.argmax(1), len(classes))
    y6, p6 = restrict6(y, a_probs, classes)
    out["aum2_uar6"] = uar(y6, p6.argmax(1), 6)
    held = m["held_out_script"].astype(bool).to_numpy()[idx]
    for tag, sel in (("", ~held), ("_unseen_scripts", held)):
        b = is_beat & scorable & sel
        if not b.any():
            continue
        yt, pt, _ = take_level(m, idx[b], probs[b])
        out[f"beat_take_uar7{tag}"] = uar(yt, pt.argmax(1), len(classes))
        y6, p6 = restrict6(yt, pt, classes)
        out[f"beat_take_uar6{tag}"] = uar(y6, p6.argmax(1), 6)
        out[f"beat_takes{tag}"] = int(len(yt))
        if not tag:
            out["beat_window_uar7"] = uar(m["label"].to_numpy()[idx[b]], probs[b].argmax(1), len(classes))
    if "beat_take_uar7" in out:     # selection: seen-script dev takes only (held-out scripts stay unused)
        out["selection"] = (out["aum2_uar7"] + out["beat_take_uar7"]) / 2
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/wavlm7_beat.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-run", default="runs/wavlm")
    ap.add_argument("--beat-dir", default=r"C:\Users\User0\Desktop\Claude\datasets\beat")
    ap.add_argument("--split", default=r"C:\Users\User0\Desktop\Claude\fervox\training\beat\split.json")
    ap.add_argument("--beat-windows-per-take", type=int, default=12)
    ap.add_argument("--neutral-per-speaker", type=int, default=6)
    ap.add_argument("--final", action="store_true", help="also predict the test rows (once, after selection)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--beat-speakers", default="", help="dry runs only: comma-separated BEAT speaker ids")
    ap.add_argument("--beat-cache", default=None, help="dry runs only: folder for the BEAT window/feature caches")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    args = ap.parse_args()
    cfg = load_config(args.config, [*args.set, f"name={args.name}"])
    setup_logging(log_file=Path(cfg.output_dir) / f"{args.name}.log")
    run(cfg, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
