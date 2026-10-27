"""BEAT window corpus and the seven-class combined experiment (branch ``beat-7class``)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from aum2 import ALL_EMOTIONS, EMOTIONS
from aum2.config import DataConfig, config_from_dict
from aum2.data.beat import WINDOW_S, BeatSplit, load_beat, select_takes, take_windows
from aum2.training.combined import Combined, StackedFeatures, Variant, restrict6, training_rows


def test_surprise_is_appended_last():
    assert ALL_EMOTIONS[:6] == EMOTIONS and ALL_EMOTIONS[6] == "surprise"
    cfg = config_from_dict({"data": {"classes": list(ALL_EMOTIONS)}})
    assert cfg.data.classes[-1] == "surprise"


def _split(tmp_path, test=(2,), folds=((1,), (3, 25)), held_out=()):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"test_speakers": list(test), "dev_folds": [list(f) for f in folds],
                                "held_out_scripts": list(held_out)}))
    return path


def test_split_rejects_a_speaker_in_two_partitions(tmp_path):
    with pytest.raises(ValueError):
        BeatSplit.load(_split(tmp_path, test=(1,), folds=((1,), (3,))))
    split = BeatSplit.load(_split(tmp_path))
    assert split.fold_of == {2: -1, 1: 0, 3: 1, 25: 1}


def test_windows_skip_silence_and_condition_each_window():
    rate = 16000
    rng = np.random.default_rng(0)
    t = np.arange(int(12 * rate)) / rate
    voice = 0.3 * np.sin(2 * np.pi * 180 * t) * (rng.random(len(t)) > 0.0)
    voice[int(3 * rate):int(6 * rate)] = 1e-5 * rng.standard_normal(3 * rate)     # a silent window
    voice[int(6 * rate):] *= 0.05                                                  # a quiet speaker
    windows = take_windows(voice.astype(np.float32), DataConfig())
    starts = [s for s, _, _ in windows]
    assert starts == [0, 6 * rate, 9 * rate]                                       # silent window skipped
    assert all(e - s == WINDOW_S * rate for s, e, _ in windows)
    levels = [20 * np.log10(np.sqrt(np.mean((w / 32767.0) ** 2))) for _, _, w in windows]
    assert np.allclose(levels, -25.0, atol=0.2)                                    # each window normalised


def _fake_beat(tmp_path):
    rate, rng = 16000, np.random.default_rng(1)
    for d in ("labels", "audio"):
        (tmp_path / d).mkdir(parents=True)
    takes = {"1_a_0_1_1": "00_netural", "1_a_0_2_2": "00_netural", "1_a_0_3_3": "00_netural",
             "1_a_0_65_65": "01_happiness", "1_a_0_87_87": "04_contempt", "1_a_1_1_1": "00_netural",
             "2_b_0_95_95": "05_surprise", "3_c_0_73_73": "02_anger"}
    for take, emotion in takes.items():
        (tmp_path / "labels" / f"{take}.csv").write_text(f"{emotion},0.0,7.0,7.0,1")
        wave = 0.2 * np.sin(2 * np.pi * 200 * np.arange(7 * rate) / rate) + 0.01 * rng.standard_normal(7 * rate)
        sf.write(tmp_path / "audio" / f"{take}.flac", wave.astype(np.float32), rate)
    return tmp_path


def test_take_selection_and_cache(tmp_path):
    beat = _fake_beat(tmp_path / "beat")
    split_path = _split(tmp_path, test=(2,), folds=((1,), (3,)), held_out=(3, 65))
    takes = select_takes(beat, BeatSplit.load(split_path), neutral_per_speaker=1, seed=0)
    assert set(takes["emotion"]) == {"neutral", "happy", "surprise", "angry"}      # contempt and type 1 dropped
    # one trainable neutral take (of scripts 1, 2) + the held-out neutral script 3, always kept
    assert (takes["emotion"] == "neutral").sum() == 2
    assert set(takes.loc[takes["held_out"], "take"]) == {"1_a_0_3_3", "1_a_0_65_65"}
    corpus = load_beat(beat, split_path, DataConfig(cache_dir=str(tmp_path / "cache")), 1, 0, n_jobs=1)
    m = corpus.manifest
    assert len(m) == 2 * len(takes) and set(m["fold"]) == {-1, 0, 1}
    assert set(m.loc[m["held_out_script"], "take"]) == {"1_a_0_3_3", "1_a_0_65_65"}
    assert m.loc[m["speaker"] == "beat_02", "fold"].eq(-1).all()
    assert corpus.waveform(0).dtype == np.float32
    again = load_beat(beat, split_path, DataConfig(cache_dir=str(tmp_path / "cache")), 1, 0, n_jobs=1)
    assert again.key == corpus.key


def test_stacked_features_keep_the_requested_order():
    a = np.arange(5 * 2 * 3, dtype=np.float16).reshape(5, 2, 3)
    b = -np.arange(4 * 2 * 3, dtype=np.float16).reshape(4, 2, 3)
    part = np.array([0, 1, 0, 1, 0])
    row = np.array([4, 0, 1, 3, 2])
    f = StackedFeatures([a, b], part, row)
    got = f[np.array([3, 0, 4, 1])]
    assert np.array_equal(got, np.stack([b[3], a[4], a[2], b[0]]))
    assert f.shape == (5, 2, 3)


def test_training_rows_subsample_beat_but_never_test_or_val():
    rows = []
    for take, fold, held in (("t1", 0, False), ("t2", 1, False), ("t3", -1, False), ("t4", 1, True)):
        rows += [{"corpus": "beat", "take": take, "fold": fold, "held_out_script": held} for _ in range(10)]
    rows += [{"corpus": "cremad", "take": f"c{i}", "fold": i % 2, "held_out_script": False} for i in range(6)]
    m = pd.DataFrame(rows)
    data = Combined(m.assign(label=0), ALL_EMOTIONS, None, [])
    train = training_rows(data, 0, Variant(beat_windows_per_take=3))
    assert set(m.loc[train, "fold"]) == {1}
    assert (m.loc[train, "corpus"] == "beat").sum() == 3                            # t2 only: t4 is a held-out script
    assert not m.loc[train, "held_out_script"].any()
    assert len(training_rows(data, 0, Variant(beat_windows_per_take=0))) == 3


def test_restrict6_drops_surprise_and_renormalises():
    labels = np.array([0, 6, 3])
    probs = np.array([[0.5, 0, 0, 0, 0, 0, 0.5], [0, 0, 0, 0, 0, 0, 1.0], [0, 0, 0, 0.6, 0, 0, 0.4]])
    y, p = restrict6(labels, probs, list(ALL_EMOTIONS))
    assert y.tolist() == [0, 3] and np.allclose(p.sum(1), 1) and p[0, 0] == 1.0
