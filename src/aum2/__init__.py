"""AUM2: speaker-independent speech emotion recognition."""

__version__ = "2.0.0"

EMOTIONS: tuple[str, ...] = ("angry", "disgust", "fear", "happy", "neutral", "sad")
"""The six emotions shared by all four corpora, in label-index order."""

ALL_EMOTIONS: tuple[str, ...] = EMOTIONS + ("surprise",)
"""Every emotion a configuration may ask for. Surprise is recorded by RAVDESS, TESS, SAVEE and
BEAT but not CREMA-D, so it is opt-in (``configs/wavlm7_beat.yaml``); appended last so the six
shared labels keep their indices."""
