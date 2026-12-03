# Changes to FastSpeech2 and the configs

`lib/FastSpeech2/` is [ming024/FastSpeech2](https://github.com/ming024/FastSpeech2) at commit
`d4e79eb` (MIT licence), bundled so the repo works without cloning anything. It already contains
the changes below.

- `lib/patches/fastspeech2_pashto.diff` is the full diff against upstream.
- `src/fs2_pashto_tools.py patch` applies the changes to a fresh upstream checkout. It is
  idempotent, and it aborts if the code isn't what it expects.
- `src/pipeline.py setup` re-applies them on every run, which is a no-op on the bundled copy.

Don't edit `lib/FastSpeech2/config/Pashto/` or `lib/FastSpeech2/lexicon/`. `setup` overwrites them
with `config/Pashto/` and `data/lexicon/` from the repo root.

## Code changes

- **`text/cleaners.py`, `text/symbols.py`:** `pashto_cleaners`, which is the same word
  normalisation as the lexicon (`lib/patches/pashto_cleaners.py`), plus the 37 Pashto phones and
  `sp`/`spn`/`sil`.
- **`synthesize.py`:** a Pashto text front end (`language: "ps"`) with a pause at punctuation, and
  `--name`.
- **`preprocessor/preprocessor.py`:**
  - pitch is tracked at 60–400 Hz, and pitch/energy values beyond ±4 sd are clipped
    (`clip_sigma`);
  - the validation split is seeded and takes whole clips.

  Cutting clips at pauses into utterances of 12 s or less happens before this step, in
  `src/pipeline.py preprocess` (`split_utterances`).
- **`model/modules.py`:** energy is scaled by `e_control`. Upstream scaled it by `p_control`, the
  pitch setting.
- **`train.py`:**
  - runs on a handful of clips;
  - logs the learning rate;
  - supports pretrained initialisation, early stopping, best-checkpoint saving (`best.pth.tar`),
    per-epoch checkpoints and a time limit.
- **Compatibility:**
  - `modernize` rewrites librosa calls to keyword arguments for librosa 0.10 and later;
  - energy targets are float32 under NumPy 2;
  - checkpoints load on CPU and with PyTorch 2.6 and later (`weights_only=False`, used only for
    FastSpeech2's own checkpoints);
  - the STFT no longer requires CUDA.

## Config

Pitch and energy are `phoneme_level`, with normalisation and `linear` quantisation, as in the
LJSpeech config. The earlier `frame_level` + `log` settings gave NaN pitch bins, because silent
frames keep pitch 0 and the log-spaced bins start at log(0).

Since v3 the decoder has 6 layers, to match the pretrained LJSpeech model.
