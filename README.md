# Pashto FastSpeech2

Pashto text-to-speech with [ming024/FastSpeech2](https://github.com/ming024/FastSpeech2):
a ~5.7-hour single-speaker Pashto dataset (759 clips of ~30 s), a pronunciation
lexicon, a Montreal Forced Aligner (MFA) model, and one script (`pipeline.py`)
that runs every step from alignment to synthesized audio, on Colab or locally.

## What's in the repo

```
pipeline.py              all steps: setup -> corpus -> align -> preprocess -> train -> synthesize / overfit-test
FastSpeech2/             ming024/FastSpeech2 (commit d4e79eb), bundled and already patched for Pashto:
                         train.py, synthesize.py, preprocess.py, model/, hifigan/ ... (see FastSpeech2/PASHTO_README.md)
fs2_pashto_tools.py      the patches applied to FastSpeech2/ (setup re-applies them; no-op when already in)
fs2_overfit_test.py      regenerates the training clips and compares them with the originals
colab_train.ipynb        Colab notebook: install -> data -> train -> synthesize -> overfit test
colab_generate.ipynb     Colab notebook: load a trained checkpoint from Google Drive and generate speech (no training)
colab_inference.ipynb    Colab notebook: phones -> audio, text -> phones, text -> audio (no aligner, no preprocessing)
kaggle_train.ipynb       Kaggle notebook: train on all clips over several 12 h sessions (runs kaggle_train.py)
kaggle_train.py          pull from the HF Hub -> preprocess once -> train in <= 6 h sessions, pushing checkpoints (--smoke: test + time estimate)
colab_align.ipynb        Colab notebook (CPU): train the aligner on a sample, align all clips -> pashto_aligned.zip for Kaggle
tts.py                   load a checkpoint and speak from Python: speak_phones / text_to_phones / speak_text
requirements.txt         Python packages for training / synthesis
config/Pashto/           FastSpeech2 configs (preprocess / model / train)
patches/pashto_cleaners.py   Pashto text cleaner appended to FastSpeech2's text/cleaners.py
patches/fastspeech2_pashto.diff  every change made to upstream FastSpeech2, as a diff
data/
  clips/                 759 mp3 clips (1_crop-001.mp3 ... 9_crop-035.mp3)
  metadata.csv           clip|Pashto transcript
  segments.csv           where each clip comes from in the long recording
  lexicon/               pashto-lexicon.txt (word<TAB>phones), phone list, unknown words,
                         pron_overrides.txt (hand-written pronunciations)
  mfa/pashto_acoustic.zip  MFA acoustic model (trained on the 4 demo clips only)
  demo_sentences.txt     the sentences `synthesize` reads by default
  model/demo4/           stats.json + speakers.json of the demo4 run: what tts.py needs besides the
                         checkpoint (`train` now also saves them to runs/<run-name>/)
  sources/               the original Word transcripts (the long recordings aren't in git)
dataset_tools/           how data/ was built (needs the NeMo Pashto G2P model; see below)
```

Nothing else is cloned: FastSpeech2's code, including `FastSpeech2/synthesize.py` and
`FastSpeech2/train.py`, is part of this repo. Created when you run the pipeline
(git-ignored): inside `FastSpeech2/`, the aligner corpus (`raw_data/`), features
(`preprocessed_data/Pashto/`), checkpoints and logs (`output/`), the unzipped vocoder
and the copied configs/lexicon; and `bin/` (micromamba). Results go to `runs/<run-name>/`.

## Quick start on Colab (the 4-clip demo)

1. Push this folder to your git host, or zip it.
2. Open `colab_train.ipynb` in Colab and pick a GPU runtime.
3. Edit `REPO_URL` in the first cell, or upload the zip to `/content`.
   For a private repo, first add a Colab secret `GITHUB_TOKEN`: a fine-grained GitHub token
   with *Contents: Read-only* on this repo. Turn on its *Notebook access*.
4. Run all cells.

The notebook only calls `pipeline.py`. The same steps as commands:

```bash
pip install -r requirements.txt
python pipeline.py setup                       # bundled FastSpeech2: vocoder, configs, lexicon
python pipeline.py install-mfa                 # Montreal Forced Aligner (Linux/Colab)
python pipeline.py corpus --clips "1_crop-00[1-4]"
python pipeline.py align
python pipeline.py preprocess
python pipeline.py train --run-name demo4 --steps 3000 --warmup 1000 --batch-size 4 \
    --log-step 10 --val-step 100 --synth-step 500 --save-step 1000
python pipeline.py synthesize --run-name demo4
```

The two demo outputs are written to `runs/demo4/audio/`:
- `seen_1_crop-001_step3000.wav`: a sentence from a training clip.
- `unseen_10_crop-001_step3000.wav`: a sentence the model never heard.

Each has a matching spectrogram image and text file.

**What to expect from 4 clips (2 minutes of speech).** The model mostly memorizes
them. The seen sentence should be recognisable; the unseen one will likely be
garbled. Good quality needs the full dataset.

## Pipeline stages

| Stage | What it does |
|---|---|
| `setup` | Prepares the bundled `FastSpeech2/`: re-applies `fs2_pashto_tools.py patch`, `modernize` and `symbols` (no-ops, since they are already applied). Unzips the HiFi-GAN universal vocoder. Merges `pron_overrides.txt` into the lexicon. Copies `config/Pashto/`. Safe to re-run. |
| `install-mfa` | Linux/Colab: micromamba plus the conda-forge `montreal-forced-aligner` environment. |
| `corpus --clips ...` | Writes 22.05 kHz wav and normalised `.lab` text for the selected clips. Clips are names or patterns; leave `--clips` out to use all 759. |
| `align` | `mfa align` with `data/mfa/pashto_acoustic.zip`, or `--train-acoustic` to train a new aligner model on the corpus. Then labels silences `sp` and checks every phone. |
| `preprocess` | Runs FastSpeech2's `preprocess.py`. Below 20 clips it holds out 1 clip for validation and also trains on it (`--val-size`, `--[no-]train-on-all`). |
| `train` | Runs FastSpeech2's `train.py`. Flags override `train.yaml`: `--steps --batch-size --warmup --log-step --val-step --synth-step --save-step --restore-step`; `--resume` continues from the latest checkpoint with the run's saved settings and only on the same clips; `--overfit` switches dropout off. Exports metrics when it ends. |
| `metrics` | Re-exports metrics at any time, e.g. while a long run is in progress. |
| `synthesize` | Turns `data/demo_sentences.txt`, `--sentences FILE` (`name|text` lines) or `--text "..."` into wav, through `FastSpeech2/synthesize.py`. Uses the latest checkpoint, or `--step N`. |
| `overfit-test` | Regenerates every training clip with a checkpoint and compares it with the original: audio side by side, spectrograms, metrics. `--step N`, `--clips ...`. See below. |

`all` runs setup → corpus → align → preprocess → train → synthesize in one go.

## What training records

Everything is written to `runs/<run-name>/`:

| File | Contents |
|---|---|
| `metrics/losses.csv` | Every logged step, training and validation. Columns: total loss, mel loss, mel post-net loss, pitch loss, energy loss, duration loss, learning rate. |
| `metrics/loss_curves.png` | Training vs validation curve for each of the 6 losses. |
| `metrics/learning_rate.png` | The learning-rate schedule. |
| `metrics/summary.json` | Last values, best validation step, list of checkpoints. |
| `metrics/train_log.txt`, `metrics/val_log.txt` | FastSpeech2's text logs. |
| `metrics/samples/` | At each synth step and validation step: a spectrogram/pitch/energy plot, the audio rebuilt from the real spectrogram (`*_reconstructed.wav`), and the model's prediction (`*_synthesized.wav`). |
| `config/` | The exact configs used. |
| `audio/` | Output of `synthesize`. |

There is no "accuracy": TTS models are judged by these losses, which measure how
close the predicted spectrogram, pitch, energy and phone durations are to the
real ones, and by listening to the samples.

Live view: `tensorboard --logdir FastSpeech2/output/log/Pashto`. Checkpoints
(about 350 MB each) are in `FastSpeech2/output/ckpt/Pashto/`.

## Overfitting test: regenerate the training clips

```bash
python pipeline.py overfit-test --run-name demo4 --step 3000
```

Needs the checkpoint plus the preprocessed data of the clips it was trained on. On Colab
with the checkpoints on Google Drive, use **`colab_generate.ipynb`**: it links the Drive folder,
recomputes the clips' data (deterministic) and runs this stage. No training is involved. Output goes to `runs/<run-name>/overfit_test/step<N>/`, with six
versions of every clip:

| File | What it is | What it tells you |
|---|---|---|
| `<clip>_1_original.wav` | the recording | the target |
| `<clip>_2_vocoder.wav` | real spectrogram → HiFi-GAN | the best this vocoder can do on this voice |
| `<clip>_3_teacher_forced.wav` | model given the real durations, pitch and energy | how well the spectrogram decoder memorised the clip |
| `<clip>_4_real_durations.wav` | model given only the real durations (pitch/energy predicted) | 4 vs 3 = the pitch/energy predictors |
| `<clip>_5_from_phones.wav` | model alone, from the training phone sequence (with pauses) | the real overfitting test; 5 vs 4 = the duration predictor |
| `<clip>_6_from_text.wav` | model alone, from the Pashto transcript via the lexicon, with pauses at punctuation | 6 vs 5 = the text front end |

Each clip also gets `<clip>_mels.png`, its spectrograms one under the other.

`metrics.csv` / `metrics.json` give, per version:
- **`mel_l1_dtw`:** the mean absolute log-mel difference from the real spectrogram, after
  dynamic time warping lines the frames up. It's on the same scale as the training mel
  loss; lower is closer.
- **`length_ratio`:** generated length ÷ real length.

A well-overfitted model has versions 3–5 close to version 2, both by ear and by
`mel_l1_dtw`, and `length_ratio` near 1.

**Making it overfit.** Continue the same run with dropout off, until the predictors
memorise the clips too:

```bash
python pipeline.py train --run-name demo4 --resume --overfit --steps 10000 \
    --save-step 1000 --val-step 250 --synth-step 1000
python pipeline.py overfit-test --run-name demo4          # latest checkpoint; compare with step 3000
```

- **`--resume`** continues from the newest checkpoint, using the run's saved settings
  (warm-up, batch size), so the learning-rate schedule carries on. It refuses to start if
  `train.txt` holds different clips from the ones recorded in `runs/<run>/train_clips.txt`.
- **`--overfit`** sets the encoder, decoder and duration/pitch/energy-predictor dropout to 0.
  The default config uses 0.2 / 0.2 / 0.5, which works against memorisation; dropout has no
  weights, so the checkpoint loads either way.

## Training on the full dataset

- **Aligner:** `data/mfa/pashto_acoustic.zip` was trained on the 4 demo clips only. For
  all 759 clips, train a new one: `python pipeline.py align --train-acoustic`.
  It's saved to `runs/<run-name>/pashto_acoustic.zip`.
- **Training settings:** use the full config values, e.g.
  `python pipeline.py train --run-name full --steps 100000 --batch-size 16`.
  If the GPU runs out of memory with 30 s clips, lower `--batch-size` to 8.
- **Colab sessions end.** Put `FastSpeech2/output` and `runs` on Google Drive
  (notebook step 3). In each new session, rerun setup/corpus/align/preprocess
  (or keep `FastSpeech2/preprocessed_data` on Drive too), then continue with
  `--restore-step <last saved step>`.
- **Rough timing on a T4:** about 1–1.5 s per step at batch size 16, so 15–35 hours for
  50k–100k steps. A usable voice often appears around 20k–30k steps.
  On a CPU it is about 22 s per step even with only 4 clips, so train on a GPU.

### On Kaggle (`colab_align.ipynb`, then `kaggle_train.ipynb`)

Kaggle GPU sessions end after 12 h, so `kaggle_train.py` trains over several sessions.

1. **Alignments:** use the wav2vec2 ones (`dataset_tools/ctc_to_textgrids.py`, see
   "Rebuilding the dataset"), which runs locally in ~2 minutes:
   ```bash
   python dataset_tools/ctc_to_textgrids.py --ctc-dir ../pashto_dataset/textgrids \
       --out outputs/ctc_textgrids --zip outputs/pashto_aligned_ctc.zip
   ```
   Copy it to `data/pashto_aligned.zip` and commit it (4 MB). A new Kaggle run preprocesses from
   this file; the first session also uploads a copy to the private HF repo. Rebuild the zip after
   changing `data/lexicon/pron_overrides.txt` or `data/excluded_clips.txt`, then start a new
   `RUN_NAME`: a run keeps the features it preprocessed first.
   MFA trained from scratch on this data (`colab_align.ipynb`) gave unusable alignments: speech
   labelled as silence, and on the ~30 s clips words placed in the pauses.
2. **Hugging Face Hub:** training state lives in a private model repo (default
   `speech-itu/pashto-fastspeech2`). It holds `pashto_aligned.zip` (you upload it once),
   `features.tar` (pushed by the first session), `ckpt/<step>.pth.tar` (every 10000th plus the newest),
   `log/` and `runs/full/`. The token is a Kaggle secret, `HF_TOKEN`, with write access to the org.
3. **Smoke test:** in `kaggle_train.ipynb`, keep `SMOKE_TEST = True` and run it interactively. It
   pulls/preprocesses, trains for `SMOKE_MINUTES`, pushes to `smoke/` in the repo every minute, checks a
   checkpoint downloads back, deletes `smoke/`, and prints a checklist and a **time estimate**:
   steps/hour, steps per session, and sessions/weeks for 20k/50k/100k steps.
4. **Train:** `SMOKE_TEST = False`, then **Save & Run All (Commit)**, once per session. Each session
   (at most `--hours`, default 6):
   - pulls the newest checkpoint, logs, `runs/full/` and the features (or the alignments) from the Hub;
   - first session only: preprocesses from the alignments and pushes `features.tar`;
   - trains with `train --save-every-epoch --time-limit <hours left>` (a checkpoint on disk at
     every epoch end), pushes the newest checkpoint every `--push-minutes` (30), and stops itself
     about 25 min before `--hours`, then makes a final push. Old checkpoint versions are squashed
     out of the repo history to keep its storage down.

Each run lives in its own folder on the Hub (`--run-name`, default `v2`): `v2/features.tar`,
`v2/ckpt/` (including `best.pth.tar`, the model with the lowest validation loss, and `best.json`
with its step), `v2/log/`, `v2/runs/v2/`. A new run name starts a fresh run next to the old ones.
Load the best model locally with `tts.load(step="best", run_name="v2")`.

**Why run v2:** the first run (`full`, 30 s clips) memorised its 718 training clips. Validation
loss was flat from step ~2k while training loss kept falling, and the pitch predictor did no
better than a constant on validation clips. Two fixes:
- `preprocess` now cuts clips at pauses into utterances of at most 12 s (`--split-seconds`;
  ~2,000 instead of 718).
- Pitch is tracked in 60–400 Hz (pyworld's default 71–800 Hz gave octave errors), and pitch and
  energy beyond ±4 sd are clipped.

**Why run v3:** v2 (from scratch) had its best validation loss at step 7,000 of 40,000. Generating
the validation utterances from phones alone, step 7k and step 40k are equally close to the real
recordings, and step 40k speaks new text ~10% too fast (overfitted durations). With 3.3 h of
speech, a model trained from scratch stops generalising after a few thousand steps. v3:
- **Starts from ming024's pretrained English FastSpeech2** (LJSpeech, 900k steps; `--init ljspeech`,
  the default). The audio settings match (22.05 kHz, 80 mel bands, hop 256, 8 kHz max), and 96%
  of the weights carry over. That is why the decoder now has 6 layers (`model.yaml`) instead of 4.
  Each Pashto phone embedding starts from its closest English phone; the pitch/energy bin edges
  stay this dataset's own. The checkpoint is loaded with `torch.load(weights_only=True)`, so no
  code in it can run. `pipeline.py train --init-ckpt <file>` does the same anywhere.
- **Stops early:** `step.early_stop_patience` (10,000) in `train.yaml`. Training stops when
  validation loss hasn't improved for that many steps; later Kaggle sessions of a finished run
  print TRAINING FINISHED without training.

**Why run v4:** v3 reached its best validation loss (3.71) at step 8,000 and then stalled, while
training loss kept falling. A data review found label errors that the model can only memorise. The
review decoded every clip with the wav2vec2 phoneme model without the transcript, then compared the
result with the transcript's lexicon phones.
- **Lexicon** (`data/lexicon/pron_overrides.txt`, about 8% of all word tokens):
  - Word-final ـهٔ is one vowel, ə, but the G2P gave `i`, `e`, `a i` or `h i`. For example پهٔ (1,592
    tokens) was `p h i`, کهٔ was `k h i` and څهٔ was `t͡s ə e i`.
  - Other frequent words lost a consonant or got a wrong one: شی was `i`; in هغه/هغې, غ was written ɡ;
    and ح was dropped.
  - Inline `#` comments are now allowed in the overrides file.
- **Excluded clips** (`data/excluded_clips.txt`, 51 clips, ~22 min): the audio has at least 1.4×
  more speech than the transcript. These are untranscribed Arabic openings, poetry whose lines are
  chanted twice but written once, and skipped passages. `ctc_to_textgrids.py --exclude` skips them.
  The rebuilt `data/pashto_aligned.zip` no longer has clips labelled at 3-6 phones/s.
- **Validation split:** it is now seeded, and whole clips go to validation. Before, every run held
  out different utterances, and pieces of the same clip were in both train and val. Validation losses
  of v4 and later runs are comparable with each other, but not with v3 or earlier.
- **Kaggle** preprocesses from the git repo's `data/pashto_aligned.zip`. The Hub copy is uploaded only
  once, so it would be out of date.

Older runs (demo4, full, v2) have 4 decoder layers. `tts.load` reads the layer count from the
run's saved `model.yaml`, or else from the checkpoint.

`--save-every-epoch`, `--keep-last` and `--time-limit` work on any machine, Colab included. `align`
now passes `--single_speaker` to MFA. Without it, MFA splits the work by speaker, so with one
speaker it used only one of the `--jobs` processes.

## Changes to FastSpeech2 and the configs

The bundled `FastSpeech2/` already contains these changes. The full diff against upstream
is `patches/fastspeech2_pashto.diff`. `fs2_pashto_tools.py patch` applies them to a fresh
upstream checkout; it is idempotent and aborts if the code doesn't match what it expects:

- **`text/cleaners.py`:** adds `pashto_cleaners`, the same word normalisation the
  lexicon and aligner used.
- **`text/symbols.py`:** replaced by the 37 Pashto phones plus `sp`/`spn`/`sil`
  (the `symbols` command).
- **librosa calls:** `modernize` rewrites them to keyword arguments for
  librosa ≥ 0.10 / 1.0, including `pad_center`, the call that crashed `preprocess.py`.
- **`train.py`:** runs on a handful of clips (the original requires
  `batch_size × 4 < clips`) and logs the learning rate.
- **`synthesize.py`:** adds a Pashto (`language: "ps"`) text front end and `--name`. The front
  end inserts a pause (`sp`, the aligner's silence label) at punctuation; without it, text
  input has no pauses at all, while this speaker pauses a lot.
- **`utils/tools.py`:** energy targets are cast to float32 like pitch. Without this,
  normalised energy is float64 under NumPy 2, and training on a GPU fails with
  `Found dtype Double but expected Float`.
- **`utils/model.py`, `audio/stft.py`:** checkpoints load on CPU and with
  PyTorch ≥ 2.6 (`weights_only=False` for FastSpeech2's own checkpoints), and the
  STFT no longer requires CUDA.

Config: pitch and energy are now `phoneme_level` with normalisation and
`linear` quantisation, as in FastSpeech2's default LJSpeech config. With the
earlier `frame_level` + `log` settings, silent frames keep pitch 0, and the
model's log-spaced pitch bins start at log(0), which is NaN.

## Running locally (no GPU)

Every stage runs on CPU; only training is slow.

```bash
pip install -r requirements.txt            # plus a CPU build of torch
conda create -n aligner -c conda-forge montreal-forced-aligner
python pipeline.py setup
python pipeline.py corpus --clips "1_crop-00[1-4]"
python pipeline.py align --mfa "conda run -n aligner mfa"
python pipeline.py preprocess
python pipeline.py train --run-name cpu_test --steps 30 --log-step 5 --val-step 10 --synth-step 20 --save-step 30
python pipeline.py synthesize --run-name cpu_test
```

## Rebuilding the dataset (`dataset_tools/`)

This is how `data/` was made from the 18 long recordings and their Word transcripts. It
needs the NeMo Pashto G2P model
([TBOGamer22/nemo-pashto-g2p-conformer](https://huggingface.co/TBOGamer22/nemo-pashto-g2p-conformer)),
so run it on Colab from that model's folder:

```bash
python dataset_tools/build_dataset.py --sources <folder with n.docx + n_crop.mp3> --out-dir pashto_dataset
```

It runs, per recording:
1. `docx_to_alignment.py`: G2P plus wav2vec2 forced alignment, giving a phoneme TextGrid.
2. `make_chunks_metadata.py`: cuts the recording into ~30 s clips at real pauses and writes `metadata.csv`.

Then, once for everything, `make_lexicon.py` builds the word→phone lexicon,
mapping rare G2P phones into the 37-phone set.
`align_chunks.py` (per-clip wav2vec2 TextGrids) is kept for reference.

`ctc_to_textgrids.py` turns the per-clip wav2vec2 TextGrids (one 20 ms spike per phoneme,
labelled with the aligner's tokens) into FastSpeech2 TextGrids. It runs locally, no G2P needed:
- Each clip's transcript goes through the lexicon to get its phones. These are matched
  character by character to the timed tokens; unmatched phones are interpolated.
- Each phone lasts until the next one starts. Quiet stretches become `sp`, and so do unvoiced
  breaths/noise that a phone would otherwise absorb.
- Where a phone is still too long (voiced speech missing from the transcript, or sung/recited
  passages), the clip keeps only its longest clean stretch. The rest is labelled `sp`, which
  `preprocess.py` trims off.

On the 759 clips: 756 kept, 228 of them trimmed, 3 dropped, 86% of the speech kept.
