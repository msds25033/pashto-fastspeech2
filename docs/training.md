# Training

## On Kaggle (`notebooks/kaggle_train.ipynb`)

This is how v4 was trained. Kaggle GPU sessions end after 12 h, so `src/kaggle_train.py` trains
over several sessions and keeps its state in the HF Hub repo (default
`speech-itu/pashto-fastspeech2`).

1. Add a Kaggle secret **`HF_TOKEN`** with write access to the `Speech-itu` org.
2. Open `notebooks/kaggle_train.ipynb` and set `RUN_NAME`. A new name starts a fresh run, in a new
   folder on the Hub.
3. **Smoke test:** keep `SMOKE_TEST = True` and run it interactively. It preprocesses, trains for
   `SMOKE_MINUTES`, pushes to and pulls back from the Hub, deletes the test files, and prints a
   checklist and a time estimate (steps per hour, sessions needed).
4. **Train:** set `SMOKE_TEST = False`, then **Save & Run All (Commit)**, once per session. Each
   session runs for at most `HOURS` and:
   - pulls the newest checkpoint, `best.json`, logs, `runs/<run>/` and the features from the Hub;
   - in the first session only, preprocesses from `data/pashto_aligned.zip` (from git) and pushes
     `features.tar`;
   - trains with `src/pipeline.py train`, starting from ming024's pretrained English LJSpeech
     FastSpeech2 (`--init ljspeech`), with a checkpoint at every epoch end;
   - pushes the newest checkpoint every `PUSH_MINUTES`, plus once more about 25 min before the
     session ends;
   - keeps `best.pth.tar`, the model with the lowest validation loss, plus `best.json`;
   - stops for good when validation loss hasn't improved for `step.early_stop_patience` (10,000)
     steps in `config/Pashto/train.yaml`. Later sessions then print TRAINING FINISHED.

On a T4, a step at batch size 16 takes about 1–1.5 s.

Layout of a run on the Hub:

```
<run>/features.tar          preprocessed features (train.txt, val.txt, mel/, pitch/, energy/, duration/)
<run>/ckpt/<step>.pth.tar   every save_step-th checkpoint plus the newest
<run>/ckpt/best.pth.tar     lowest validation loss (+ best.json with its step)
<run>/log/                  TensorBoard logs
<run>/runs/<run>/           configs, metrics, stats.json, speakers.json
```

## Locally or on Colab

Every stage also runs locally; only training needs a GPU to be practical (about 20 s per step on
a CPU). Kaggle's first session does the same as this:

```bash
pip install -r requirements.txt
python src/pipeline.py setup
# alignments -> where preprocess expects them
python -c "import zipfile; zipfile.ZipFile('data/pashto_aligned.zip').extractall('lib/FastSpeech2')"
python src/pipeline.py corpus                      # all clips; or --clips 1_crop-001 1_crop-002 ...
python src/pipeline.py preprocess
python src/pipeline.py train --run-name myrun --steps 100000 --batch-size 16 \
    --init-ckpt <LJSpeech_900000.pth.tar>          # optional: start from pretrained LJSpeech
python src/pipeline.py synthesize --run-name myrun --text "نن ورځ ډېره ښهٔ ده۔"
```

Continue an interrupted run with `--resume`, or with `--restore-step N`.

**The 4-clip MFA demo** (`demo4`) is the original pipeline test. It aligns 4 clips with Montreal
Forced Aligner and memorises them:

```bash
python src/pipeline.py install-mfa                 # Linux/Colab; locally: conda create -n aligner -c conda-forge montreal-forced-aligner
python src/pipeline.py corpus --clips "1_crop-00[1-4]"
python src/pipeline.py align                       # locally: --mfa "conda run -n aligner mfa"
python src/pipeline.py preprocess
python src/pipeline.py train --run-name demo4 --steps 3000 --warmup 1000 --batch-size 4 \
    --log-step 10 --val-step 100 --synth-step 500 --save-step 1000
python src/pipeline.py synthesize --run-name demo4
```

## `src/pipeline.py` stages

Common options: `--run-name` (results go to `runs/<run-name>/`), `--fs2-dir` (default
`lib/FastSpeech2`) and `--data-dir` (default `data`).

| Stage | What it does |
|---|---|
| `setup` | Prepares `lib/FastSpeech2/`: re-applies the patches (a no-op), unzips HiFi-GAN, merges `pron_overrides.txt` into the lexicon and copies `config/Pashto/`. Safe to re-run. |
| `install-mfa` | Linux/Colab: micromamba (into `bin/`) plus the `montreal-forced-aligner` environment. |
| `corpus --clips ...` | Writes 22.05 kHz wav and normalised `.lab` files for the selected clips (names or patterns; all 759 by default; `--sample N`). |
| `align` | `mfa align` with `data/mfa/pashto_acoustic.zip`, or `--train-acoustic` to train a new model. Labels silences `sp` and checks every phone. |
| `preprocess` | Cuts clips at pauses into utterances of up to `--split-seconds` (12), then runs FastSpeech2's `preprocess.py`. Also `--val-size` and `--[no-]train-on-all`. |
| `train` | FastSpeech2's `train.py`. Overrides: `--steps --batch-size --warmup --log-step --val-step --synth-step --save-step --restore-step`. Also `--resume` (continue with the run's saved settings), `--overfit` (dropout off), `--init-ckpt FILE`, `--early-stop-patience`, `--save-every-epoch`, `--keep-last`, `--time-limit HOURS`. |
| `metrics` | Re-exports the loss curves and CSVs at any time. |
| `synthesize` | `data/demo_sentences.txt`, `--sentences FILE` (`name\|text` lines) or `--text "..."` to wav in `runs/<run>/audio/`. Options: `--step N`, `--duration-control`. |
| `overfit-test` | Regenerates training clips and compares them with the originals (below). `--step N`, `--clips ...`, `--phones-only`. |
| `all` | setup → corpus → align → preprocess → train → synthesize. |

## What training records

Everything goes to `runs/<run-name>/` (on Kaggle also to `<run>/runs/<run>/` on the Hub).
Checkpoints are in `lib/FastSpeech2/output/ckpt/Pashto/`; for a live view, run
`tensorboard --logdir lib/FastSpeech2/output/log/Pashto`.

| File | Contents |
|---|---|
| `metrics/losses.csv` | Every logged step, train and validation: total, mel, mel post-net, pitch, energy and duration loss, plus learning rate. |
| `metrics/loss_curves.png`, `learning_rate.png` | Train vs validation curves; the LR schedule. |
| `metrics/summary.json` | Last values, best validation step, checkpoints. |
| `metrics/samples/` | At synth/validation steps: plots, `*_reconstructed.wav` (real mel) and `*_synthesized.wav`. |
| `config/` | The exact configs used. `tts.load` reads `model.yaml` from here. |
| `stats.json`, `speakers.json` | Pitch/energy statistics. Synthesis needs them along with the checkpoint. |
| `audio/` | Output of `synthesize`. |

TTS has no accuracy figure. The losses measure how close the predicted spectrogram, pitch, energy
and durations are to the real ones; listening is the final test.

## Overfitting test

```bash
python src/pipeline.py overfit-test --run-name demo4 --step 3000
```

This test regenerates training clips in six versions, which shows which component loses quality.
It needs the checkpoint and the clips' preprocessed data. Output goes to
`runs/<run>/overfit_test/step<N>/`.

| File | What it is | What it tells you |
|---|---|---|
| `<clip>_1_original.wav` | the recording | the target |
| `<clip>_2_vocoder.wav` | real spectrogram → HiFi-GAN | the vocoder's ceiling |
| `<clip>_3_teacher_forced.wav` | real durations, pitch and energy | the spectrogram decoder |
| `<clip>_4_real_durations.wav` | real durations only | 4 vs 3: the pitch/energy predictors |
| `<clip>_5_from_phones.wav` | the model alone, from the training phones | 5 vs 4: the duration predictor |
| `<clip>_6_from_text.wav` | the model alone, from the transcript via the lexicon | 6 vs 5: the text front end |

`metrics.csv` gives two numbers per version:
- `mel_l1_dtw`: the log-mel distance to the real spectrogram after time alignment, on the same
  scale as the mel loss;
- `length_ratio`: generated length ÷ real length.

`train --resume --overfit` continues a run with dropout off, to test memorisation.
