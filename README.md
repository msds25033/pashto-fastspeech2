# Pashto FastSpeech2

Pashto text-to-speech built on [ming024/FastSpeech2](https://github.com/ming024/FastSpeech2) with
the universal HiFi-GAN vocoder. It is trained on a single-speaker Pashto dataset: 759 clips of about
30 s each, cut from 18 long recordings, about 5.7 h in total.

The repo contains everything from the raw recordings to synthesized speech: the dataset, a
pronunciation lexicon, the alignments, a bundled and patched FastSpeech2, a training pipeline
(Kaggle, Colab or local), and an evaluation notebook with listening samples.

**Current model: `v4`.** It was trained on Kaggle, starting from the pretrained English LJSpeech
FastSpeech2, and is stored in the private Hugging Face repo `Speech-itu/pashto-fastspeech2`. Its
best checkpoint is at step 13,000. See [Evaluation](#evaluation) for how good it is.

## Contents

- [Repository layout](#repository-layout)
- [How the pipeline works](#how-the-pipeline-works)
- [Setup](#setup)
- [Generate speech](#generate-speech)
- [Evaluation](#evaluation)
- [Training](#training)
- [Further documentation](#further-documentation)

## Repository layout

```
README.md
requirements.txt          Python packages for training and synthesis
src/                      the project's code
  pipeline.py             one CLI for every step: setup -> corpus -> align -> preprocess -> train -> synthesize / overfit-test
  tts.py                  Python API for synthesis: load / text_to_phones / speak_text / speak_long / speak_phones
  kaggle_train.py         multi-session training on Kaggle, with checkpoints on the HF Hub
  fs2_pashto_tools.py     applies the Pashto patches to FastSpeech2 (run by setup)
  fs2_overfit_test.py     regenerates training clips and compares them with the originals
  dataset_tools/          how data/ was built: G2P, wav2vec2 alignment, lexicon, TextGrids, pause table
lib/                      third-party code
  FastSpeech2/            ming024/FastSpeech2 (commit d4e79eb), bundled and already patched for Pashto
  patches/                pashto_cleaners.py + fastspeech2_pashto.diff (all changes vs upstream)
config/Pashto/            FastSpeech2 configs: preprocess.yaml, model.yaml, train.yaml
data/                     clips, transcripts, lexicon, alignments (pashto_aligned.zip), pause table
notebooks/
  kaggle_train.ipynb      training on Kaggle (runs src/kaggle_train.py)
evaluation/
  modelanalysis.ipynb     Colab: load v4 from the HF Hub, try sentences, export evaluation samples
  metrics.py              WER / CER (MMS ASR), MCD, F0PCC on train and validation utterances
  eval_samples/           the exported samples + manifest.csv
docs/                     detailed documentation (dataset, training, run history, FastSpeech2 changes)
archive/                  older notebooks and outputs, kept for reference (see archive/README.md)
```

Created when you run things (git-ignored):
- inside `lib/FastSpeech2/`: `raw_data/`, `preprocessed_data/`, `output/` (checkpoints and logs),
  the unzipped vocoder, and the copied configs and lexicon;
- `runs/<run-name>/` (metrics, configs, audio), `outputs/` (build outputs) and `bin/` (micromamba).

## How the pipeline works

```
18 recordings + Word transcripts
   │  src/dataset_tools/build_dataset.py       G2P (NeMo) + wav2vec2 forced alignment, cut into ~30 s clips
   ▼
data/clips/*.mp3 + metadata.csv + lexicon/
   │  src/dataset_tools/ctc_to_textgrids.py    phone durations from the wav2vec2 alignment, pauses as "sp",
   │                                           clips in excluded_clips.txt skipped
   ▼
data/pashto_aligned.zip  (TextGrids)           src/dataset_tools/make_pause_table.py -> data/pauses.tsv
   │  src/pipeline.py corpus + preprocess      cut clips at pauses into utterances of <= 12 s; mel, pitch,
   │                                           energy, durations; seeded train/val split by whole clip
   ▼
features  (train.txt, val.txt, mel/, pitch/, energy/, duration/)
   │  src/pipeline.py train                    starts from LJSpeech FastSpeech2; keeps best.pth.tar
   │  (on Kaggle: src/kaggle_train.py)         (lowest validation loss); stops early
   ▼
checkpoint + runs/<run>/stats.json            (Kaggle: HF Hub Speech-itu/pashto-fastspeech2/<run>/)
   │  src/tts.py                               text -> lexicon phones (+ predicted pauses) -> FastSpeech2
   │                                           -> mel -> HiFi-GAN -> 22.05 kHz audio
   ▼
speech  ──►  evaluation/modelanalysis.ipynb    listening samples + manifest
```

The main points:
- **Phones come from the lexicon.** At synthesis, each word is looked up in
  `data/lexicon/pashto-lexicon.txt` (plus `pron_overrides.txt`). A word that isn't there is skipped
  with a warning. The model knows 37 Pashto phones plus `sp` (pause).
- **The training labels must match the synthesis phones.** The TextGrids are built from the same
  lexicon. If you change the lexicon, rebuild `data/pashto_aligned.zip` and train a new run (see
  [docs/dataset.md](docs/dataset.md)).
- **Pauses.** The model only pauses where the phone sequence contains `sp`. The transcripts have
  almost no punctuation, so `tts.speak_text` adds `sp` where this speaker usually pauses: after
  clause-final verbs (شی, وی, کوی) and before conjunctions (نو, اؤ, لېکن).

**Data:** 1,808 utterances (675 clips, 4.11 h) for training and 97 utterances (33 whole clips,
13 min) for validation, i.e. 5% of the utterances. 51 clips are
excluded because their transcript doesn't match the audio. Details: [docs/dataset.md](docs/dataset.md).

## Setup

### Colab (inference and evaluation)

1. Add Colab secrets (key icon in the left bar), each with *Notebook access* on:
   - **`HF_TOKEN`:** a Hugging Face token with read access to `Speech-itu/pashto-fastspeech2`.
   - **`GITHUB_TOKEN`:** only if this GitHub repo is private. Use a fine-grained token with
     *Contents: Read-only*.
2. Open `evaluation/modelanalysis.ipynb`. A CPU runtime is enough for synthesis.
3. Its first cell clones the repo, installs `requirements.txt`, runs `python src/pipeline.py setup`
   and downloads the v4 checkpoint.

### Local

Python 3.10–3.12. All commands run from the repo root.

```bash
git clone https://github.com/msds25033/pashto-fastspeech2.git
cd pashto-fastspeech2
pip install -r requirements.txt          # plus a CPU or CUDA build of torch for your machine
python src/pipeline.py setup             # vocoder, configs and lexicon into lib/FastSpeech2/; safe to re-run
```

To use v4, download its files from the Hub into the places `tts.load` looks:

```bash
hf auth login                            # a token with read access to Speech-itu
hf download Speech-itu/pashto-fastspeech2 v4/ckpt/best.pth.tar v4/runs/v4/stats.json \
    v4/runs/v4/speakers.json v4/runs/v4/config/model.yaml --local-dir hf_v4
mkdir -p lib/FastSpeech2/output/ckpt/Pashto runs/v4/config
cp hf_v4/v4/ckpt/best.pth.tar lib/FastSpeech2/output/ckpt/Pashto/
cp hf_v4/v4/runs/v4/stats.json hf_v4/v4/runs/v4/speakers.json runs/v4/
cp hf_v4/v4/runs/v4/config/model.yaml runs/v4/config/
```

After changing `data/lexicon/pron_overrides.txt`, rerun `python src/pipeline.py setup` so synthesis
uses the new pronunciations.

## Generate speech

```python
import sys; sys.path.insert(0, "src")            # from the repo root
import tts

tts.load(step="best", run_name="v4")            # or step=13000; None = latest checkpoint

print(tts.text_to_phones("نن ورځ ډېره ښهٔ ده۔"))  # check the phones; warns about unknown words
wav = tts.speak_text("نن ورځ ډېره ښهٔ ده۔", pitch=1.5)   # int16 numpy array at tts.SR (22050 Hz)
wav = tts.speak_long(paragraph, pitch=1.5)      # any length: one sentence at a time
wav = tts.speak_phones("{n a n sp w r a d͡z}")  # straight from phones

import soundfile as sf; sf.write("out.wav", wav, tts.SR)
```

| Option | Default | Effect |
|---|---|---|
| `pitch` | 1.0 | Scales the pitch contour around the speaker's mean. **1.5 is recommended:** v4 predicts about half of the speaker's pitch range. Above about 1.7 it becomes unstable. |
| `speed` | 1.0 | Above 1 is faster, below 1 slower. Try 0.9 if it sounds rushed. |
| `energy` | 1.0 | Scales loudness variation. |
| `pauses` | True | Adds pauses where the speaker usually pauses (`add_pauses`, from `data/pauses.tsv`). With False, pauses go only at punctuation. |
| `gap` (`speak_long`) | 0.4 | Seconds of silence between sentences. |

Use `speak_long` for anything longer than a sentence or two. The model was trained on utterances of
12 s or less, and a single pass can produce at most about 35 s.

From the command line, `python src/pipeline.py synthesize --run-name v4 --text "..."` writes wav
files to `runs/v4/audio/`.

## Evaluation

### `evaluation/modelanalysis.ipynb`

Run it on Colab with the `HF_TOKEN` secret.

| Cell | What it does |
|---|---|
| Setup | Clones the repo, runs `src/pipeline.py setup`, downloads v4 (`best.pth.tar`, stats, `model.yaml`) and calls `tts.load(step="best", run_name="v4")`. |
| Lexicon fixes | `set_word(word, phones)` adds or fixes a lexicon entry for this session (the `EXTRA` dict). For a permanent fix, add the word to `data/lexicon/pron_overrides.txt`. |
| Try sentences | Type a sentence (`TEXT`) or a list (`SENTS`) and listen; prints the phones. |
| Export | Downloads `v4/features.tar` for the real train/val lists and mels, synthesizes every group below, and downloads `eval_samples.zip`. To evaluate another checkpoint, set `TAG`. |

### `evaluation/eval_samples/`

| Folder | What's in it | What it tests |
|---|---|---|
| `seen/` | 20 random training utterances: `<n>_<id>_synth_best.wav` (model from text) and `<n>_<id>_real_mel_vocoded.wav` (real spectrogram through HiFi-GAN) | Memorisation: how close the model gets on text it trained on |
| `unseen_val/` | 20 validation utterances, same two versions | Generalisation to held-out recordings |
| `unseen_new/` | 17 new sentences (`new01`–`new17`), synth only | Generalisation to new text (no recording exists) |
| `unseen_new_long/` | 5 new paragraphs of 62–70 words (`long_weather`, `long_education`, `long_story`, `long_health`, `long_travel`), about 20–23 s each, synth only (`tts.speak_long`, `pitch=1.5`, with pauses) | Long-form speech on new text: pauses, pacing and stability over many sentences |

Notes on the samples:
- The selection keeps utterances of 5–30 words with every word in the lexicon. `manifest.csv` has
  one row per file: `group, n, id, condition, text, file`.
- `real_mel_vocoded` is the best this vocoder can do on this voice. Judge the synthesized version
  against it, not against the original mp3.
- The `seen`, `unseen_val` and `unseen_new` samples were exported before pauses were added to
  `speak_text`. Rerun the export cell to get them with pauses.
- The `NEW_LONG` paragraphs use only words in the lexicon. A word that isn't in it would be skipped.

### v4 results

Each sample was decoded with a wav2vec2 phoneme recogniser (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`,
without the text) and compared with the sentence's lexicon phones. Pitch and timing were also
measured. Medians per utterance:

| | Phone error | Pitch range (sd, semitones) | Phones/s | Voiced share |
|---|---|---|---|---|
| Real (`real_mel_vocoded`), seen | 0.51 | 5.6 | 14.2 | 0.62 |
| Real, validation | 0.51 | 5.1 | 14.3 | 0.66 |
| Synth, seen | 0.51 | 3.0 | 16.1 | 0.79 |
| Synth, validation | 0.48 | 2.8 | 15.8 | 0.80 |
| Synth, new sentences | 0.50 | 3.0 | 14.2 | 0.83 |
| Synth, new, `pitch=1.5` | 0.54 | 4.4 | 14.2 | 0.69 |

- **Pronunciation:** as intelligible as the real recordings, on seen, validation and new text. A
  phone error of about 0.5 is the recogniser's own noise level for Pashto: real speech scores the
  same.
- **Little spectral memorisation:** synth-to-real spectral distance is about the same for seen
  and validation utterances (MCD 8.0 vs 8.4 dB, below). Pitch contours of training utterances are
  partly memorised (F0PCC 0.70 vs 0.31).
- **Intonation is flat:** about half the speaker's pitch range. The validation pitch loss stayed at
  the level of always predicting the mean pitch. `pitch=1.5` restores most of the range.
- **Over-voiced:** some unvoiced consonants come out voiced, which sounds buzzy. Fine-tuning
  HiFi-GAN on this speaker is the most likely fix.
- **Duration:** without pauses, synth was about 0.62–0.66× the real length. With the pause model it
  is 0.90–1.03×.

### Objective metrics: WER, MCD, F0PCC

Computed on all 97 validation utterances and a random sample of 200 of the 1,808 training
utterances (seed 0). Each utterance is scored in three versions:

- **Real:** the recording, trimmed to its speech as preprocessing trims it. This is the reference.
- **Vocoded:** the real mel-spectrogram through HiFi-GAN. This is the ceiling the vocoder allows.
- **Synth:** v4 (step 13,000) from the utterance's phone sequence, through HiFi-GAN.

| Split | Version | WER ↓ | CER ↓ | MCD (dB) ↓ | F0PCC ↑ | F0 RMSE (Hz) ↓ |
|---|---|---|---|---|---|---|
| Train (200 utt., 0.46 h) | Real | 0.60 | 0.29 | – | – | – |
| | Vocoded | 0.65 | 0.33 | 5.41 ± 0.82 | 0.88 ± 0.11 | 13.5 |
| | Synth | 0.71 | 0.38 | 8.00 ± 1.41 | 0.70 ± 0.23 | 24.1 |
| Validation (97 utt., 0.22 h) | Real | 0.57 | 0.27 | – | – | – |
| | Vocoded | 0.62 | 0.29 | 5.27 ± 0.77 | 0.89 ± 0.09 | 13.0 |
| | Synth | 0.63 | 0.27 | 8.38 ± 1.47 | 0.31 ± 0.23 | 38.3 |

WER and CER are corpus-level. MCD, F0PCC and F0 RMSE are per-utterance means ± sd.

How each metric was computed:

- **WER / CER:**
  - The ASR is MMS (`facebook/mms-1b-all`, Pashto adapter `pus`), greedy CTC.
  - Reference and ASR output are split into words like the lexicon, with diacritics removed and
    letter variants folded (ي/ی/ې/ۍ, ګ/گ, ...).
  - CER is computed on the words joined without spaces.
- **MCD:**
  - Mel-cepstrum of order 24 (all-pass α = 0.455), taken from the WORLD spectral envelope; c0 is
    excluded.
  - Frames are aligned to the real recording by DTW.
  - MCD = 10/ln10 · √(2 Σ (Δc)²), averaged over frames.
- **F0PCC / F0 RMSE:**
  - F0 is tracked with WORLD (DIO + StoneMask, 60–400 Hz, 256-sample hop).
  - Pearson correlation and RMSE are taken along the same DTW path, on frames voiced in both
    versions.

What the numbers show:

- **The absolute WER is high even for the real recordings (0.57–0.60):**
  - MMS isn't trained on this speaker's dialect or spelling. The dataset writes کښې, مونږ and اؤ
    where the ASR writes کې, موږ and او.
  - Compare synth with real, not with zero. On validation, synth is within 6 points of real WER
    and matches its CER.
- **The vocoder costs about 5 dB MCD and 0.04 WER.** That is the floor for any acoustic model
  paired with the universal HiFi-GAN.
- **Spectrum:**
  - Synth MCD is about 8 dB, similar for train and validation. The model reproduces the spectrum
    without having memorised the training utterances.
  - For reference, single-speaker FastSpeech2 systems trained on 20+ h usually report 5–7 dB.
- **Pitch:**
  - On training utterances, the predicted pitch contour follows the real one (F0PCC 0.70).
  - On validation it barely does (0.31). Higher than 0 means the general declination is right,
    but the model doesn't predict this speaker's actual intonation of new sentences.
  - This matches the flat-intonation finding above. F0PCC against one particular reading is
    strict, since other contours could also sound natural.

To reproduce, run [`evaluation/metrics.py`](evaluation/metrics.py) from the repo root after the
[Local](#local) setup. It needs `pip install transformers rapidfuzz`, and `hf auth login` to fetch
`v4/features.tar`.

```bash
python evaluation/metrics.py                         # 97 validation + 200 training utterances
python evaluation/metrics.py --n-train 50 --limit 5  # quick check
```

- **Where things go:** `runs/metrics/summary.json`, plus `per_utterance.csv` with each ASR
  transcript.
- **Real recordings:** cut from `data/clips/` exactly as `pipeline.py preprocess` cuts them.
- **Run time:** about 2.7 h on CPU. The MMS model (about 4 GB) is downloaded on first use.

## Training

**On Kaggle** (how v4 was trained): open `notebooks/kaggle_train.ipynb`, add the `HF_TOKEN`
secret (write access to `Speech-itu`) and set `RUN_NAME`. Run it once with `SMOKE_TEST = True`,
then commit it once per session with `SMOKE_TEST = False`. `src/kaggle_train.py` pulls the state
from the Hub, trains for up to `HOURS`, and pushes the checkpoints back. It stops by itself once
validation loss stops improving.

**Locally or on Colab**, the same steps as commands:

```bash
python src/pipeline.py setup
python -c "import zipfile; zipfile.ZipFile('data/pashto_aligned.zip').extractall('lib/FastSpeech2')"
python src/pipeline.py corpus                    # or --clips 1_crop-001 1_crop-002 ... for a test
python src/pipeline.py preprocess
python src/pipeline.py train --run-name myrun --steps 100000 --batch-size 16
python src/pipeline.py synthesize --run-name myrun
```

Results go to `runs/<run-name>/`: loss CSVs and curves, configs, `stats.json`, samples and audio.
Checkpoints go to `lib/FastSpeech2/output/ckpt/Pashto/`. Training on a CPU takes about 20 s per
step, so use a GPU for real runs.

Full details are in [docs/training.md](docs/training.md): the Kaggle session flow, every
`src/pipeline.py` stage and option, what training records, the overfitting test, and the original
4-clip MFA demo.

## Further documentation

| Document | Contents |
|---|---|
| [docs/dataset.md](docs/dataset.md) | `data/` contents, train/validation sizes, changing the lexicon or exclusions, rebuilding the dataset with `src/dataset_tools/` |
| [docs/training.md](docs/training.md) | Kaggle and local training, `src/pipeline.py` stage reference, training outputs, overfitting test |
| [docs/history.md](docs/history.md) | Runs demo4 → v4: what changed each time and why |
| [docs/fastspeech2-changes.md](docs/fastspeech2-changes.md) | Every change made to the bundled FastSpeech2 and the configs |
| [archive/README.md](archive/README.md) | The older notebooks and outputs, and what replaced them |
