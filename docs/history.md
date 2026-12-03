# Run history

| Run | Change | Outcome |
|---|---|---|
| `demo4` | 4 clips, MFA alignments | Pipeline test. It memorises the clips, and unseen text comes out garbled. |
| `full` | All clips as 30 s utterances, trained from scratch | Validation loss flat from about step 2k while training loss kept falling: it memorised its 718 training clips. |
| `v2` | Utterances cut to 12 s or less; pitch range 60–400 Hz; outlier clipping | Best at step 7k of 40k. Later steps speak new text ~10% too fast (overfitted durations). |
| `v3` | Starts from pretrained LJSpeech FastSpeech2; 6-layer decoder; early stopping | Best validation loss 3.71 at step 8k, then flat. |
| `v4` | Lexicon fixes; 51 mismatched clips excluded; seeded whole-clip validation split | Best validation loss 3.83 at step 13k (not comparable with v3: different validation set). Intelligible on new text; flat intonation. **Current model.** |

Older runs (demo4, full, v2) have 4 decoder layers. `tts.load` reads the depth from the run's
`model.yaml`, or else from the checkpoint.

## v2: shorter utterances, cleaner pitch

The first run (`full`, 30 s clips) memorised its training clips, and on validation clips the pitch
predictor did no better than a constant. Two changes:
- `preprocess` now cuts clips at pauses into utterances of at most 12 s (`--split-seconds`), about
  2,000 instead of 718.
- Pitch is tracked in 60–400 Hz, because pyworld's default of 71–800 Hz gave octave errors. Pitch
  and energy beyond ±4 sd are clipped.

## v3: pretrained start, early stopping

v2, trained from scratch, had its best validation loss at step 7,000 of 40,000. With 3.3 h of
speech, a model trained from scratch stops generalising after a few thousand steps. Two changes:
- **Starts from ming024's pretrained English FastSpeech2** (LJSpeech, 900k steps; `--init
  ljspeech`, the default).
  - The audio settings match (22.05 kHz, 80 mel bands, hop 256, 8 kHz max), and 96% of the weights
    carry over. That is why the decoder now has 6 layers.
  - Each Pashto phone embedding starts from its closest English phone. The pitch and energy bin
    edges stay this dataset's own.
  - The checkpoint is loaded with `torch.load(weights_only=True)`, so no code in it can run.
- **Stops early:** training ends when validation loss hasn't improved for
  `step.early_stop_patience` (10,000) steps.

## v4: data fixes

v3 reached its best validation loss at step 8,000 and then stalled. A data review decoded every
clip with the wav2vec2 phoneme model, without the transcript, and compared the result with the
transcript's lexicon phones. It found label errors the model could only memorise.
- **Lexicon** (`data/lexicon/pron_overrides.txt`, about 8% of all word tokens):
  - Word-final ـهٔ is one vowel, ə, but the G2P gave `i`, `e`, `a i` or `h i`. For example پهٔ (1,592
    tokens) was `p h i`, and کهٔ was `k h i`.
  - Other frequent words lost a consonant or got a wrong one: شی was `i`; in هغه/هغې, غ was written
    ɡ; ح was dropped.
- **Excluded clips** (`data/excluded_clips.txt`, 51 clips, ~22 min): the audio has at least 1.4× more
  speech than the transcript. These are untranscribed Arabic openings, poetry chanted twice but
  written once, and skipped passages.
- **Validation split:** now seeded, with whole clips going to validation. Before, every run held out
  different utterances, and pieces of the same clip landed in both train and validation.
- **Kaggle** preprocesses from the git repo's `data/pashto_aligned.zip`.

## After v4 (inference only, no retraining)

- The pitch, energy and speed controls in `tts.speak_text`. `pitch=1.5` restores most of the
  intonation range.
- An upstream bug fix: the energy control was scaled by the pitch setting.
- The pause model (`data/pauses.tsv`, `tts.add_pauses`): synthesized speech had no pauses and was
  about 35% shorter than the recordings.
- `tts.speak_long` for paragraphs.
- The pronunciation fix for ورځ. The model already picks it up after `src/pipeline.py setup`; it
  reaches the training labels only in a new run.
