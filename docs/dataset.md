# Dataset

## What's in `data/`

| Path | Contents |
|---|---|
| `clips/` | 759 mp3 clips of ~30 s (`1_crop-001.mp3` … `9_crop-035.mp3`), cut from 18 long recordings of one speaker, ~5.7 h |
| `metadata.csv` | `clip.mp3\|Pashto transcript` |
| `segments.csv` | where each clip comes from in its long recording |
| `excluded_clips.txt` | 51 clips whose transcript doesn't match the audio, with the reason; left out of training |
| `pashto_aligned.zip` | FastSpeech2 TextGrids (phones with durations, pauses as `sp`) for the 708 usable clips: training preprocesses from this file |
| `pauses.tsv` | per word, how often the speaker pauses after / before it (`tts.add_pauses`) |
| `lexicon/pashto-lexicon.txt` | word → phones (4,345 words, 37 phones) |
| `lexicon/pron_overrides.txt` | hand-corrected pronunciations; they win over the lexicon (`#` comments allowed) |
| `lexicon/pashto-lexicon.phones.txt`, `pashto-lexicon.unknown.txt` | the phone set; words the G2P couldn't handle |
| `mfa/pashto_acoustic.zip` | MFA acoustic model trained on the 4 demo clips (demo pipeline only) |
| `model/demo4/` | `stats.json` + `speakers.json` of the demo4 run |
| `demo_sentences.txt` | sentences that `src/pipeline.py synthesize` reads by default |
| `sources/` | the original Word transcripts (the long recordings aren't in git) |

## Data used by v4

| | Clips | Utterances | Audio (edges trimmed) | Speech without pauses |
|---|---|---|---|---|
| Source | 759 | | ~5.7 h | |
| Excluded (transcript doesn't match) | 51 | | ~22 min | |
| Train | 675 | 1,808 | 4.11 h | 3.03 h |
| Validation (whole clips, seeded) | 33 | 97 | 0.22 h | 0.16 h |

`src/pipeline.py preprocess` cuts the clips at pauses into utterances of at most 12 s, about
1,905 for v4. Validation takes 5% of them (`src/pipeline.py` sets `val_size`, overriding the
value in `config/Pashto/preprocess.yaml`; `--val-size` changes it), always as whole clips, with a
fixed seed. There is no separate
test set: the new sentences in the evaluation notebook play that role.

## Changing pronunciations or exclusions

The training labels must use the same phones as synthesis. So after editing
`data/lexicon/pron_overrides.txt` or `data/excluded_clips.txt`, rebuild the alignments and the
pause table, then train a new run:

```bash
python src/dataset_tools/ctc_to_textgrids.py --ctc-dir ../pashto_dataset/textgrids \
    --out outputs/ctc_textgrids --zip data/pashto_aligned.zip
python src/dataset_tools/make_pause_table.py          # -> data/pauses.tsv
python src/pipeline.py setup                          # synthesis picks up the new lexicon
```

Commit `data/pashto_aligned.zip` and `data/pauses.tsv`, then start a new `RUN_NAME` on Kaggle. A
run keeps the features it preprocessed first. `--ctc-dir` is the `textgrids/` folder written by
`build_dataset.py` (below).

## Rebuilding the dataset from the recordings (`src/dataset_tools/`)

The first step needs the NeMo Pashto G2P model
([TBOGamer22/nemo-pashto-g2p-conformer](https://huggingface.co/TBOGamer22/nemo-pashto-g2p-conformer)),
so run it on Colab, from that model's folder, with `src/dataset_tools/requirements.txt` installed:

```bash
python src/dataset_tools/build_dataset.py --sources <folder with n.docx + n_crop.mp3> --out-dir pashto_dataset
```

| Script | What it does |
|---|---|
| `build_dataset.py` | Runs the next three scripts for every recording. |
| `docx_to_alignment.py` | G2P plus wav2vec2 forced alignment of a recording, giving a phoneme TextGrid. |
| `make_chunks_metadata.py` | Cuts the recording into ~30 s clips at real pauses and writes `metadata.csv`. |
| `make_lexicon.py` | Builds the word→phone lexicon and maps rare G2P phones into the 37-phone set. |
| `ctc_to_textgrids.py` | Runs locally. Turns the per-clip wav2vec2 alignments into FastSpeech2 TextGrids (`data/pashto_aligned.zip`). |
| `make_pause_table.py` | Measures from the TextGrids how often each word is followed or preceded by a pause, and writes `data/pauses.tsv`. |
| `align_chunks.py` | Per-clip wav2vec2 TextGrids (kept for reference). |

How `ctc_to_textgrids.py` works:
- Each clip's transcript goes through the lexicon to get its phones. These are matched character
  by character to the aligner's timed tokens; unmatched phones are interpolated.
- Each phone lasts until the next one starts. Quiet stretches become `sp`, and so do unvoiced
  breaths and noise that a phone would otherwise absorb.
- Where a phone is still too long (speech missing from the transcript, or recited passages), the
  clip keeps only its longest clean stretch. The rest is labelled `sp`, which preprocessing trims.
- Clips in `excluded_clips.txt` are skipped.

Current result: 708 clips written, 182 of them trimmed, 51 excluded, 90% of the speech kept.

MFA trained from scratch on this data (`archive/notebooks/colab_align.ipynb`) gave unusable
alignments: speech labelled as silence, and on the ~30 s clips words placed in the pauses. That is
why the wav2vec2 alignments are used.
