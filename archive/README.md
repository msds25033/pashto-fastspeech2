# Archive

Older material kept for reference. Nothing here is used by the current pipeline (`src/`), the
training notebook (`notebooks/kaggle_train.ipynb`) or the evaluation notebook
(`evaluation/modelanalysis.ipynb`).

| Path | What it was | Replaced by |
|---|---|---|
| `notebooks/colab_train.ipynb` | Colab: MFA alignment + training of the 4-clip demo (`demo4`), checkpoints on Google Drive | `notebooks/kaggle_train.ipynb` (full dataset); the demo commands are in the README |
| `notebooks/colab_generate.ipynb` | Colab: load a Drive checkpoint, run the overfit test and synthesize | `python src/pipeline.py overfit-test` / `synthesize` |
| `notebooks/colab_inference.ipynb` | Colab: phones/text -> audio from a Drive checkpoint | `evaluation/modelanalysis.ipynb` (v4 from the HF Hub) |
| `notebooks/colab_align.ipynb` | Colab (CPU): train MFA on all clips -> alignments | `src/dataset_tools/ctc_to_textgrids.py` (wav2vec2 alignments; MFA labelled speech as silence) |
| `outputs/pashto_aligned.zip` | The MFA alignments of all clips | `data/pashto_aligned.zip` |
| `outputs/overfit_test/` | Overfit-test results of the demo run | `runs/<run>/overfit_test/` |
| `outputs/kaggle/` | Log of an early Kaggle session | `<run>/log/` on the HF Hub |

The notebooks were written for the old repo layout, with every script at the repo root and
FastSpeech2 in `FastSpeech2/`. To run one, use the paths `src/pipeline.py`, `src/tts.py` and
`lib/FastSpeech2/` instead.
