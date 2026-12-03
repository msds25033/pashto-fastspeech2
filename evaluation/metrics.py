#!/usr/bin/env python3
"""Objective metrics of a FastSpeech2 checkpoint on train / validation utterances:
WER and CER (MMS Pashto ASR), MCD and F0PCC / F0 RMSE. The README's "Objective metrics" table
is the output of this script for v4.

Each utterance is scored in three versions, against its transcript and its recording:
  real     the recording, trimmed to its speech as preprocess.py trims it (the reference)
  vocoded  the real mel-spectrogram -> HiFi-GAN (the vocoder's ceiling)
  synth    the checkpoint, from the utterance's phone sequence in train.txt / val.txt -> HiFi-GAN

Needs, besides requirements.txt:   pip install transformers rapidfuzz
and, from the repo root:
  python src/pipeline.py setup                 vocoder, configs, cleaners into lib/FastSpeech2/
  the v4 files of the README's "Local" setup   checkpoint, runs/v4/{stats,speakers}.json, model.yaml
  the run's features.tar                       train/val lists, mels, TextGrids. Downloaded from the
                                               Hub (v4/features.tar, needs `hf auth login`) unless
                                               --features gives a local copy.
The real recordings are cut from data/clips/ into utterances exactly as `pipeline.py preprocess`
cuts them (into --work, not into lib/FastSpeech2/). The MMS model (~4 GB) is downloaded on first use.

Usage (repo root):
  python evaluation/metrics.py                          # all validation + 200 sampled training utts
  python evaluation/metrics.py --n-train 50 --limit 5   # quick check
On CPU it takes ~30-50 s per utterance (~2.7 h for the default 297). Writes per_utterance.csv (with
the ASR transcripts) and summary.json into --out.
"""
import argparse, csv, io, json, os, random, re, sys, tarfile, time, unicodedata, warnings, zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
FS2 = REPO / "lib" / "FastSpeech2"
SR, HOP = 22050, 256

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", default="v4", help="run name on the Hub / under runs/ (default: v4)")
ap.add_argument("--ckpt", type=Path, default=FS2 / "output/ckpt/Pashto/best.pth.tar")
ap.add_argument("--run-dir", type=Path, help="folder with stats.json, speakers.json, config/model.yaml "
                                             "(default: runs/<run>)")
ap.add_argument("--features", type=Path, help="the run's features.tar (default: download <run>/features.tar)")
ap.add_argument("--n-train", type=int, default=200, help="training utterances to sample (seed 0)")
ap.add_argument("--limit", type=int, default=0, help="debug: only this many per split")
ap.add_argument("--work", type=Path, default=REPO / "runs" / "metrics" / "work", help="cut recordings")
ap.add_argument("--out", type=Path, default=REPO / "runs" / "metrics")
ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
args = ap.parse_args()
run_dir = args.run_dir or REPO / "runs" / args.run
args.out.mkdir(parents=True, exist_ok=True)
if not (FS2 / "config/Pashto/preprocess.yaml").exists():
    sys.exit("lib/FastSpeech2 is not set up -- run `python src/pipeline.py setup` first")
for p in (args.ckpt, run_dir / "stats.json", run_dir / "speakers.json"):
    if not p.exists():
        sys.exit(f"missing {p} -- see the README's Local setup for the {args.run} files")

import torch, yaml, librosa, pyworld as pw, tgt  # noqa: E401,E402
from rapidfuzz.distance import Levenshtein  # noqa: E402

# ---------------- utterances, real mels and TextGrids from features.tar ----------------
if args.features is None:
    from huggingface_hub import hf_hub_download
    args.features = Path(hf_hub_download("Speech-itu/pashto-fastspeech2", f"{args.run}/features.tar"))
tar = tarfile.open(args.features)
read = lambda name: tar.extractfile(name).read()  # noqa: E731


def read_list(name):
    return [dict(zip(("id", "spk", "phones", "text"), line.split("|", 3)))
            for line in read(name).decode("utf-8").splitlines() if line.strip()]


train, val = read_list("train.txt"), read_list("val.txt")
train = random.Random(0).sample(train, min(args.n_train, len(train)))
if args.limit:
    train, val = train[:args.limit], val[:args.limit]
items = [("train", r) for r in train] + [("val", r) for r in val]
ids = {r["id"] for _, r in items}
mels, grids = {}, {}
for m in tar:
    stem = Path(m.name).stem
    if m.isfile() and m.name.startswith("mel/") and stem.split("-mel-", 1)[-1] in ids:
        mels[stem.split("-mel-", 1)[1]] = np.load(io.BytesIO(read(m)), allow_pickle=False)
    elif m.isfile() and m.name.startswith("TextGrid/") and stem in ids:
        grids[stem] = read(m).decode("utf-8")
assert len(mels) == len(grids) == len(items), (len(mels), len(grids), len(items))

# ---------------- real recordings, cut into utterances as pipeline.py preprocess does ----------------
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "src" / "dataset_tools"))
corpus = args.work / "raw_data" / "Pashto" / "pashto"
if not all((corpus / f"{u}.wav").exists() for u in ids):
    import pipeline
    from make_lexicon import load_metadata, write_corpus
    clips = {re.sub(r"_\d\d$", "", u) for u in ids}
    rows = [r for r in load_metadata(REPO / "data/metadata.csv") if Path(r[0]).stem in clips]
    print(f"cutting {len(rows)} clips from data/clips into utterances in {args.work} ...", flush=True)
    write_corpus(rows, REPO / "data/clips", args.work / "raw_data/Pashto", "pashto", SR, strip_diacritics=False)
    tg_dir = args.work / "preprocessed_data/Pashto/TextGrid/pashto"
    tg_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(REPO / "data/pashto_aligned.zip") as z:
        for n in z.namelist():
            if n.endswith(".TextGrid") and Path(n).stem in clips:
                (tg_dir / Path(n).name).write_bytes(z.read(n))
    pipeline.split_utterances(SimpleNamespace(fs2_dir=args.work, speaker="pashto", split_seconds=12.0, split_pause=0.3))
    missing = sorted(u for u in ids if not (corpus / f"{u}.wav").exists())
    if missing:
        sys.exit(f"{len(missing)} utterances could not be cut from data/clips, e.g. {missing[:3]} -- "
                 "the clips or alignments changed since this run")


def real(uid):
    """The recording piece, trimmed to [first phone start, last phone end] as preprocess.py does."""
    path = args.work / "tg.TextGrid"
    path.write_text(grids[uid], encoding="utf-8")
    tg = tgt.io.read_textgrid(str(path), include_empty_intervals=True)
    sp = [iv for iv in tg.get_tier_by_name("phones").intervals if iv.text not in ("sp", "sil", "spn", "")]
    y, _ = librosa.load(str(corpus / f"{uid}.wav"), sr=SR)
    return y[int(sp[0].start_time * SR):int(sp[-1].end_time * SR)]


# ---------------- checkpoint + vocoder ----------------
os.chdir(FS2); sys.path.insert(0, str(FS2))
from model import FastSpeech2  # noqa: E402
from utils.model import get_vocoder, vocoder_infer  # noqa: E402
from text import text_to_sequence  # noqa: E402
from text.cleaners import pashto_words  # noqa: E402

pc = yaml.safe_load(open(FS2 / "config/Pashto/preprocess.yaml", encoding="utf-8"))
model_yaml = run_dir / "config/model.yaml"
mc = yaml.safe_load(open(model_yaml if model_yaml.exists() else FS2 / "config/Pashto/model.yaml", encoding="utf-8"))
stats = args.work / "stats"  # the run's stats/speakers, without touching lib/FastSpeech2/preprocessed_data
stats.mkdir(parents=True, exist_ok=True)
for n in ("stats.json", "speakers.json"):
    (stats / n).write_bytes((run_dir / n).read_bytes())
pc["path"]["preprocessed_path"] = str(stats)
model = FastSpeech2(pc, mc)
model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True)["model"])
model.eval()
voc = get_vocoder(mc, torch.device("cpu"))
torch.set_num_threads(args.threads)


def synth(phones):
    seq = text_to_sequence(phones, pc["preprocessing"]["text"]["text_cleaners"])
    with torch.no_grad():
        out = model(torch.tensor([0]), torch.tensor([seq]), torch.tensor([len(seq)]), len(seq))
    n = int(out[9][0])
    return vocoder_infer(out[1][:, :n].transpose(1, 2), voc, mc, pc, lengths=[n * HOP])[0].astype(np.float32) / 32768


def vocode(mel):
    m = torch.from_numpy(mel).T.unsqueeze(0).float()
    return vocoder_infer(m, voc, mc, pc, lengths=[len(mel) * HOP])[0].astype(np.float32) / 32768


# ---------------- ASR (MMS, Pashto adapter) ----------------
from transformers import AutoProcessor, Wav2Vec2ForCTC  # noqa: E402

MID = "facebook/mms-1b-all"
proc = AutoProcessor.from_pretrained(MID, target_lang="pus")
asr = Wav2Vec2ForCTC.from_pretrained(MID, target_lang="pus", ignore_mismatched_sizes=True, use_safetensors=True).eval()


def transcribe(y):
    x = librosa.resample(y, orig_sr=SR, target_sr=16000)
    inp = proc(x, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        return proc.decode(asr(**inp).logits[0].argmax(-1))


DIAC = re.compile("[ً-ٰٟٕٔ]")
FOLD = str.maketrans({"ي": "ی", "ى": "ی", "ے": "ی", "ۍ": "ی", "ې": "ی", "ئ": "ی", "ك": "ک", "ګ": "گ", "ہ": "ه", "ۀ": "ه",
                      "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و"})


def norm_words(text):
    """Same word split as the lexicon (pashto_words), diacritics removed, letter variants folded:
    the dataset's dialectal spelling and the ASR's standard spelling should not count as errors."""
    out = []
    for w in pashto_words(text):
        w = DIAC.sub("", unicodedata.normalize("NFC", w)).translate(FOLD)
        if w:
            out.append(w)
    return out


# ---------------- MCD / F0 ----------------
ALPHA, ORDER, FP = 0.455, 24, HOP / SR * 1000


def world(y):
    y = y.astype(np.float64)
    f0, t = pw.dio(y, SR, f0_floor=60, f0_ceil=400, frame_period=FP)
    f0 = pw.stonemask(y, f0, t, SR)
    return f0, mcep(pw.cheaptrick(y, f0, t, SR))


def mcep(sp):
    """Mel-cepstrum (order 24, all-pass warping alpha) of WORLD's power envelope: the log
    amplitude spectrum resampled on the warped frequency axis, then its cosine transform
    (what pysptk.sp2mc computes)."""
    nb = sp.shape[1]; K = 4 * (nb - 1)
    wt = np.linspace(0, np.pi, K // 2 + 1)                                 # warped frequencies
    w = wt - 2 * np.arctan2(ALPHA * np.sin(wt), 1 + ALPHA * np.cos(wt))    # -> linear frequencies
    lin = np.linspace(0, np.pi, nb)
    loga = 0.5 * np.log(np.maximum(sp, 1e-16))                             # ln amplitude
    warped = np.stack([np.interp(w, lin, row) for row in loga])
    full = np.concatenate([warped, warped[:, -2:0:-1]], axis=1)            # even extension
    c = np.fft.ifft(full, axis=1).real                                     # real cepstrum
    c = c[:, :ORDER + 1].copy(); c[:, 1:] *= 2                             # log|H| = c0 + sum 2c_m cos(m w)
    return c


def compare(ref, hyp):
    """MCD (c1..c24, DTW-aligned), and F0 Pearson correlation / RMSE on frames voiced in both."""
    f0r, cr = world(ref); f0h, ch = world(hyp)
    _, wp = librosa.sequence.dtw(X=cr[:, 1:].T, Y=ch[:, 1:].T, metric="euclidean")
    wp = wp[::-1]
    d = cr[wp[:, 0], 1:] - ch[wp[:, 1], 1:]
    mcd = float(np.mean(10 / np.log(10) * np.sqrt(2 * np.sum(d ** 2, axis=1))))
    a, b = f0r[wp[:, 0]], f0h[wp[:, 1]]
    v = (a > 0) & (b > 0)
    pcc = float(np.corrcoef(a[v], b[v])[0, 1]) if v.sum() > 10 else float("nan")
    rmse = float(np.sqrt(np.mean((a[v] - b[v]) ** 2))) if v.sum() > 10 else float("nan")
    return mcd, pcc, rmse


# ---------------- run ----------------
FIELDS = ["split", "id", "cond", "seconds", "ref_words", "word_edits", "ref_chars", "char_edits",
          "mcd", "f0pcc", "f0rmse", "text", "asr"]
rows, t0 = [], time.time()
for k, (split, r) in enumerate(items, 1):
    ref_words = norm_words(r["text"])
    wavs = {"real": real(r["id"]), "vocoded": vocode(mels[r["id"]]), "synth": synth(r["phones"])}
    for cond, y in wavs.items():
        hyp = transcribe(y); hw = norm_words(hyp)
        row = dict(split=split, id=r["id"], cond=cond, seconds=round(len(y) / SR, 2), ref_words=len(ref_words),
                   word_edits=Levenshtein.distance(ref_words, hw),
                   ref_chars=len("".join(ref_words)), char_edits=Levenshtein.distance("".join(ref_words), "".join(hw)),
                   text=r["text"], asr=hyp)
        if cond != "real":
            row["mcd"], row["f0pcc"], row["f0rmse"] = compare(wavs["real"], y)
        rows.append(row)
    if k % 10 == 0 or k == len(items):
        print(f"{k}/{len(items)}  {time.time() - t0:.0f} s", flush=True)
        with open(args.out / "per_utterance.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader(); w.writerows(rows)

summary = {}
for split in ("train", "val"):
    for cond in ("real", "vocoded", "synth"):
        s = [x for x in rows if x["split"] == split and x["cond"] == cond]
        if not s:
            continue
        e = dict(n=len(s), hours=round(sum(x["seconds"] for x in s) / 3600, 3),   # WER/CER: corpus-level
                 wer=sum(x["word_edits"] for x in s) / sum(x["ref_words"] for x in s),
                 cer=sum(x["char_edits"] for x in s) / sum(x["ref_chars"] for x in s))
        if cond != "real":
            for m in ("mcd", "f0pcc", "f0rmse"):                                   # per-utterance mean / sd
                vals = np.array([x[m] for x in s], dtype=float); vals = vals[~np.isnan(vals)]
                e[m] = float(vals.mean()); e[m + "_sd"] = float(vals.std())
        summary[f"{split}/{cond}"] = e
(args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
for k, v in summary.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
print(f"written to {args.out}")
