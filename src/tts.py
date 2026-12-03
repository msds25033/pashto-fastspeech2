#!/usr/bin/env python3
"""
Speak with a trained checkpoint, from Python (used by evaluation/modelanalysis.ipynb):

    import sys; sys.path.insert(0, "<repo>/src")
    import tts
    tts.load(step=None)                       # latest checkpoint in lib/FastSpeech2/output/ckpt/Pashto
    wav = tts.speak_phones("{d a sp k o r}")  # phone sequence -> int16 audio at tts.SR Hz
    phones = tts.text_to_phones("پښتو متن")    # Pashto text -> "{p h o n e s}"
    wav = tts.speak_text("پښتو متن")           # text -> phones -> audio
    wav = tts.speak_text("پښتو متن", pitch=1.5)  # livelier intonation (v4 predicts ~half the
                                               # speaker's pitch range; 1.5 restores most of it)
    # speak_text adds pauses where the speaker usually pauses (add_pauses; pauses=False: only
    # at punctuation); speed=0.9 slows it down

Run `python src/pipeline.py setup` first. The model also needs the pitch/energy statistics of
its training data (stats.json, speakers.json): they are taken from runs/<run>/ (saved there
by `src/pipeline.py train`) or data/model/<run>/ (committed for the demo4 run).
"""

import os
import shutil
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent   # repo root (this file is in src/)
FS2 = REPO / "lib" / "FastSpeech2"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR = 22050
_m = {}


def load(step=None, run_name="demo4"):
    """Load checkpoint `step` (None = latest, "best" = lowest validation loss) and the HiFi-GAN vocoder."""
    os.chdir(FS2)  # FastSpeech2's configs and modules use paths relative to it
    sys.path.insert(0, str(FS2))
    from utils.model import get_model, get_vocoder

    cfg = [yaml.safe_load(open(f"config/Pashto/{n}.yaml", encoding="utf-8")) for n in ("preprocess", "model", "train")]
    pre_dir = Path(cfg[0]["path"]["preprocessed_path"])
    pre_dir.mkdir(parents=True, exist_ok=True)
    for name in ("stats.json", "speakers.json"):
        # the run's own copy always wins: pitch/energy ranges differ between runs
        src = next((d / name for d in (REPO / "runs" / run_name, REPO / "data" / "model" / run_name)
                    if (d / name).exists()), None)
        if src is not None:
            shutil.copy(src, pre_dir / name)
        elif not (pre_dir / name).exists():
            sys.exit(f"no {name} for run '{run_name}' in runs/ or data/model/ -- run the preprocess stage")
    if step is None:
        steps = [int(p.name.split(".")[0]) for p in Path(cfg[2]["path"]["ckpt_path"]).glob("*.pth.tar")
                 if p.name.split(".")[0].isdigit()]
        if not steps:
            sys.exit(f"no checkpoints in {FS2 / cfg[2]['path']['ckpt_path']}")
        step = max(steps)
    # The decoder depth changed between runs (4 layers: demo4, full, v2; 6: from v3 on):
    # take it from the run's saved config, else count the layers in the checkpoint.
    run_model = REPO / "runs" / run_name / "config" / "model.yaml"
    if run_model.exists():
        cfg[1] = yaml.safe_load(open(run_model, encoding="utf-8"))
    else:
        ckpt = Path(cfg[2]["path"]["ckpt_path"]) / f"{step}.pth.tar"
        keys = torch.load(ckpt, map_location="cpu", weights_only=False)["model"].keys()
        cfg[1]["transformer"]["decoder_layer"] = len({k.split(".")[2] for k in keys
                                                      if k.startswith("decoder.layer_stack.")})
    _m.update(cfg=cfg, model=get_model(type("A", (), {"restore_step": step}), cfg, DEVICE, train=False),
              vocoder=get_vocoder(cfg[1], DEVICE))
    print(f"loaded checkpoint {step} on {DEVICE}")


def add_pauses(text, threshold=0.45):
    """Put a comma (-> "sp", a pause) at the word boundaries where the speaker usually
    pauses: after clause-final verbs, before conjunctions (data/pauses.tsv, made by
    src/dataset_tools/make_pause_table.py). Without it the model pauses only at punctuation,
    which the training transcripts hardly have. Lower threshold = more pauses."""
    if "pauses" not in _m:
        after, before, rate = {}, {}, 0.115
        path = REPO / "data" / "pauses.tsv"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                f = line.split("\t")
                if f[0] == "#rate":
                    rate = float(f[1])
                elif not f[0].startswith("#") and len(f) >= 3:
                    after[f[0]], before[f[0]] = float(f[1]), float(f[2])
        _m["pauses"] = (after, before, rate)
    after, before, rate = _m["pauses"]
    from text.cleaners import pashto_words
    tokens = text.split()
    out = []
    for tok, nxt in zip(tokens, tokens[1:] + [None]):
        out.append(tok)
        a, b = pashto_words(tok), pashto_words(nxt or "")
        if not a or not b or tok[-1] in "۔؟،؛!?.,;:":  # punctuation already gives a pause
            continue
        p = 1 - (1 - after.get(a[-1].lower(), rate)) * (1 - before.get(b[0].lower(), rate))
        if p >= threshold:
            out[-1] += "،"
    return " ".join(out)


def text_to_phones(text, pauses=True):
    """Pashto text -> phone sequence "{...}" (lexicon pronunciations, sp at punctuation
    and, with pauses=True, where the speaker usually pauses: see add_pauses)."""
    from synthesize import preprocess_pashto
    from text import sequence_to_text
    return sequence_to_text(preprocess_pashto(add_pauses(text) if pauses else text, _m["cfg"][0]))


def speak_phones(phones, pitch=1.0, energy=1.0, speed=1.0):
    """Phone sequence, e.g. "{d a sp k o r}" (braces optional) -> int16 audio at SR Hz.

    pitch / energy: scale the predicted pitch / energy contour around the speaker's average
    (1 = as predicted; > 1 = livelier intonation). speed: > 1 speaks faster, < 1 slower."""
    from text import text_to_sequence
    from utils.model import vocoder_infer
    phones = "{" + phones.strip().strip("{}") + "}"
    ids = text_to_sequence(phones, _m["cfg"][0]["preprocessing"]["text"]["text_cleaners"])
    if not ids:
        raise ValueError(f"no known phones in {phones!r}")
    with torch.no_grad():
        out = _m["model"](torch.tensor([0], device=DEVICE), torch.tensor([ids], device=DEVICE),
                          torch.tensor([len(ids)], device=DEVICE), len(ids),
                          p_control=pitch, e_control=energy, d_control=1.0 / speed)
    n = int(out[9][0])
    mel = out[1][:, :n].transpose(1, 2)  # (1, 80, frames)
    return vocoder_infer(mel, _m["vocoder"], _m["cfg"][1], _m["cfg"][0], lengths=[n * 256])[0]


def speak_text(text, pitch=1.0, energy=1.0, speed=1.0, pauses=True):
    """Pashto text -> phones -> int16 audio at SR Hz (pitch/energy/speed: see speak_phones;
    pauses: see add_pauses)."""
    return speak_phones(text_to_phones(text, pauses=pauses), pitch=pitch, energy=energy, speed=speed)


def speak_long(text, gap=0.4, **kw):
    """Any length of Pashto text -> int16 audio: one sentence (up to ۔ ؟ ! ? .) at a time,
    joined with `gap` s of silence. The model was trained on utterances of <= 12 s, so
    this sounds better than speak_text on a whole paragraph. kw: as speak_text."""
    import re
    import numpy as np
    from text.cleaners import pashto_words
    sentences = [s.strip() for s in re.findall(r"[^۔؟!?.]+[۔؟!?.]*", text) if pashto_words(s)]
    silence = np.zeros(int(gap * SR), dtype=np.int16)
    out = []
    for s in sentences:
        out += [speak_text(s, **kw), silence]
    return np.concatenate(out[:-1]) if out else silence[:0]
