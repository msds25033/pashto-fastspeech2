#!/usr/bin/env python3
"""
Learn where the speaker pauses, from the aligned TextGrids -> data/pauses.tsv
(used by tts.add_pauses).

FastSpeech2 only makes a pause where the phone sequence has "sp", and synthesis puts
"sp" only at punctuation. The transcripts have almost no punctuation, but the speaker
pauses at about 12% of word boundaries (a third of the audio is pause), so synthesized
speech without pauses comes out much shorter than the recordings.
Pauses mostly follow clause-final verbs (شی, وی, کوی, کیږی) and precede conjunctions
(نو, اؤ, لېکن, یعنی, ځکه); this script measures, for every word:

    after   P(pause after the word)      before   P(pause before the word)

smoothed towards the overall rate (`--smooth` pseudo-counts) so rare words stay
near it. A pause is "sp" of at least --min-pause s between the two words.

Usage (from the repo root; rerun after rebuilding the aligned zip):
    python src/dataset_tools/make_pause_table.py [--zip data/pashto_aligned.zip] [--out data/pauses.tsv]
"""

import argparse
import collections
import io
import zipfile
from pathlib import Path

import tgt

REPO = Path(__file__).resolve().parents[2]  # repo root (this file is in src/dataset_tools/)


def boundaries(textgrid, min_pause):
    """[(word, next word, pause between them?)] for one TextGrid."""
    phones = textgrid.get_tier_by_name("phones").intervals
    words = [w for w in textgrid.get_tier_by_name("words").intervals if w.text not in ("", "sp")]
    pauses = [(i.start_time, i.end_time) for i in phones
              if i.text in ("sp", "") and i.end_time - i.start_time >= min_pause]
    return [(a.text, b.text, any(s >= a.end_time - 0.02 and e <= b.start_time + 0.02 for s, e in pauses))
            for a, b in zip(words, words[1:])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, default=REPO / "data" / "pashto_aligned.zip")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "pauses.tsv")
    ap.add_argument("--min-pause", type=float, default=0.15)
    ap.add_argument("--smooth", type=float, default=5.0)
    ap.add_argument("--min-count", type=int, default=3, help="leave out rarer words (they get the overall rate)")
    args = ap.parse_args()

    n_after, n_before, p_after, p_before = (collections.Counter() for _ in range(4))
    with zipfile.ZipFile(args.zip) as z:
        for name in z.namelist():
            if not name.endswith(".TextGrid"):
                continue
            tg = tgt.io.read_textgrid(io.StringIO(z.read(name).decode("utf-8")), include_empty_intervals=True)
            for a, b, pause in boundaries(tg, args.min_pause):
                n_after[a] += 1; n_before[b] += 1
                p_after[a] += pause; p_before[b] += pause
    rate = sum(p_after.values()) / max(sum(n_after.values()), 1)
    k = args.smooth
    rows = []
    for w in sorted(set(n_after) | set(n_before)):
        if n_after[w] + n_before[w] < args.min_count:
            continue
        rows.append(f"{w}\t{(p_after[w] + k * rate) / (n_after[w] + k):.3f}"
                    f"\t{(p_before[w] + k * rate) / (n_before[w] + k):.3f}\t{n_after[w] + n_before[w]}")
    args.out.write_text(f"#rate\t{rate:.3f}\n#word\tafter\tbefore\tcount\n" + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(n_after.values())} word boundaries, {rate:.1%} with a pause; {len(rows)} words -> {args.out}")


if __name__ == "__main__":
    main()
