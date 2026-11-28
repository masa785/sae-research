"""Grammatical labels for every token, computed from the past only (candidates for u).

For each token position t of an extracted run, writes to <run>/syntax_labels.npz:

  prev_pos      coarse part of speech of token t-1 (the word it belongs to)
  clause_open   1 if a subordinating word (because, if, which, ...) has appeared earlier in
                the current sentence, i.e. a subordinate clause has been opened before t
  tense_last    tense / voice of the last verb before t in the current sentence:
                none / past / present / future / passive / other

Every label at t uses tokens strictly before t, so it is fixed before eps_t (A4). Labels
that need the whole sentence (a full parse's clause type, the tense of the clause's own
verb) would read future tokens and are deliberately not built.

Tagging: NLTK's averaged perceptron (Penn tags) on words split by a regex from the decoded
document text; each BPE token takes the tag of the word containing its first non-space
character. The tagger needs `averaged_perceptron_tagger_eng`; download it with
    SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())") \
    python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', download_dir=DIR)"
and point NLTK_DATA at DIR.

Usage:
    NLTK_DATA=<dir> ../.venv/bin/python syntax_labels.py --run ../results/realdata/<run>
"""

import argparse
import re
from pathlib import Path

import numpy as np
from nltk import pos_tag
from transformers import AutoTokenizer

from extract_activations import load_run

POS_GROUPS = ["none", "noun", "propn", "verb", "aux_modal", "adj", "adv", "det", "adp", "pron",
              "conj", "num", "punct", "other"]
TENSES = ["none", "past", "present", "future", "passive", "other"]
SUBORDINATORS = {"because", "although", "though", "if", "unless", "when", "whenever", "while",
                 "whereas", "since", "until", "after", "before", "which", "who", "whom", "whose",
                 "where", "whether", "that"}
BE_FORMS = {"be", "is", "are", "was", "were", "been", "being", "am", "'s", "'re"}
SENT_END = re.compile(r"[.!?]\s*$")
WORD = re.compile(r"\w+(?:'\w+)?|[^\w\s]")


def coarse(tag):
    if tag.startswith("NNP"):
        return "propn"
    if tag.startswith("NN"):
        return "noun"
    if tag == "MD":
        return "aux_modal"
    if tag.startswith("VB"):
        return "verb"
    if tag.startswith("JJ"):
        return "adj"
    if tag.startswith("RB"):
        return "adv"
    if tag in ("DT", "PDT", "WDT"):
        return "det"
    if tag in ("IN", "TO"):
        return "adp"
    if tag.startswith("PRP") or tag in ("WP", "WP$", "EX"):
        return "pron"
    if tag == "CC":
        return "conj"
    if tag == "CD":
        return "num"
    if not any(ch.isalnum() for ch in tag):
        return "punct"
    return "other"


def label_document(pieces):
    """pieces: decoded text of each BPE token of one document. Returns per-token arrays."""
    text = "".join(pieces)
    starts = np.cumsum([0] + [len(p) for p in pieces[:-1]])
    words = [(m.start(), m.end(), m.group()) for m in WORD.finditer(text)]
    tags = pos_tag([w for _, _, w in words]) if words else []
    # word index for each character
    char_word = np.full(len(text) + 1, -1, dtype=np.int64)
    for k, (a, b, _) in enumerate(words):
        char_word[a:b] = k
    n = len(pieces)
    tok_word = np.full(n, -1, dtype=np.int64)
    for i, (s, p) in enumerate(zip(starts, pieces)):
        off = len(p) - len(p.lstrip())
        if p.strip():
            tok_word[i] = char_word[s + off]
    tok_pos = np.array([POS_GROUPS.index(coarse(tags[w][1])) if w >= 0 else 0 for w in tok_word])

    prev_pos = np.zeros(n, dtype=np.int64)
    clause_open = np.zeros(n, dtype=np.int64)
    tense_last = np.zeros(n, dtype=np.int64)
    opened, tense, prev_lower = 0, 0, ""
    for i in range(n):
        # labels for position i use tokens < i only
        prev_pos[i] = tok_pos[i - 1] if i > 0 else 0
        clause_open[i] = opened
        tense_last[i] = tense
        # update the state with token i
        w = tok_word[i]
        if w >= 0 and (i == 0 or tok_word[i - 1] != w):  # first token of a word
            word, tag = tags[w]
            lower = word.lower()
            if lower in SUBORDINATORS:
                opened = 1
            if tag == "MD" and lower in ("will", "shall", "'ll"):
                tense = TENSES.index("future")
            elif tag == "VBN" and prev_lower in BE_FORMS:
                tense = TENSES.index("passive")
            elif tag == "VBD":
                tense = TENSES.index("past")
            elif tag in ("VBZ", "VBP"):
                tense = TENSES.index("present")
            elif tag.startswith("VB"):
                tense = tense or TENSES.index("other")
            prev_lower = lower
        if SENT_END.search(pieces[i]) or "\n" in pieces[i]:
            opened, tense = 0, 0
    return prev_pos, clause_open, tense_last


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    args = p.parse_args()
    _, meta, docs, config = load_run(args.run)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    token_id = meta["token_id"]
    n_total = len(token_id)
    out = {k: np.zeros(n_total, dtype=np.int8) for k in ("prev_pos", "clause_open", "tense_last")}
    for d, rec in enumerate(docs):
        lo, n = rec["offset"], rec["n_tokens"]
        ids = token_id[lo: lo + n].tolist()
        pieces = [tokenizer.decode([t]) for t in ids]
        a, b, c = label_document(pieces)
        out["prev_pos"][lo: lo + n], out["clause_open"][lo: lo + n], out["tense_last"][lo: lo + n] = a, b, c
        if d % 100 == 0:
            print(f"[{d}/{len(docs)}]", flush=True)
    path = Path(args.run) / "syntax_labels.npz"
    np.savez_compressed(path, **out, pos_groups=np.array(POS_GROUPS), tenses=np.array(TENSES))
    for k in ("prev_pos", "clause_open", "tense_last"):
        vals, counts = np.unique(out[k], return_counts=True)
        names = POS_GROUPS if k == "prev_pos" else (TENSES if k == "tense_last" else ["closed", "open"])
        print(k, {names[v]: round(c / n_total, 3) for v, c in zip(vals, counts)})
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
