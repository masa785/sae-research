"""Show what the latent components look like on actual text.

Two figures for one saved model:
  1. passages: for a few contiguous stretches of held-out documents, every token in order
     (rows) against the components (columns), coloured by the component's value. This is
     what the model computes for each token -- the CSVs only list the most extreme tokens.
  2. distribution: histogram of each component's value over all held-out tokens, marking
     where the tokens listed in the CSVs sit (the top and bottom 30). Most tokens are near
     the middle; the listed ones are only the tails.

Values are standardized per component (mean 0, sd 1 over held-out tokens) so the colours
are comparable across components. The sign of a component is arbitrary (identification is
only up to sign), so red/blue mean "one end / the other end", not "more / less".

Usage:
    ../.venv/bin/python plot_components.py --run ../results/realdata/<run> --model <run>/models/<file>.pt
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from analyze_cooccur import load_model  # noqa: E402
from extract_activations import load_run  # noqa: E402
from screen_gcl import build_pairs, latents_and_eps, per_component_rms, resolve_device  # noqa: E402
from screen_lag import make_fetch  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "DejaVu Sans"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sources", default="Wikipedia (en),Pile-CC,Github",
                   help="one passage is taken from a held-out document of each source")
    p.add_argument("--start", type=int, default=120, help="token position where a passage starts")
    p.add_argument("--length", type=int, default=36)
    p.add_argument("--labels", default="", help="optional ';'-separated short names for the components")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)
    acts, meta, docs, config = load_run(args.run)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    model, ckpt = load_model(args.model, acts, device)
    st = ckpt["settings"]
    m = st["h_dim"]

    # Every token from position 1 on, so passages are contiguous (the model needs t-1).
    all_rows = np.flatnonzero(meta["pos"] >= 1)
    n_docs = len(docs)
    val_docs = np.zeros(n_docs, dtype=bool)
    val_docs[np.random.default_rng(0).permutation(n_docs)[: int(n_docs * st["val_doc_frac"])]] = True
    train_rows = build_pairs(meta, config, 2, st["keep_whitespace"], config["model"],
                             drop_punct=st.get("drop_punct", False),
                             exclude_sources=st.get("exclude_sources"))
    train_rows = train_rows[~val_docs[meta["doc_id"][train_rows]]]
    norm = per_component_rms(acts, train_rows)
    fetch = make_fetch(acts, all_rows, 1, norm, np.zeros((1, acts.shape[1]), dtype=np.float32),
                       np.zeros(len(all_rows), dtype=np.int64))

    # Standardization and the distribution use the same tokens as the CSVs: held-out tokens
    # that were valid training targets. Tokens excluded as targets (whitespace, punctuation)
    # include a few hundred newline / period tokens near document starts whose activations are
    # ~13x larger than usual (the delimiter "massive activations" of 2026-09-28); mixing them in
    # would show an isolated far-away cluster that is not what the CSVs describe.
    target_rows = build_pairs(meta, config, 2, st["keep_whitespace"], config["model"],
                              drop_punct=st.get("drop_punct", False),
                             exclude_sources=st.get("exclude_sources"))
    is_target = np.zeros(len(meta["pos"]), dtype=bool)
    is_target[target_rows] = True
    held = np.flatnonzero(val_docs[meta["doc_id"][all_rows]] & is_target[all_rows])
    _, h_all, _ = latents_and_eps(model, fetch, held, device)
    mu, sd = h_all.mean(0), h_all.std(0)
    z_all = (h_all - mu) / sd

    labels = args.labels.split(";") if args.labels else [f"成分{i}" for i in range(m)]
    out_dir = Path(args.run) / "screening" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(args.model).stem

    # 1. passages
    sources = config["sources"]
    passages = []
    for src in [s.strip() for s in args.sources.split(",")]:
        sid = sources.index(src)
        for d in np.flatnonzero(val_docs):
            rec = docs[d]
            if rec["source"] == src and rec["n_tokens"] >= args.start + args.length:
                lo = rec["offset"] + args.start
                idx = np.searchsorted(all_rows, np.arange(lo, lo + args.length))
                _, h, _ = latents_and_eps(model, fetch, idx, device)
                toks = [tokenizer.decode([int(t)]).replace("\n", "\\n").replace(" ", "␣")
                        + ("" if is_target[r] else "  ×")
                        for r, t in zip(range(lo, lo + args.length),
                                        meta["token_id"][lo: lo + args.length])]
                passages.append((src, d, toks, (h - mu) / sd))
                break
        else:
            print(f"[skip] no held-out document of {src} long enough")

    fig, axes = plt.subplots(1, len(passages), figsize=(3.4 * len(passages), 0.27 * args.length + 1.6))
    axes = np.atleast_1d(axes)
    for ax, (src, d, toks, z) in zip(axes, passages):
        im = ax.imshow(z, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
        ax.set_yticks(range(len(toks)), toks, fontsize=7)
        ax.set_xticks(range(m), labels, fontsize=7, rotation=45, ha="right")
        for i in range(z.shape[0]):
            for j in range(m):
                ax.text(j, i, f"{z[i, j]:.1f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(z[i, j]) > 2 else "black")
        ax.set_title(f"{src}(文書 {d})", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label="成分の値(標準化。赤と青は「一方の端/もう一方の端」)")
    fig.suptitle(f"トークンごとの成分の値({name})\n× = 学習の標的から外したトークン(空白・改行・句読点)。"
                 f"色は ±3 で頭打ち", fontsize=9)
    p1 = out_dir / f"{name}_passages.png"
    fig.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. distribution
    fig, axes = plt.subplots(1, m, figsize=(2.6 * m, 2.4), sharey=True)
    for j, ax in enumerate(axes):
        v = z_all[:, j]
        order = np.sort(v)
        lo_cut, hi_cut = order[29], order[-30]
        ax.hist(v, bins=200, range=(order[0], order[-1]), color="0.55")
        ax.axvspan(order[0], lo_cut, color="tab:blue", alpha=0.25)
        ax.axvspan(hi_cut, order[-1], color="tab:red", alpha=0.25)
        inside = np.mean(np.abs(v) < 1)
        ax.set_title(f"{labels[j]}\n|値|<1 のトークン {inside:.0%}", fontsize=8)
        ax.set_yscale("log")
        ax.set_xlabel("値(標準化)", fontsize=7)
    fig.suptitle("各成分の値の分布(学習の標的にした held-out トークン。色付きの範囲 = CSV に載せた上位30・下位30。縦軸は対数)",
                 fontsize=9, y=1.12)
    p2 = out_dir / f"{name}_distribution.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {p1}\n[saved] {p2}")


if __name__ == "__main__":
    main()
