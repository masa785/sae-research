"""How polysemantic are the components, really, and why are they genre axes?

Operational definition (2026-10-09): a component has two ends, so "having two word groups"
is not polysemy -- it is one signed variable. Polysemy is measured per END: the top tokens of
one end of one component should come from one kind of text. For each end (top / bottom 50
held-out tokens by the standardized value) we report
  - n_docs: how many documents the 50 tokens come from (<= 3: the end is one document's
    idiosyncrasy and its name cannot be trusted);
  - genre purity: share of the most common genre (code / technical markup / prose) and of
    the most common source among the 50;
  - name concentration: for the 15 typical tokens that name the end (describe_by_type), how
    many documents each appears in (median);
and the same for 20 random unit directions in the standardized h space, as the null.
Topic labels need a human; the 50 contexts per end are written to a CSV with an empty
`topic` column for that.

Causes of the genre axes (no retraining):
  - reconstruction pressure: canonical correlations between h and the top 10 principal
    components of x (h only re-expresses the high-variance directions if these are ~1);
  - corpus composition: share of the variance of x, and of each h component, explained by
    genre / source means (between-group R^2);
  - u design: mutual information between u and genre, normalized by the genre entropy.

Usage:
    ../.venv/bin/python measure_polysemanticity.py --run ../results/realdata/<run> \
        --model <run>/models/nopunct_L1_none_s0.pt [...]
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from analyze_cooccur import describe_by_type, load_model
from extract_activations import load_run
from screen_gcl import build_pairs, latents_and_eps, per_component_rms, resolve_device
from screen_lag import make_fetch
from screening import load_syntax, build_u_candidates, save_json, token_tables

GENRE = {"Github": "code", "StackExchange": "markup", "ArXiv": "markup", "DM Mathematics": "markup"}


def genre_of(source):
    return GENRE.get(source, "prose")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--model", required=True, nargs="+")
    p.add_argument("--u", default="sent_x_line_x_prevsyn")
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--context", type=int, default=10)
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--n-pcs", type=int, default=10)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    return p.parse_args()


def end_stats(values, order, doc, genre, source):
    sel = order
    g, s = genre[sel], source[sel]
    _, gc = np.unique(g, return_counts=True)
    _, sc = np.unique(s, return_counts=True)
    return {"n_docs": int(len(np.unique(doc[sel]))),
            "genre_purity": float(gc.max() / len(sel)),
            "top_genre": str(g[np.argmax([np.sum(g == x) for x in g])]),
            "source_purity": float(sc.max() / len(sel)),
            "mean_value": float(values[sel].mean())}


def name_concentration(ends, token_ids, doc, tokenizer_ids):
    out = []
    for x in ends:
        tid = tokenizer_ids[x["token"]]
        out.append(len(np.unique(doc[token_ids == tid])))
    return float(np.median(out)), out


def between_r2(y, groups):
    y = y - y.mean(0)
    total = (y ** 2).sum(0)
    between = np.zeros_like(total)
    for gname in np.unique(groups):
        sel = groups == gname
        between += sel.sum() * y[sel].mean(0) ** 2
    return between / total


def mutual_info(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    joint = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(joint, (ai, bi), 1)
    joint /= joint.sum()
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    mi = float((joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])).sum())
    hb = float(-(pb[pb > 0] * np.log(pb[pb > 0])).sum())
    return mi, (mi / hb if hb > 0 else float("nan"))


def canonical_corr(a, b):
    def whiten(m):
        m = m - m.mean(0)
        u, s, _ = np.linalg.svd(m, full_matrices=False)
        return u[:, s > 1e-8 * s[0]]
    return np.linalg.svd(whiten(a).T @ whiten(b), compute_uv=False).clip(0, 1)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    acts, meta, docs, config = load_run(args.run)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    rng = np.random.default_rng(0)
    results = {}
    out_dir = Path(args.run) / "screening" / f"polysemanticity{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_path in args.model:
        model, ckpt = load_model(model_path, acts, device)
        st, n_lags = ckpt["settings"], ckpt["n_lags"]
        rows = build_pairs(meta, config, max(st["min_pos"], n_lags), st["keep_whitespace"],
                           config["model"], drop_punct=st.get("drop_punct", False),
                           exclude_sources=st.get("exclude_sources"))
        n_docs = len(docs)
        val_docs = np.zeros(n_docs, dtype=bool)
        val_docs[np.random.default_rng(0).permutation(n_docs)[
            : max(1, int(n_docs * st["val_doc_frac"]))]] = True
        is_val = val_docs[meta["doc_id"][rows]]
        train_idx, val_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
        norm = per_component_rms(acts, rows[train_idx])
        fetch = make_fetch(acts, rows, n_lags, norm, np.zeros((1, acts.shape[1]), dtype=np.float32),
                           np.zeros(len(rows), dtype=np.int64))
        _, h, _ = latents_and_eps(model, fetch, val_idx, device)
        r = rows[val_idx]
        doc = meta["doc_id"][r]
        source = np.array([docs[d]["source"] for d in doc])
        genre = np.array([genre_of(s) for s in source])
        tok = meta["token_id"][r]
        z = (h - h.mean(0)) / h.std(0)
        m = z.shape[1]

        # 1. per-end statistics for the components and for random directions
        typical = describe_by_type(h, r, meta, tokenizer, 20, 15)
        id_of = {}
        for ends in typical:
            for side in ("high", "low"):
                for x in ends[side]:
                    if x["token"] not in id_of:
                        id_of[x["token"]] = tokenizer.encode(x["token"])[0]
        comp_ends, ctx_rows = [], []
        for i in range(m):
            order = np.argsort(z[:, i])
            for side, sel in (("high", order[::-1][: args.top]), ("low", order[: args.top])):
                stats = end_stats(z[:, i], sel, doc, genre, source)
                med, per_tok = name_concentration(typical[i][side], tok, doc, id_of)
                stats.update({"component": i, "end": side, "name_tokens_median_docs": med,
                              "name_tokens_docs": per_tok,
                              "name_tokens": [x["token"] for x in typical[i][side]]})
                comp_ends.append(stats)
                for rank, k in enumerate(sel, start=1):
                    row = r[k]
                    lo = max(row - args.context, row - meta["pos"][row])
                    left = tokenizer.decode(meta["token_id"][lo:row].tolist())
                    right = tokenizer.decode(meta["token_id"][row + 1: row + 1 + args.context].tolist())
                    ctx_rows.append({"component": i, "end": side, "rank": rank, "value": round(float(z[k, i]), 3),
                                     "doc": int(doc[k]), "source": source[k], "genre": genre[k],
                                     "context": f"{left}[[{tokenizer.decode([int(tok[k])])}]]{right}".replace("\n", "\\n"),
                                     "topic": ""})
        rand_ends = []
        for _ in range(args.n_random):
            v = rng.standard_normal(m)
            v /= np.linalg.norm(v)
            proj = z @ v
            order = np.argsort(proj)
            for sel in (order[::-1][: args.top], order[: args.top]):
                rand_ends.append(end_stats(proj, sel, doc, genre, source))

        # 2. causes of the genre axes
        sample = rng.choice(len(r), size=min(30_000, len(r)), replace=False)
        x = np.asarray(acts[np.sort(r[sample])], dtype=np.float64) / norm
        x -= x.mean(0)
        _, s, vt = np.linalg.svd(x, full_matrices=False)
        pcs = x @ vt[: args.n_pcs].T
        hz = z[sample][np.argsort(r[sample])]
        cc = canonical_corr(hz, pcs)
        var_share = (s[: args.n_pcs] ** 2 / (s ** 2).sum()).tolist()
        g_sample = genre[sample][np.argsort(r[sample])]
        s_sample = source[sample][np.argsort(r[sample])]
        x_r2_genre = float((between_r2(x, g_sample) * (x ** 2).sum(0)).sum() / (x ** 2).sum())
        x_r2_source = float((between_r2(x, s_sample) * (x ** 2).sum(0)).sum() / (x ** 2).sum())
        pc_r2_genre = between_r2(pcs, g_sample).tolist()
        h_r2_genre = between_r2(z, genre).tolist()
        h_r2_source = between_r2(z, source).tolist()
        cands = build_u_candidates(meta, rows, config["sources"], np.random.default_rng(0),
                                   token_tables(config["model"]),
                                grammar=load_syntax(args.run))
        u = cands[args.u]["labels"][val_idx]
        mi, mi_norm = mutual_info(u, genre)

        name = Path(model_path).stem
        with open(out_dir / f"{name}_contexts.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(ctx_rows[0].keys()))
            w.writeheader()
            w.writerows(ctx_rows)

        def summary(ends):
            a = lambda k: np.array([e[k] for e in ends])
            return {"n_ends": len(ends),
                    "median_n_docs": float(np.median(a("n_docs"))),
                    "share_doc_specific(n_docs<=3)": float(np.mean(a("n_docs") <= 3)),
                    "median_genre_purity": float(np.median(a("genre_purity"))),
                    "share_genre_pure(>=0.8)": float(np.mean(a("genre_purity") >= 0.8)),
                    "median_source_purity": float(np.median(a("source_purity")))}

        results[name] = {
            "components": summary(comp_ends), "random_directions": summary(rand_ends),
            "ends": comp_ends,
            "pcs_variance_share": var_share, "canonical_corr_h_vs_top_pcs": cc.tolist(),
            "x_between_r2": {"genre": x_r2_genre, "source": x_r2_source},
            "top_pcs_between_r2_genre": pc_r2_genre,
            "h_between_r2": {"genre": h_r2_genre, "source": h_r2_source},
            "genre_share": {g: float(np.mean(genre == g)) for g in np.unique(genre)},
            "mi_u_genre": mi, "mi_u_genre_normalized": mi_norm,
        }
        res = results[name]
        print(f"\n===== {name} ({len(r)} held-out tokens) =====")
        print("  components :", res["components"])
        print("  random dirs:", res["random_directions"])
        for e in comp_ends:
            print(f"   h{e['component']} {e['end']:>4}: docs {e['n_docs']:>2}  genre {e['top_genre']:<6} "
                  f"{e['genre_purity']:.2f}  source {e['source_purity']:.2f}  name-token docs (median) "
                  f"{e['name_tokens_median_docs']:.0f}  | {' / '.join(t.strip() for t in e['name_tokens'][:5])}")
        print(f"  canonical corr h vs top {args.n_pcs} PCs: {np.round(cc, 3)} (PC variance share "
              f"{np.round(var_share[:5], 3)} ...)")
        print(f"  between-group R^2 of x: genre {x_r2_genre:.3f}, source {x_r2_source:.3f}")
        print(f"  between-group R^2 of top PCs (genre): {np.round(pc_r2_genre, 3)}")
        print(f"  between-group R^2 of h: genre {np.round(h_r2_genre, 3)}, source {np.round(h_r2_source, 3)}")
        print(f"  genre share {res['genre_share']} | MI(u, genre) {mi:.3f} nats, normalized {mi_norm:.3f}")

    save_json(out_dir / "summary.json", results)
    print(f"\n[saved] {out_dir}")


if __name__ == "__main__":
    main()
