"""Shared pieces for screening auxiliary-variable (u) candidates.

The theory (docs/papers/非線形モデルにおける同定可能性.md, A2-A4) asks u to modulate
the *scale* of the exogenous noise, per component, with at least m+1 distinct values
whose natural parameters span R^m (A3 / SV condition).

We cannot observe the latent noise, so we screen on a proxy: project the activations
onto their top-m principal directions, fit a pooled VAR(1) inside documents, and treat
the residuals (innovations) as a stand-in for the noise. Passing this screen does not
prove A2-A3 hold for the latent noise, but failing it rules a candidate out.
"""

import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG2_POS_EDGES = [2, 4, 8, 16, 32, 64, 128, 256, 512]
COARSE_POS_EDGES = [8, 64]


def fit_pca(acts, rows, n_components, chunk=50_000):
    """Mean and top principal directions over `rows`, accumulated in chunks (float64)."""
    d = acts.shape[1]
    total = np.zeros(d)
    gram = np.zeros((d, d))
    n = 0
    for start in range(0, len(rows), chunk):
        block = np.asarray(acts[rows[start : start + chunk]], dtype=np.float64)
        total += block.sum(axis=0)
        gram += block.T @ block
        n += len(block)
    mean = total / n
    cov = gram / n - np.outer(mean, mean)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    explained = eigvals[:n_components].sum() / eigvals.sum()
    return mean, eigvecs[:, :n_components], eigvals, float(explained)


def project(acts, mean, components, chunk=50_000):
    """Project every row onto the principal directions. Returns (n_rows, n_components)."""
    out = np.empty((acts.shape[0], components.shape[1]), dtype=np.float64)
    for start in range(0, acts.shape[0], chunk):
        block = np.asarray(acts[start : start + chunk], dtype=np.float64)
        out[start : start + chunk] = (block - mean) @ components
    return out


def fit_var1(x, target_rows):
    """Pooled VAR(1) with intercept, fitted on (row-1 -> row) pairs. Returns A, c, residuals, r2."""
    y = x[target_rows]
    x_prev = x[target_rows - 1]
    design = np.concatenate([x_prev, np.ones((len(x_prev), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coef
    resid = y - pred
    r2 = 1.0 - resid.var(axis=0) / y.var(axis=0)
    return coef[:-1].T, coef[-1], resid, r2


def bin_positions(pos, edges):
    """Bin token positions into half-open intervals defined by `edges` (log2-ish)."""
    return np.searchsorted(np.asarray(edges), pos, side="right").astype(np.int64)


SURFACE_CLASSES = ["word", "cap_word", "subword", "number",
                   "punct", "punct_end", "space", "other"]
SENTENCE_FINAL = set(".!?。！？")
SENT_POS_EDGES = [1, 2, 4, 8, 16, 32]
LINE_POS_EDGES = [4, 32]


def token_tables(model_name):
    """Per-token-id lookup tables derived from the tokenizer alone.

    `class` is the surface class (the u^syntax component of docs/papers/定式化.md);
    `newline` marks tokens that contain a line break, used as a structural boundary.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab = tokenizer.get_vocab()
    size = max(vocab.values()) + 1
    classes = np.full(size, SURFACE_CLASSES.index("other"), dtype=np.int64)
    newline = np.zeros(size, dtype=bool)
    for token, idx in vocab.items():
        text = tokenizer.convert_tokens_to_string([token])
        body = text.strip()
        if not body:
            name = "space"
        elif any(ch.isdigit() for ch in body):
            name = "number"
        elif not any(ch.isalnum() for ch in body):
            # Sentence-final punctuation is kept apart: it dominates the top principal
            # directions (2026-09-28) and it is the one boundary marker in this set.
            name = "punct_end" if set(body) <= SENTENCE_FINAL else "punct"
        elif text[:1].isspace():
            name = "cap_word" if body[0].isupper() else "word"
        else:
            name = "subword"
        classes[idx] = SURFACE_CLASSES.index(name)
        newline[idx] = "\n" in text
    return {"class": classes, "newline": newline}


def distance_since(flag, doc_id):
    """Tokens since the last position where `flag` held, counted inside the document.

    Only positions strictly before t are consulted, so the value never looks at the token
    it labels -- that is what keeps it out of eps_t (A4). The start of a document counts
    as a boundary. The result resets at every boundary, so unlike source or position it
    cannot be constant inside a document, which is what closes the A2 shortcut.
    """
    out = np.empty(len(flag), dtype=np.int64)
    last, current_doc = -1, -1
    for i in range(len(flag)):
        if doc_id[i] != current_doc:
            last, current_doc = i - 1, doc_id[i]
        out[i] = i - last
        if flag[i]:
            last = i
    return out


def load_syntax(run):
    """syntax_labels.npz of a run (syntax_labels.py), or None if it has not been computed."""
    from pathlib import Path
    path = Path(run) / "syntax_labels.npz"
    return dict(np.load(path)) if path.exists() else None


def build_u_candidates(meta, rows, sources, rng, tables=None, grammar=None):
    """Auxiliary-variable candidates evaluated on `rows`.

    Kept for the record, both rejected on 2026-09-28/29:

    - source / posbin / src_x_pos: determined by the document or the position, so they are
      constant (or near enough) inside a document. The optimizer exploits that -- it drives
      eps_hat to a document-constant signal, which any such u reads for free, breaking A2.
    - syntax: the surface class of the target token, hence a deterministic function of x_t
      and so of eps_t given the window. The differencing of Lemma 1 step 3 then has a single
      u per (eps, window) and cannot be carried out (A4).

    The candidates that survive both are clocks driven by structure in the text: computed
    from the past only (so not a function of eps_t), reset at boundaries (so never constant
    inside a document), and not recoverable from the L-lag window (so u still varies once
    the window is fixed). That last part is available only because the model is Markov of
    order L while the text is not.

    - sentpos:  tokens since the last sentence-final token, binned
    - linepos:  tokens since the last line break, coarsely binned
    - sentpos_x_linepos: their product, for margin over the m+1 domains A3 needs
    - random:   labels of `source` shuffled; the control that must fail the screen
    """
    source_id = meta["source_id"][rows].astype(np.int64)
    pos = meta["pos"][rows]
    posbin = bin_positions(pos, LOG2_POS_EDGES)
    coarse = bin_positions(pos, COARSE_POS_EDGES)
    product = source_id * (coarse.max() + 1) + coarse
    _, product = np.unique(product, return_inverse=True)

    candidates = {
        "source": {"labels": source_id, "names": list(sources)},
        "posbin": {"labels": posbin, "names": _posbin_names(LOG2_POS_EDGES)},
        "src_x_pos": {"labels": product, "names": None},
        "random": {"labels": rng.permutation(source_id), "names": None},
    }
    # Exogenous u (2026-09-29): the replacement level drawn at random for each token by
    # extract_activations.py --replace-levels. Independent of the text and fixed before
    # the token is fed in, like u in the synthetic data.
    if "u_level" in meta:
        _, level = np.unique(meta["u_level"][rows], return_inverse=True)
        candidates["replace_level"] = {"labels": level, "names": None}
    # Endogenous, uncertainty-type u (after Virolainen 2026, where a lagged uncertainty
    # index modulates the shock scale): entropy of the model's prediction made at t-1,
    # i.e. its uncertainty about token t, cut into quantile bins. Determined before
    # token t, but computed by the model from the same text.
    if "entropy" in meta:
        prev_entropy = meta["entropy"][rows - 1]
        edges = np.quantile(prev_entropy, np.linspace(0, 1, 9)[1:-1])
        candidates["entropy_prev"] = {"labels": np.searchsorted(edges, prev_entropy),
                                      "names": [f"q{i}" for i in range(8)]}
    if tables is not None:
        token_id = meta["token_id"]
        doc_id = meta["doc_id"]
        present, syntax = np.unique(tables["class"][token_id[rows]], return_inverse=True)
        candidates["syntax"] = {"labels": syntax,
                                "names": [SURFACE_CLASSES[i] for i in present]}

        is_sentence_end = tables["class"][token_id] == SURFACE_CLASSES.index("punct_end")
        sent_bins, sentpos = np.unique(
            bin_positions(distance_since(is_sentence_end, doc_id)[rows], SENT_POS_EDGES),
            return_inverse=True)
        line_bins, linepos = np.unique(
            bin_positions(distance_since(tables["newline"][token_id], doc_id)[rows],
                          LINE_POS_EDGES),
            return_inverse=True)
        _, product = np.unique(sentpos * (linepos.max() + 1) + linepos,
                               return_inverse=True)
        sent_names = _edge_names(SENT_POS_EDGES)
        line_names = _edge_names(LINE_POS_EDGES)
        # The design in docs/papers/定式化.md specifies u = (domain, position, syntax). Its
        # syntax (the current token's class) reads eps_t and fails A4, so the three-way
        # combination is built with the *previous* token's class instead (2026-09-29):
        # determined by the past, and changing on nearly every token. It is still readable
        # from x_{t-1}, so A4's second half (not a function of the window) is at risk.
        _, prevsyn = np.unique(tables["class"][token_id[rows - 1]], return_inverse=True)
        source_id_rows = meta["source_id"][rows].astype(np.int64)
        _, src_sent_prev = np.unique(
            (source_id_rows * (sentpos.max() + 1) + sentpos) * (prevsyn.max() + 1) + prevsyn,
            return_inverse=True)
        _, sent_line_prev = np.unique(
            (sentpos * (linepos.max() + 1) + linepos) * (prevsyn.max() + 1) + prevsyn,
            return_inverse=True)
        candidates["prevsyn"] = {"labels": prevsyn, "names": None}
        candidates["src_x_sent_x_prevsyn"] = {"labels": src_sent_prev, "names": None}
        candidates["sent_x_line_x_prevsyn"] = {"labels": sent_line_prev, "names": None}
        candidates["sentpos"] = {"labels": sentpos,
                                 "names": [sent_names[i] for i in sent_bins]}
        candidates["linepos"] = {"labels": linepos,
                                 "names": [line_names[i] for i in line_bins]}
        candidates["sentpos_x_linepos"] = {"labels": product, "names": None}
        # Grammatical labels from the past only (syntax_labels.py, 2026-10-28): the previous
        # token's part of speech, whether a subordinate clause has been opened earlier in the
        # sentence, and the tense / voice of the last verb before t.
        if grammar is not None:
            prev_pos = grammar["prev_pos"][rows].astype(np.int64)
            clause = grammar["clause_open"][rows].astype(np.int64)
            tense = grammar["tense_last"][rows].astype(np.int64)
            _, sent_line_pos = np.unique(product * (prev_pos.max() + 1) + prev_pos, return_inverse=True)
            _, base_clause_tense = np.unique(
                (sent_line_prev * 2 + clause) * (tense.max() + 1) + tense, return_inverse=True)
            candidates["prev_pos"] = {"labels": prev_pos, "names": None}
            candidates["sent_x_line_x_prevpos"] = {"labels": sent_line_pos, "names": None}
            candidates["base_x_clause_x_tense"] = {"labels": base_clause_tense, "names": None}
    return candidates


def _edge_names(edges):
    names, low = [], 0
    for edge in edges:
        names.append(f"[{low},{edge})")
        low = edge
    names.append(f"[{low},inf)")
    return names


def time_shuffled_control(labels, doc_id, rng):
    """u with its temporal structure intact but its alignment to the activations destroyed.

    Each document's u sequence is replaced by a different document's, wrapped if the
    lengths differ, so the marginal distribution and the autocorrelation of u are kept
    while any relation to the activations is gone.

    What it controls for, and what it does not (corrected 2026-09-29). Borrowing another
    document's sequence keeps u's autocorrelation but also removes "u is predictable from
    this document's content" -- which is exactly what the encoder exploits when it writes
    u into h. So a gap above this control is NOT the genuine scale modulation: it only
    rules out artifacts of u's marginal and autocorrelation. Its real use is as a paired
    baseline -- identical u statistics, no relation to the data -- for the h probe and the
    eps ACF, where the difference isolates what the alignment itself causes.
    """
    order = np.argsort(doc_id, kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(doc_id[order])) + 1)
    n = len(blocks)
    # A derangement, so no document ever donates to itself.
    donors = (np.arange(n) + 1 + rng.integers(0, max(n - 1, 1), size=n)) % n
    out = np.empty_like(labels)
    for i, block in enumerate(blocks):
        source = labels[blocks[donors[i]]]
        reps = int(np.ceil(len(block) / len(source)))
        out[block] = np.tile(source, reps)[: len(block)]
    return out


def center_within(series, groups):
    """Subtract each group's own mean (e.g. per document)."""
    out = np.array(series, dtype=np.float64, copy=True)
    for k in np.unique(groups):
        sel = groups == k
        out[sel] -= out[sel].mean(axis=0)
    return out


def shuffle_within(series, groups, rng):
    """Permute rows inside each group, destroying order but keeping group membership."""
    out = np.array(series, copy=True)
    for k in np.unique(groups):
        idx = np.flatnonzero(groups == k)
        out[idx] = series[rng.permutation(idx)]
    return out


def acf_split(series, doc_id, pos, rng):
    """Lag-1 autocorrelation split into its two sources (2026-09-29).

    - raw:          as reported until 2026-09-29, with a global mean
    - within:       after removing each document's mean -- genuine slow variation
    - offset_floor: after shuffling inside each document -- what per-document mean
                    offsets alone produce

    `raw` mixes the other two. They mean different things for A2: a per-document offset
    in eps_hat is u moving the location (forbidden, scale modulation only), while slow
    variation within a document is a failure of temporal independence.
    """
    return {
        "raw": series_autocorrelation(series, doc_id, pos, [1])["1"],
        "within": series_autocorrelation(center_within(series, doc_id), doc_id, pos, [1])["1"],
        "offset_floor": series_autocorrelation(shuffle_within(series, doc_id, rng),
                                               doc_id, pos, [1])["1"],
    }


def u_probe(h_train, u_train, h_test, u_test):
    """Held-out accuracy of a linear probe u <- h, with the majority rate.

    Applied to the *trained model's own* h_{t-1} this is the A4 check that matters: the
    PCA-5 probe of check_a4.py cannot certify A4 (it recovered syntax, a deterministic
    function of x_t, only 65% of the time), and the encoder is free to write u into h
    whenever that helps the GCL term.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(h_train)
    clf = LogisticRegression(max_iter=1000).fit(scaler.transform(h_train), u_train)
    counts = np.bincount(u_test)
    return {"accuracy": float(clf.score(scaler.transform(h_test), u_test)),
            "majority": float(counts.max() / counts.sum())}


def label_persistence(labels, doc_id, pos):
    """P(u_t == u_{t-1}) over neighbouring target tokens: how slowly u changes.

    This is the quantity that decides how much the degenerate solution can exploit a
    candidate -- a u that holds its value for many tokens can be tracked by a slowly
    varying eps_hat, whatever resets it later.
    """
    same = (doc_id[1:] == doc_id[:-1]) & (pos[1:] - pos[:-1] == 1)
    rows = np.flatnonzero(same) + 1
    if len(rows) == 0:
        return None
    return float((labels[rows] == labels[rows - 1]).mean())


def series_autocorrelation(series, doc_id, pos, lags):
    """Within-document autocorrelation at consecutive positions, averaged over dimensions.

    Applied to eps_hat this is the quantity A2 wants at zero; applied to h it says how much
    of the representation is constant inside a document. Pairs are kept only when the rows
    are `lag` apart in the array *and* `lag` apart in position, so dropped tokens do not
    silently become neighbours.
    """
    mean, var = series.mean(axis=0), series.var(axis=0)
    out = {}
    for lag in lags:
        same = (doc_id[lag:] == doc_id[:-lag]) & (pos[lag:] - pos[:-lag] == lag)
        rows = np.flatnonzero(same) + lag
        if len(rows) < 500:
            out[str(lag)] = None
            continue
        a, b = series[rows] - mean, series[rows - lag] - mean
        out[str(lag)] = float(np.mean((a * b).mean(axis=0) / var))
    return out


def _posbin_names(edges):
    names, low = [], 0
    for edge in edges:
        names.append(f"[{low},{edge})")
        low = edge
    names.append(f"[{low},inf)")
    return names


def domain_scales(resid, labels, n_domains):
    """Per-domain, per-dim Laplace scale (mean |r|), location (mean r) and counts."""
    m = resid.shape[1]
    scale = np.zeros((n_domains, m))
    loc = np.zeros((n_domains, m))
    counts = np.zeros(n_domains, dtype=np.int64)
    for k in range(n_domains):
        sel = labels == k
        counts[k] = sel.sum()
        if counts[k] == 0:
            continue
        block = resid[sel]
        scale[k] = np.abs(block).mean(axis=0)
        loc[k] = block.mean(axis=0)
    return scale, loc, counts


def normalize_scales(scale, counts):
    """Apply the A5 normalization E_u[b_i] = 1, weighting domains by their token counts."""
    weights = counts / counts.sum()
    return scale / (weights @ scale)


def sv_condition(scale_normalized, counts, min_count=1):
    """Rank and singular values of [lambda_i(u_j) - lambda_i(u_0)], lambda = -1/b (A3).

    Mirrors synthetic/gcl_sae/data.py check_sv_condition, but drops domains with too
    few tokens, whose scale estimates would be noise.
    """
    keep = np.flatnonzero(counts >= min_count)
    lam = -1.0 / scale_normalized[keep]
    diff = lam[1:] - lam[0]
    m = scale_normalized.shape[1]
    svals = np.linalg.svd(diff, compute_uv=False) if len(diff) else np.zeros(0)
    rank = int(np.linalg.matrix_rank(diff)) if len(diff) else 0
    return {
        "n_domains_used": int(len(keep)),
        "required_domains": m + 1,
        "rank": rank,
        "full_rank": bool(rank >= m),
        "singular_values": svals.tolist(),
        "sigma_min": float(svals[-1]) if len(svals) >= m else 0.0,
        "condition_number": float(svals[0] / svals[-1]) if len(svals) >= m and svals[-1] > 0 else float("inf"),
    }


def save_json(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=float)
    print(f"[saved] {path}")
