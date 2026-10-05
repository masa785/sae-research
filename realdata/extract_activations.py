"""Extract residual-stream activations from a causal LM, keeping document labels.

Unlike the dictionary_learning ActivationBuffer used in examples/, this script
keeps document boundaries, source labels and token positions. That is required
to build auxiliary variables u (document source, position bin, ...) and to cut
time windows that never cross a document boundary.

Each document is run through the model once, as a single context truncated to
--max-tokens-per-doc tokens. Tokens beyond that are dropped rather than chunked,
so every stored activation has the full preceding context of its own document.

Two optional additions (2026-09-29), both off by default so earlier runs are unchanged:

  --replace-levels p_0,...,p_K  An exogenous auxiliary variable. For every token a level
      k_t is drawn uniformly at random and the token is replaced, with probability p_k, by
      a token drawn from the corpus unigram distribution. u_t = k_t is fixed before token t
      is fed in and is independent of the text, so it can reach the activations only
      through what the replacement does -- the way the synthetic data generates u. The
      text-derived u's all failed because the activations encode them directly.
  --save-entropy  Run the full model and store the entropy of the next-token distribution
      at each position (an endogenous, uncertainty-type u, after Virolainen 2026).

Output directory (results/realdata/<timestamp>_<tag>/):
    acts.npy     float16, (n_tokens, d_model), rows are concatenated documents
    meta.npz     doc_id, pos, token_id (int32) and source_id (int16), per row. token_id is
                 what the model saw; with --replace-levels also u_level (int8), replaced
                 (bool) and orig_token_id (int32); with --save-entropy also entropy (float32)
    docs.json    per-document record: doc_id, line, source, offset, n_tokens, n_tokens_full
    config.json  run settings, source names, per-source token counts, git commit
"""

import argparse
import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
FLOAT16_MAX = float(np.finfo(np.float16).max)


class _StopForward(Exception):
    """Raised inside the forward hook to skip the layers after the target block."""


def get_block(model, layer):
    """Return the transformer block whose output is the residual stream after `layer`."""
    arch = model.config.architectures[0]
    if arch == "GPTNeoXForCausalLM":
        return model.gpt_neox.layers[layer]
    if arch == "Qwen2ForCausalLM":
        return model.model.layers[layer]
    raise ValueError(f"Unsupported architecture: {arch}")


def run_to_layer(model, block, input_ids):
    """Run the model up to `block` and return its output, shape (batch, seq, d_model)."""
    captured = {}

    def hook(module, inputs, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output
        raise _StopForward

    handle = block.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids=input_ids)
    except _StopForward:
        pass
    finally:
        handle.remove()
    return captured["h"]


def run_full(model, block, input_ids):
    """Full forward pass. Returns the output of `block` and the next-token entropy per position."""
    captured = {}

    def hook(module, inputs, output):
        captured["h"] = output[0] if isinstance(output, tuple) else output

    handle = block.register_forward_hook(hook)
    try:
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits[0].float()
            logp = torch.log_softmax(logits, dim=-1)
            entropy = -(logp.exp() * logp).sum(dim=-1)
    finally:
        handle.remove()
    return captured["h"], entropy


def verify_layer_index(model, block, input_ids, layer):
    """Check that the hooked output equals hidden_states[layer + 1] of a full forward pass.

    hidden_states[0] is the embedding output, so the output of block `layer` is
    hidden_states[layer + 1]. The last entry has the final layer norm applied,
    so the check is skipped for the last layer.
    """
    if layer == model.config.num_hidden_layers - 1:
        print("[verify] skipped: last layer output has the final layer norm applied")
        return None
    hooked = run_to_layer(model, block, input_ids)
    with torch.no_grad():
        ref = model(input_ids=input_ids, output_hidden_states=True).hidden_states[layer + 1]
    max_err = (hooked - ref).abs().max().item()
    scale = ref.abs().max().item()
    if max_err > 1e-4 * max(scale, 1.0):
        raise RuntimeError(f"hooked output != hidden_states[{layer + 1}] (max err {max_err:.3e})")
    print(f"[verify] hooked output == hidden_states[{layer + 1}] (max err {max_err:.2e}, max |h| {scale:.1f})")
    return max_err


def load_docs(path):
    """Read a Pile-style jsonl file. Returns records with the original line index."""
    docs = []
    with open(path, encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            record = json.loads(line)
            text = record.get("text", "")
            if not text.strip():
                continue
            meta = record.get("meta") or {}
            docs.append({"line": line_idx, "text": text, "source": meta.get("pile_set_name", "unknown")})
    return docs


def git_commit():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())
        return {"commit": commit, "dirty": dirty}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


def resolve_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_run(run_dir, mmap=True):
    """Load an extraction run. `acts` is memory-mapped by default."""
    run_dir = Path(run_dir)
    acts = np.load(run_dir / "acts.npy", mmap_mode="r" if mmap else None)
    meta = dict(np.load(run_dir / "meta.npz"))
    with open(run_dir / "docs.json", encoding="utf-8") as f:
        docs = json.load(f)
    with open(run_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    return acts, meta, docs, config


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(REPO_ROOT / "mini_pile.jsonl"))
    p.add_argument("--model", default="EleutherAI/pythia-160m-deduped")
    p.add_argument("--layer", type=int, default=8)
    p.add_argument("--max-tokens-per-doc", type=int, default=1024)
    p.add_argument("--min-tokens", type=int, default=16, help="documents shorter than this are skipped")
    p.add_argument("--limit-docs", type=int, default=None, help="use only the first N documents (smoke test)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--out-root", default=str(REPO_ROOT / "results" / "realdata"))
    p.add_argument("--tag", default="acts")
    p.add_argument("--replace-levels", default="",
                   help="comma-separated replacement probabilities, one per level of u (empty = off)")
    p.add_argument("--replace-seed", type=int, default=0)
    p.add_argument("--save-entropy", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = resolve_device(args.device)

    docs = load_docs(args.data)
    if args.limit_docs is not None:
        docs = docs[: args.limit_docs]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    max_ctx = getattr(model.config, "max_position_embeddings", None)
    if max_ctx is not None and args.max_tokens_per_doc > max_ctx:
        raise ValueError(f"--max-tokens-per-doc {args.max_tokens_per_doc} exceeds model context {max_ctx}")
    block = get_block(model, args.layer)
    d_model = model.config.hidden_size

    # Tokenize everything first so the output array can be preallocated.
    kept, n_skipped = [], 0
    for doc in docs:
        ids = tokenizer(doc["text"], add_special_tokens=False)["input_ids"]
        if len(ids) < args.min_tokens:
            n_skipped += 1
            continue
        kept.append({**doc, "ids": ids[: args.max_tokens_per_doc], "n_tokens_full": len(ids)})
    if not kept:
        raise RuntimeError("no documents left after filtering")

    levels = [float(v) for v in args.replace_levels.split(",")] if args.replace_levels else []
    if levels:
        # Replacements come from the corpus unigram distribution, so a replaced token is
        # an ordinary token in the wrong place rather than a never-seen id.
        rng = np.random.default_rng(args.replace_seed)
        all_ids = np.concatenate([np.asarray(d["ids"]) for d in kept])
        vocab, counts = np.unique(all_ids, return_counts=True)
        unigram = counts / counts.sum()
        for doc in kept:
            orig = np.asarray(doc["ids"], dtype=np.int64)
            level = rng.integers(0, len(levels), size=len(orig))
            replaced = rng.random(len(orig)) < np.asarray(levels)[level]
            new = orig.copy()
            new[replaced] = rng.choice(vocab, size=int(replaced.sum()), p=unigram)
            doc.update(orig_ids=orig, ids=new.tolist(), u_level=level, replaced=replaced)

    sources = sorted({d["source"] for d in kept})
    source_to_id = {s: i for i, s in enumerate(sources)}
    n_tokens = sum(len(d["ids"]) for d in kept)

    out_dir = Path(args.out_root) / f"{datetime.now():%Y%m%d_%H%M%S}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    print(f"[results] {out_dir}")
    print(f"[data] {len(kept)} docs kept, {n_skipped} skipped (< {args.min_tokens} tokens), {n_tokens} tokens")

    verify_ids = torch.tensor([kept[0]["ids"]], device=device)
    verify_err = verify_layer_index(model, block, verify_ids, args.layer)

    acts = np.lib.format.open_memmap(out_dir / "acts.npy", mode="w+", dtype=np.float16, shape=(n_tokens, d_model))
    doc_id = np.empty(n_tokens, dtype=np.int32)
    pos = np.empty(n_tokens, dtype=np.int32)
    token_id = np.empty(n_tokens, dtype=np.int32)
    source_id = np.empty(n_tokens, dtype=np.int16)
    extra = {}
    if levels:
        extra.update(u_level=np.empty(n_tokens, dtype=np.int8), replaced=np.empty(n_tokens, dtype=bool),
                     orig_token_id=np.empty(n_tokens, dtype=np.int32))
    if args.save_entropy:
        extra["entropy"] = np.empty(n_tokens, dtype=np.float32)

    doc_records = []
    max_abs = 0.0
    offset = 0
    start = time.time()
    for i, doc in enumerate(kept):
        ids = doc["ids"]
        n = len(ids)
        input_ids = torch.tensor([ids], device=device)
        if args.save_entropy:
            h, entropy = run_full(model, block, input_ids)
            extra["entropy"][offset : offset + n] = entropy.cpu().numpy()
            h = h[0].float().cpu().numpy()
        else:
            h = run_to_layer(model, block, input_ids)[0].float().cpu().numpy()
        max_abs = max(max_abs, float(np.abs(h).max()))
        if max_abs >= FLOAT16_MAX:
            raise OverflowError(f"activation magnitude {max_abs:.1f} does not fit in float16 (doc line {doc['line']})")

        acts[offset : offset + n] = h.astype(np.float16)
        doc_id[offset : offset + n] = i
        pos[offset : offset + n] = np.arange(n, dtype=np.int32)
        token_id[offset : offset + n] = ids
        source_id[offset : offset + n] = source_to_id[doc["source"]]
        if levels:
            extra["u_level"][offset : offset + n] = doc["u_level"]
            extra["replaced"][offset : offset + n] = doc["replaced"]
            extra["orig_token_id"][offset : offset + n] = doc["orig_ids"]
        doc_records.append({
            "doc_id": i,
            "line": doc["line"],
            "source": doc["source"],
            "offset": offset,
            "n_tokens": n,
            "n_tokens_full": doc["n_tokens_full"],
        })
        offset += n

        if (i + 1) % 100 == 0 or i + 1 == len(kept):
            elapsed = time.time() - start
            print(f"[extract] {i + 1}/{len(kept)} docs, {offset}/{n_tokens} tokens, {elapsed:.0f}s")

    acts.flush()
    del acts
    np.savez(out_dir / "meta.npz", doc_id=doc_id, pos=pos, token_id=token_id, source_id=source_id, **extra)
    with open(out_dir / "docs.json", "w", encoding="utf-8") as f:
        json.dump(doc_records, f, ensure_ascii=False)

    tokens_per_source = Counter()
    docs_per_source = Counter()
    for rec in doc_records:
        tokens_per_source[rec["source"]] += rec["n_tokens"]
        docs_per_source[rec["source"]] += 1

    config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "data": str(Path(args.data).resolve()),
        "model": args.model,
        "layer": args.layer,
        "hook": f"output of block {args.layer} (== hidden_states[{args.layer + 1}])",
        "d_model": d_model,
        "max_tokens_per_doc": args.max_tokens_per_doc,
        "min_tokens": args.min_tokens,
        "limit_docs": args.limit_docs,
        "add_special_tokens": False,
        "device": str(device),
        "storage_dtype": "float16",
        "n_docs": len(doc_records),
        "n_docs_skipped": n_skipped,
        "n_tokens": n_tokens,
        "max_abs_activation": max_abs,
        "verify_max_err": verify_err,
        "sources": sources,
        "tokens_per_source": dict(tokens_per_source.most_common()),
        "docs_per_source": dict(docs_per_source.most_common()),
        "elapsed_sec": round(time.time() - start, 1),
        "git": git_commit(),
        "replace_levels": levels,
        "replace_seed": args.replace_seed if levels else None,
        "replaced_fraction": float(extra["replaced"].mean()) if levels else 0.0,
        "save_entropy": args.save_entropy,
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"[done] {n_tokens} tokens x {d_model} dims, max |h| {max_abs:.1f}, {config['elapsed_sec']}s")
    for source, count in tokens_per_source.most_common():
        print(f"  {source:20s} docs={docs_per_source[source]:4d} tokens={count:7d}")


if __name__ == "__main__":
    main()
