"""複数ランを条件ごとに集計して表(markdown / csv)を作る。

Phase B の DoD「マルチシード統計の表」の器。各ランの metrics から
MCC / B_err / M_err / 合計 / SHD を拾い、条件ごとに平均±標準偏差・中央値を出す。

使い方:
    ../.venv/bin/python aggregate.py \
        --group 'GCLあり=../results/synthetic/*sp1e3_100k_s4*' \
        --group 'GCLなし=../results/synthetic/*nogcl1e3_s4*' \
        --out ../results/synthetic/summary_gcl_ablation

--out を付けると <out>.md と <out>.csv を書く(省略時は標準出力のみ)。

指標の出所:
- 既定は `metrics_reeval.json`(eval_from_checkpoint.py による再評価)があればそれ、
  無ければ `metrics.json` の postprocess。どちらも **MCC ベース置換補正**の値を使う
  (LiNGAM ベース置換は現状うまく機能していない。RESEARCH_LOG 2026-07-26 参照)。
- 参考として学習ループ最終ステップの値(final_step_metrics)も併記する。
"""

import argparse
import csv
import glob
import json
import os
import statistics

# --- DoD(2026-08-04 改訂) -------------------------------------------------
# 旧定義は「B_err + M_err ≤ 0.5」で、これは **h_dim=3(真のエッジ 6 本)専用**だった。
# 誤差もエッジ数もエッジ本数に比例して増えるので、次元をまたぐと同じ閾値が別の厳しさになる。
# 現行は次元で正規化した 2 条件を主とし、旧閾値はエッジ数でスケールさせた形で併記する。
#
#   表現の同定 : MCC ≥ 0.9                         (次元に依存しない)
#   構造の復元 : SHD / 真のエッジ数 ≤ 0.1          (h_dim=3 では SHD ≤ 0.6 = 実質 SHD 0)
#   参考       : B_err + M_err ≤ 0.5 × (エッジ数 / 6)
#
# 真値 a8_fixed のエッジ数は M が m−1(チェーン)、B が m+1(対角 m + シンク→先頭 1)で
# 合計 2m 本(m=3 → 6、m=5 → 10、m=8 → 16)。
DOD_MCC_THRESHOLD = 0.9
DOD_SHD_PER_EDGE = 0.1
DOD_SUM_THRESHOLD_BASE = 0.5   # h_dim=3(6 エッジ)基準。次元に応じてスケールさせる
DOD_SUM_THRESHOLD = DOD_SUM_THRESHOLD_BASE   # 後方互換(旧スクリプトが参照)


def true_edge_count(h_dim):
    """真値 a8_fixed の非ゼロ成分数 = M の m−1 + B の m+1 = 2m。"""
    return 2 * h_dim


def load_baseline_run(run_dir, metrics, scale_mode="aligned"):
    """baselines.py が書く metrics.json(method/raw/aligned 形式)を読む。

    scale_mode: "aligned"(置換+スケール補正。ベースラインに有利な側)/ "raw"(置換のみ)
    """
    s = metrics[scale_mode]
    # baseline_song.py / baselines.py は metrics.json に h_dim を書かない(config は
    # パス文字列)。既定値 3 のままだと h_dim=8 のランでエッジ数が 6 と誤判定され、
    # DoD の正規化と F1 が壊れるので、ランの config.yaml から読み直す(2026-09-08 修正)。
    h_dim = metrics.get("h_dim")
    if h_dim is None:
        h_dim = read_h_dim(run_dir, default=3)
    s_prf = edge_prf(s, true_edge_count(h_dim))
    return {
        "run": os.path.basename(run_dir),
        "seed": metrics.get("seed"),
        "h_dim": h_dim,
        "source": f"baseline:{scale_mode}",
        "mcc": metrics["mcc"],
        "B_err": s["B_err"], "M_err": s["M_err"], "sum_err": s["sum_err"],
        "shd_total": s["shd_total"], "shd_B": s["shd_B"], "shd_M": s["shd_M"],
        "precision": s_prf["precision"], "recall": s_prf["recall"], "f1": s_prf["f1"],
        "train_mcc": None, "train_sum_err": None, "gcl_loss": None,
    }


def read_h_dim(run_dir, default=3):
    """ランの config.yaml から h_dim を読む(無ければ default)。"""
    cfg_path = os.path.join(run_dir, "config.yaml")
    if not os.path.isfile(cfg_path):
        return default
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}
    return cfg.get("h_dim", default)


def load_run(run_dir, scale_mode="aligned"):
    """1ランから指標を抽出する。読めない場合は None。"""
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.isfile(metrics_path):
        return None
    with open(metrics_path) as f:
        metrics = json.load(f)

    if "method" in metrics and "aligned" in metrics:   # baselines.py の出力
        return load_baseline_run(run_dir, metrics, scale_mode)

    post = metrics.get("postprocess")
    reeval_path = os.path.join(run_dir, "metrics_reeval.json")
    source = "metrics.json"
    if os.path.isfile(reeval_path):
        with open(reeval_path) as f:
            post = json.load(f)["postprocess"]
        source = "reeval"
    if post is None:
        return None

    final = metrics.get("final_step_metrics") or {}
    shd = post.get("shd_mcc") or {}
    seed, h_dim = None, 3
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.isfile(cfg_path):
        import yaml
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f) or {}
        seed = cfg.get("seed")
        h_dim = cfg.get("h_dim", 3)

    b_err, m_err = post["B_err_mcc"], post["M_err_mcc"]
    prf = edge_prf(shd, true_edge_count(h_dim))
    return {
        "run": os.path.basename(run_dir),
        "seed": seed,
        "h_dim": h_dim,
        "source": source,
        "mcc": post["final_mcc"],
        "B_err": b_err,
        "M_err": m_err,
        "sum_err": b_err + m_err,
        "shd_total": shd.get("shd_total"),
        "shd_B": shd.get("shd_B"),
        "shd_M": shd.get("shd_M"),
        "precision": prf["precision"],
        "recall": prf["recall"],
        "f1": prf["f1"],
        "train_mcc": final.get("mcc"),
        "train_sum_err": (final.get("B_err", 0) + final.get("M_err", 0)) if final else None,
        "gcl_loss": final.get("gcl_loss"),
    }


def edge_prf(shd, n_true_edges):
    """SHD の内訳からエッジ単位の適合率・再現率・F1 を出す。

    SHD=0 は「全エッジ正解」という二値の基準で、真のエッジ数が次元とともに増える
    (2m)ため高次元では事実上到達不能になる。部分的な復元の質を測るために併記する
    (2026-09-08 追加。閾値は設けず数値のまま報告する)。

    - 見落とし(missing)/ 余分(extra)/ 向き逆(reversed)は metrics の内訳をそのまま使う
    - 向きを誤った辺は「当てた」に数えない(TP から除き、予測本数には含める)
    """
    if not shd or shd.get("shd_total") is None:
        return {"precision": None, "recall": None, "f1": None}
    miss = shd.get("shd_B_missing", 0) + shd.get("shd_M_missing", 0)
    extra = shd.get("shd_B_extra", 0) + shd.get("shd_M_extra", 0)
    rev = shd.get("shd_M_reversed", 0)
    tp = n_true_edges - miss - rev
    predicted = tp + extra + rev
    if predicted <= 0 or n_true_edges <= 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = tp / predicted
    recall = tp / n_true_edges
    denom = precision + recall
    return {"precision": precision, "recall": recall,
            "f1": (2 * precision * recall / denom) if denom > 0 else 0.0}


def summarize(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return None
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "median": statistics.median(values),
        "min": min(values), "max": max(values), "n": len(values),
    }


def fmt(stat, digits=3):
    if stat is None:
        return "—"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def group_report(name, rows):
    lines = [f"### {name}(n={len(rows)})", ""]
    lines.append("| seed | MCC | B_err | M_err | 合計 | SHD_B | SHD_M | SHD計 | gcl_loss |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda x: (x["seed"] is None, x["seed"])):
        gcl = f"{r['gcl_loss']:.4f}" if r["gcl_loss"] is not None else "—"
        lines.append(
            f"| {r['seed']} | {r['mcc']:.4f} | {r['B_err']:.3f} | {r['M_err']:.3f} | "
            f"{r['sum_err']:.3f} | {r['shd_B']} | {r['shd_M']} | {r['shd_total']} | {gcl} |")

    mcc, sum_err, shd = summarize(rows, "mcc"), summarize(rows, "sum_err"), summarize(rows, "shd_total")
    prec, rec, f1 = (summarize(rows, "precision"), summarize(rows, "recall"),
                     summarize(rows, "f1"))
    # 次元で正規化した DoD(2026-08-04 改訂)。エッジ数はランごとの h_dim から決まる。
    edges = {true_edge_count(r.get("h_dim", 3)) for r in rows}
    edge_note = f"{sorted(edges)[0]}" if len(edges) == 1 else "混在"
    dod_mcc = sum(1 for r in rows if r["mcc"] >= DOD_MCC_THRESHOLD)
    dod_shd = sum(1 for r in rows if r["shd_total"] is not None
                  and r["shd_total"] / true_edge_count(r.get("h_dim", 3)) <= DOD_SHD_PER_EDGE)
    shd_zero = sum(1 for r in rows if r["shd_total"] == 0)
    dod_sum = sum(1 for r in rows if r["sum_err"] <=
                  DOD_SUM_THRESHOLD_BASE * true_edge_count(r.get("h_dim", 3)) / 6)
    shd_per_edge = [r["shd_total"] / true_edge_count(r.get("h_dim", 3))
                    for r in rows if r["shd_total"] is not None]
    lines += [
        "",
        f"- MCC: **{fmt(mcc, 4)}**(中央値 {mcc['median']:.4f})" if mcc else "",
        f"- B_err+M_err: **{fmt(sum_err)}**(中央値 {sum_err['median']:.3f}、"
        f"範囲 {sum_err['min']:.3f}–{sum_err['max']:.3f})" if sum_err else "",
        f"- SHD 合計: **{fmt(shd, 2)}**(中央値 {shd['median']:.1f}、"
        f"エッジ数 {edge_note} で割ると中央値 "
        f"{statistics.median(shd_per_edge):.2f})" if shd and shd_per_edge else "",
        f"- エッジ単位: 適合率 **{prec['mean']:.3f}** / 再現率 **{rec['mean']:.3f}** / "
        f"**F1 {f1['mean']:.3f} ± {f1['std']:.3f}**"
        f"(SHD=0 は全エッジ正解を要求するため、部分復元の質はこちらで見る)"
        if f1 else "",
        f"- **DoD**: MCC ≥ {DOD_MCC_THRESHOLD} が **{dod_mcc}/{len(rows)}**、"
        f"SHD/エッジ ≤ {DOD_SHD_PER_EDGE} が **{dod_shd}/{len(rows)}**"
        f"(うち SHD=0 は {shd_zero}/{len(rows)})",
        f"- 参考(旧基準を次元でスケール): 合計誤差 ≤ "
        f"{DOD_SUM_THRESHOLD_BASE * sorted(edges)[0] / 6:.2f} が {dod_sum}/{len(rows)}"
        if len(edges) == 1 else
        f"- 参考(旧基準を次元でスケール): {dod_sum}/{len(rows)}",
        "",
    ]
    return [ln for ln in lines if ln != ""] + [""]


def main():
    parser = argparse.ArgumentParser(description="マルチシード集計")
    parser.add_argument("--group", action="append", required=True,
                        help="'ラベル=glob パターン' 形式。複数指定可")
    parser.add_argument("--out", default=None, help="出力パスの接頭辞(.md / .csv を書く)")
    parser.add_argument("--title", default="マルチシード集計")
    parser.add_argument("--scale-mode", default="aligned", choices=["aligned", "raw"],
                        help="ベースライン(baselines.py 出力)で使うスケール補正の有無")
    args = parser.parse_args()

    md = [f"# {args.title}", "",
          f"指標は MCC ベース置換補正後の値(合計誤差 = B_err + M_err、SHD 閾値 0.1)。", ""]
    all_rows, empty = [], []
    for spec in args.group:
        if "=" not in spec:
            raise SystemExit(f"--group は 'ラベル=glob' 形式で指定する: {spec!r}")
        # 最初の "=" で割るので、**ラベルに "=" を含めてはいけない**
        # (含めると残りがパターン扱いになり、静かに 0 件になる)
        label, pattern = spec.split("=", 1)
        if not any(c in pattern for c in "*/"):
            raise SystemExit(
                f"--group のパターンが glob に見えない: {pattern!r}\n"
                f"  ラベルに '=' を含めていないか確認する(例: 'h_dim=3=...' は不可)")
        # 1 グループに複数の glob をカンマ区切りで渡せる(別タグで回した同一条件をまとめる用)
        run_dirs = []
        for pat in pattern.split(","):
            run_dirs.extend(glob.glob(pat.strip()))
        rows = []
        for run_dir in sorted(set(run_dirs)):
            row = load_run(run_dir, scale_mode=args.scale_mode)
            if row is None:
                print(f"[skip] 指標が読めない: {run_dir}")
                continue
            row["group"] = label
            rows.append(row)
        if not rows:
            empty.append((label, pattern))
            print(f"[warn] 該当ランなし: {label} ({pattern})")
            continue
        md += group_report(label, rows)
        all_rows += rows

    if empty:
        # 空の表を書き出して「図表は揃っている」と誤認するのを防ぐ
        raise SystemExit("[error] 該当ランが 0 件のグループがある(出力しない): "
                         + ", ".join(f"{lab} <- {pat}" for lab, pat in empty))

    report = "\n".join(md)
    print("\n" + report)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(f"{args.out}.md", "w") as f:
            f.write(report + "\n")
        fieldnames = ["group", "run", "seed", "source", "mcc", "B_err", "M_err", "sum_err",
                      "shd_B", "shd_M", "shd_total", "precision", "recall", "f1",
                      "train_mcc", "train_sum_err", "gcl_loss"]
        with open(f"{args.out}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in all_rows:
                writer.writerow({k: row.get(k) for k in fieldnames})
        print(f"[saved] {args.out}.md / {args.out}.csv")


if __name__ == "__main__":
    main()
