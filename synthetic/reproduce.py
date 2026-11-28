"""論文の全実験を 1 本で回す / 既存結果を検証する / マニフェストを出す。

`experiments.yaml` を正として、主張 → 実験条件 → 結果ディレクトリ → 図表 の対応を保つ。
Phase B クローズ(2026-08-04)の再現パッケージ。

    ../.venv/bin/python reproduce.py --list                 # 一覧と充足状況
    ../.venv/bin/python reproduce.py --verify               # 既存結果を集計して照合
    ../.venv/bin/python reproduce.py --manifest             # verify + docs/EXPERIMENTS.md 更新
    ../.venv/bin/python reproduce.py --run scale            # 不足している run だけ実行
    ../.venv/bin/python reproduce.py --run all --parallel 8 # 全実験(数日かかる)
    ../.venv/bin/python reproduce.py --assets               # 図表を作り直す
    ../.venv/bin/python reproduce.py --check-assets         # 図表の実体を点検(作り直さない)
    ../.venv/bin/python reproduce.py --export-paper         # 論文セットを paper/ へ書き出す

**既定では既存の結果があるランはスキップする**(`--force` で上書き実行)。
乱数消費順序に依存するので、seed とステップ数は experiments.yaml のまま変えないこと。

検証は `aggregate.py` の指標読み出しをそのまま使う(metrics_reeval.json があればそれ、
無ければ metrics.json)。DoD は 2026-08-04 改訂の次元正規化版
(MCC ≥ 0.9 / SHD ÷ 真のエッジ数 ≤ 0.1)。
"""

import argparse
import glob
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

import aggregate

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(ROOT, "results", "synthetic")
PY = os.path.join(ROOT, ".venv", "bin", "python")

RUNNERS = {           # runner 名 → (スクリプト, 追加の既定引数)
    "ours": ("train.py", ["--wandb-mode", "disabled"]),
    "song": ("baseline_song.py", []),
    "idol": ("baselines.py", ["--method", "linear_idol"]),
    "sae_lingam": ("baselines.py", ["--method", "sae_lingam"]),
}


def load_manifest(path=None):
    with open(path or os.path.join(HERE, "experiments.yaml")) as f:
        return yaml.safe_load(f)["experiments"]


def run_dirs_for(tag):
    """タグに対応する結果ディレクトリ(<timestamp>_<tag>_s<seed>)。"""
    return sorted(glob.glob(os.path.join(RESULTS, f"*_{tag}_s*")))


def seeds_present(tag):
    """そのタグで既に結果があるシードの集合。"""
    found = set()
    for d in run_dirs_for(tag):
        suffix = os.path.basename(d).rsplit("_s", 1)[-1]
        if suffix.isdigit():
            found.add(int(suffix))
    return found


def build_command(group, variant, seed):
    script, base = RUNNERS[group["runner"]]
    cmd = [PY, script, "--config", f"configs/{variant['config']}", "--seed", str(seed)]
    cmd += base
    if group.get("steps"):
        # train.py は --total-steps、baseline 系は --steps
        flag = "--total-steps" if group["runner"] == "ours" else "--steps"
        cmd += [flag, str(group["steps"])]
    cmd += [str(a) for a in group.get("args", [])]
    cmd += ["--tag", f"{variant['tag']}_s{seed}"]
    return cmd


def expand_script_cmds(group):
    """runner: script の cmd を matrix で展開する。"""
    cmds = []
    matrix = group.get("matrix") or {}
    if not matrix:
        return [group["cmd"]]
    keys = list(matrix)
    if len(keys) > 1:
        raise SystemExit("matrix は現状 1 キーのみ対応")
    for value in matrix[keys[0]]:
        cmds.append(group["cmd"].replace("{" + keys[0] + "}", str(value)))
    return cmds


def pending_runs(exp, force=False):
    """未実行の (group, variant, seed) を列挙する。"""
    todo = []
    for group in exp["runs"]:
        if group["runner"] == "script":
            todo += [(group, None, None)]
            continue
        for variant in group["variants"]:
            have = set() if force else seeds_present(variant["tag"])
            for seed in group["seeds"]:
                if seed not in have:
                    todo.append((group, variant, seed))
    return todo


def cmd_list(exp, force=False):
    cmds = []
    for group, variant, seed in pending_runs(exp, force):
        if group["runner"] == "script":
            cmds += [[PY] + c.split() for c in expand_script_cmds(group)]
        else:
            cmds.append(build_command(group, variant, seed))
    return cmds


def do_list(manifest):
    print(f"{'id':22s} {'実行済/必要':>12s}  主張")
    print("-" * 100)
    for exp in manifest:
        need = have = 0
        for group in exp["runs"]:
            if group["runner"] == "script":
                continue
            for variant in group["variants"]:
                need += len(group["seeds"])
                have += len(seeds_present(variant["tag"]) & set(group["seeds"]))
        mark = "OK" if have >= need and need else ("script" if not need else "不足")
        print(f"{exp['id']:22s} {have:5d}/{need:5d} {mark:>4s}  {exp['claim'][:60]}")


def group_stats(tags, seeds):
    """タグ群の結果を集計する(aggregate.py の読み出しをそのまま使う)。"""
    rows = []
    for tag in tags:
        for d in run_dirs_for(tag):
            r = aggregate.load_run(d)
            if r and (r["seed"] is None or r["seed"] in seeds):
                rows.append(r)
    if not rows:
        return None
    mcc = [r["mcc"] for r in rows]
    shd = [r["shd_total"] for r in rows if r["shd_total"] is not None]
    edges = [aggregate.true_edge_count(r.get("h_dim", 3)) for r in rows]
    ok_mcc = sum(1 for r in rows if r["mcc"] >= aggregate.DOD_MCC_THRESHOLD)
    ok_shd = sum(1 for r, e in zip(rows, edges)
                 if r["shd_total"] is not None
                 and r["shd_total"] / e <= aggregate.DOD_SHD_PER_EDGE)
    return {
        "n": len(rows),
        "mcc_mean": statistics.fmean(mcc),
        "mcc_std": statistics.stdev(mcc) if len(mcc) > 1 else 0.0,
        "sum_err": statistics.fmean([r["sum_err"] for r in rows]),
        "shd_median": statistics.median(shd) if shd else None,
        "shd_zero": sum(1 for v in shd if v == 0),
        "dod_mcc": ok_mcc, "dod_shd": ok_shd,
    }


def do_verify(manifest, write_manifest=False):
    lines = ["# 実験マニフェスト(主張 → 実験 → 結果)", "",
             "`synthetic/experiments.yaml` を `reproduce.py --manifest` で検証して生成。",
             "指標は MCC ベース置換補正後(`metrics_reeval.json` があればそれ)。",
             "DoD は次元正規化版(MCC ≥ 0.9 / SHD ÷ 真のエッジ数 ≤ 0.1)。", ""]
    all_ok = True
    for exp in manifest:
        print(f"\n== {exp['id']}: {exp['claim'][:70]}")
        lines += [f"## {exp['id']}", "", f"**主張**: {exp['claim']}", "",
                  f"一次記録: {exp['source']}", ""]
        rows_md = ["| 条件 | config | seeds | n | MCC | B+M | SHD 中央値 | SHD=0 | DoD(MCC / SHD) |",
                   "|---|---|---|---|---|---|---|---|---|"]
        has_runs = False
        for group in exp["runs"]:
            if group["runner"] == "script":
                for c in expand_script_cmds(group):
                    outs = group.get("outputs") or []
                    state = "出力あり" if all(
                        os.path.exists(os.path.join(HERE, o)) for o in outs) and outs else \
                        ("出力未確認" if not outs else "出力なし")
                    print(f"   [script] {c}  -> {state}")
                    lines.append(f"- スクリプト: `{c}` — {state}")
                continue
            for variant in group["variants"]:
                has_runs = True
                seeds = set(group["seeds"])
                st = group_stats([variant["tag"]], seeds)
                if st is None:
                    all_ok = False
                    print(f"   [missing] {variant['tag']}")
                    rows_md.append(f"| {group['label']} | `{variant['config']}` | "
                                   f"{min(seeds)}–{max(seeds)} | **0** | — | — | — | — | 結果なし |")
                    continue
                if st["n"] != len(seeds):
                    all_ok = False
                shd_med = "—" if st["shd_median"] is None else f"{st['shd_median']:.1f}"
                print(f"   {variant['tag']:20s} n={st['n']:2d} MCC={st['mcc_mean']:.4f} "
                      f"DoD {st['dod_mcc']}/{st['n']} · {st['dod_shd']}/{st['n']}")
                rows_md.append(
                    f"| {group['label']} | `{variant['config']}` | {min(seeds)}–{max(seeds)} | "
                    f"{st['n']} | {st['mcc_mean']:.4f} ± {st['mcc_std']:.4f} | "
                    f"{st['sum_err']:.3f} | {shd_med} | {st['shd_zero']}/{st['n']} | "
                    f"{st['dod_mcc']}/{st['n']} · {st['dod_shd']}/{st['n']} |")
        if has_runs:
            lines += rows_md + [""]
        for asset in exp.get("assets", []):
            lines.append(f"- 図表: {asset['name']} — `{asset['cmd']}`")
        lines.append("")

    if write_manifest:
        path = os.path.join(ROOT, "docs", "EXPERIMENTS.md")
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n[saved] {path}")
    return all_ok


def do_run(manifest, target, parallel, force, dry_run):
    exps = manifest if target == "all" else [e for e in manifest if e["id"] == target]
    if not exps:
        raise SystemExit(f"id が見つからない: {target}")
    cmds = []
    for exp in exps:
        cmds += cmd_list(exp, force)
    if not cmds:
        print("実行するものはない(すべて結果あり)。--force で回し直せる")
        return
    print(f"{len(cmds)} 本を実行(並列 {parallel})")
    if dry_run:
        for c in cmds:
            print("  " + " ".join(c))
        return

    env = dict(os.environ, OMP_NUM_THREADS="1")   # 並列時にスレッドを取り合わない

    def run_one(cmd):
        p = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
        name = cmd[cmd.index("--tag") + 1] if "--tag" in cmd else cmd[1]
        print(f"[{'done' if p.returncode == 0 else 'FAIL'}] {name}")
        if p.returncode != 0:
            print((p.stderr or "").strip().splitlines()[-1:])
        return p.returncode

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        codes = list(ex.map(run_one, cmds))
    bad = sum(1 for c in codes if c != 0)
    print(f"完了: {len(codes) - bad} 成功 / {bad} 失敗")


def export_paper(manifest, dest=None):
    """論文に載せる図表だけを `paper/` へ安定した名前で書き出す。

    生成の正は `results/` のままにして、ここへは**コピー**する。理由は 2 つ:
    - `results/` はタイムスタンプ付きのラン名が混ざる。論文では
      `fig2_compare_ours_song.png` のような安定名でないと参照が壊れる。
    - `results/` は .gitignore(実験結果は巨大)だが、論文に載せる図表は
      版管理して差分を追いたい。

    対象は experiments.yaml の各 asset に `paper: <名前>` を書いたもの。
    拡張子は元のまま(png/pdf は paper/figures/、md は paper/tables/)。
    """
    import shutil
    dest = dest or os.path.join(ROOT, "paper")
    figs, tabs = os.path.join(dest, "figures"), os.path.join(dest, "tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)

    rows, missing = [], []
    for exp in manifest:
        for asset in exp.get("assets", []):
            name = asset.get("paper")
            if not name:
                continue
            for src_rel in asset.get("outputs") or []:
                src = os.path.join(HERE, src_rel)
                ext = os.path.splitext(src)[1]
                dst_dir = tabs if ext == ".md" else figs
                dst = os.path.join(dst_dir, f"{name}{ext}")
                if not os.path.exists(src):
                    missing.append(src_rel)
                    continue
                shutil.copy2(src, dst)
                rows.append((name + ext, exp["id"], asset["name"], src_rel, asset["cmd"]))

    rows.sort()
    lines = ["# 論文に載せる図表", "",
             "`synthetic/reproduce.py --export-paper` が `results/` からコピーして生成する。",
             "**このフォルダを直接編集しない**(次回の書き出しで上書きされる)。",
             "図表そのものを直すときは生成コマンド側を直し、`--assets` → `--export-paper` の順で回す。", "",
             "| ファイル | 実験 | 内容 | 生成元 |", "|---|---|---|---|"]
    for fname, exp_id, name, src, cmd in rows:
        lines.append(f"| `{fname}` | {exp_id} | {name} | `{os.path.normpath(src)}` |")
    lines += ["", "## 生成コマンド", ""]
    seen = set()
    for fname, exp_id, name, src, cmd in rows:
        if cmd in seen:
            continue
        seen.add(cmd)
        lines.append(f"- `{fname}`: `{cmd}`")
    with open(os.path.join(dest, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[export] {len(rows)} ファイルを {os.path.relpath(dest, ROOT)}/ へ")
    for fname, exp_id, name, src, cmd in rows:
        print(f"  {fname:34s} <- {os.path.basename(src)}")
    if missing:
        print(f"[warn] 元ファイルが無い(--assets で作ってから再実行): {missing}")
    return not missing


def check_assets(manifest):
    """図表の実体を点検する。存在・サイズ・更新時刻を出し、欠落や空を落とす。

    `--assets` が成功しても中身が空、という事故があったので実体を見る
    (集計表は 5 行以下、画像は 5 KB 未満なら「空に近い」とみなす)。
    """
    import datetime
    print(f"{'#':>2}  {'状態':<6} {'サイズ':>9}  {'更新':<16} 図表 / 出力先")
    print("-" * 108)
    ng = 0
    n = 0
    for exp in manifest:
        for asset in exp.get("assets", []):
            n += 1
            outs = asset.get("outputs") or []
            if not outs:
                print(f"{n:>2}  {'—':<6} {'':>9}  {'':<16} {asset['name']}(標準出力のみ)")
                continue
            for o in outs:
                path = os.path.join(HERE, o)
                if not os.path.exists(path):
                    state, size, mtime = "欠落", 0, "—"
                    ng += 1
                else:
                    size = os.path.getsize(path)
                    mtime = datetime.datetime.fromtimestamp(
                        os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M")
                    if path.endswith(".md"):
                        with open(path) as f:
                            lines = sum(1 for _ in f)
                        thin = lines <= 5
                    else:
                        thin = size < 5000
                    state = "空に近い" if thin else "OK"
                    if thin:
                        ng += 1
                print(f"{n:>2}  {state:<6} {size:>9,}  {mtime:<16} "
                      f"{asset['name'][:28]} / {os.path.relpath(path, ROOT)}")
    print("-" * 108)
    print(f"図表 {n} 点、問題 {ng} 件" + ("" if ng == 0 else " ← --assets で作り直すこと"))
    return ng == 0


def do_assets(manifest):
    for exp in manifest:
        for asset in exp.get("assets", []):
            print(f"\n== {exp['id']}: {asset['name']}")
            p = subprocess.run(f"{PY} {asset['cmd']}", cwd=HERE, shell=True)
            if p.returncode != 0:
                print(f"[FAIL] {asset['cmd']}")


def main():
    ap = argparse.ArgumentParser(description="論文実験の再現パッケージ")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--manifest", action="store_true", help="verify して results/manifest.md を書く")
    ap.add_argument("--run", default=None, help="実験 id または all")
    ap.add_argument("--assets", action="store_true", help="図表を作り直す")
    ap.add_argument("--check-assets", action="store_true",
                    help="図表の実体(存在・サイズ・更新時刻)を点検する")
    ap.add_argument("--export-paper", action="store_true",
                    help="論文に載せる図表を paper/ へ安定した名前でコピーする")
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="結果があっても回し直す")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--file", default=None)
    args = ap.parse_args()

    manifest = load_manifest(args.file)
    if args.list:
        do_list(manifest)
    if args.verify or args.manifest:
        ok = do_verify(manifest, write_manifest=args.manifest)
        if not ok:
            print("\n[注意] seed 数が足りない条件がある(上の missing / n を確認)")
    if args.run:
        do_run(manifest, args.run, args.parallel, args.force, args.dry_run)
    if args.assets:
        do_assets(manifest)
        check_assets(manifest)
    elif args.check_assets:
        check_assets(manifest)
    if args.export_paper:
        export_paper(manifest)
    if not any([args.list, args.verify, args.manifest, args.run,
                args.assets, args.check_assets, args.export_paper]):
        ap.print_help()


if __name__ == "__main__":
    main()
