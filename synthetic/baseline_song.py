"""先行研究(Song et al., arXiv:2509.23323)の公式実装を本リポジトリのデータで動かす。

**これが本研究が拡張しようとしている手法**。`baselines.py` の `linear_idol`
(`examples/linear_idol_model.py`)も Song 自身の手法だが、こちらは**実データ(LLM 活性化)用の
コード**で、本ファイルが使う `reference/complete_3_song.py` は**合成データ用のコード**。
用途が違うので混同しないこと(2026-10-16 に「別論文の IDOL」という旧記述を訂正済み)。

比較の公平性のために守っていること:
- モデルと損失は `reference/complete_3_song.py` の `LinearTempInstICA` を **verbatim** で使う。
  同ファイルはトップレベルに学習ループを持つ(`# %%` セル形式)ため、import せず
  AST からクラス定義だけを取り出して実行する。
- 損失・最適化も原実装どおり:
    loss = MSE(x_hat, x) + 1.0 * mean|eps| + 1e-3 * sum|M| + 1e-8 * sum|B|
    Adam(lr=8e-3, weight_decay=6e-4), batch 1024, 50k steps, M は tril(diagonal=-1)
- **データは `gcl_sae/data.py` の生成器を使う**。原実装の逐次形
  (z_t[i] = z_hist[i] + w_inst*z_t[i-1] + eps[i])と本リポジトリの閉形式
  ((I-M)^{-1} を掛ける形)は数学的に同一で、こうすることで本手法と
  **完全に同一のデータ**を両手法に見せられる(非線形観測・ドメイン変調も同じ経路で入る)。

本手法との条件の違い(2026-10-21 に確認。比較結果を書くときは明記すること):
- M の順序: Song 側は `M_mask="tril"`(添字順で因果順序を固定)、本手法は `off_diag`(順序を探索)。
  Song 側に有利。
- B の L1 係数: Song 側は原実装の 1e-8、本手法は 1e-3。`--b-sparsity 1e-3` で揃えて確認できる。
- 次元: Song 側は `z_dim = h_dim`(正方、U も TopK も無し)、本手法は過完備(`z_dim` > `h_dim`)+ TopK。
- 報告値は `raw`(置換のみ補正)と `aligned`(置換+スケール補正)の 2 通り。`aligned` は Song 側に
  有利なので、本手法の `raw` と並べるときは混ぜない。
- データ・MCC・B_err/M_err・SHD(`cfg.shd_threshold`)の定義は本手法と共通。

使い方:
    ../.venv/bin/python baseline_song.py --config configs/repro_song.yaml --seed 44
    ../.venv/bin/python baseline_song.py --config configs/pmd_nl20.yaml --seed 44 --steps 50000
"""

import argparse
import ast
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from baselines import align_and_score, make_batch
from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from utils import create_matrix_figure

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "reference", "complete_3_song.py")

# 原実装のハイパーパラメータ(reference/complete_3_song.py の該当行と一対一)
SONG_LR = 8e-3
SONG_WD = 6e-4
SONG_KL_COEFF = 1.0
SONG_M_SPARSITY = 1e-3
SONG_B_SPARSITY = 1e-8
SONG_M_MASK = "tril"


def load_song_model_class(path=REFERENCE):
    """参照実装から LinearTempInstICA のクラス定義だけを取り出す。

    ファイル全体を実行すると学習ループと wandb.init が走ってしまうので、
    AST でクラス定義ノードだけを抜き出して compile/exec する。
    クラス本体が参照するのは torch / nn のみ。
    """
    with open(path) as f:
        source = f.read()
    tree = ast.parse(source, filename=path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "LinearTempInstICA":
            module = ast.Module(body=[node], type_ignores=[])
            namespace = {"torch": torch, "nn": nn, "F": F}
            exec(compile(ast.fix_missing_locations(module), path, "exec"), namespace)
            return namespace["LinearTempInstICA"]
    raise RuntimeError(f"{path} に LinearTempInstICA が見つからない")


def run_song(cfg, gt, device, steps, b_sparsity_coeff=SONG_B_SPARSITY):
    """原実装のモデル・損失で学習する。データだけ本リポジトリの生成器を使う。"""
    B, M, A, U, domain_mu, domain_scale, A2 = gt
    LinearTempInstICA = load_song_model_class()
    # 原実装の z_dim は潜在次元そのもの(過完備でない)。本リポジトリの h_dim に対応する。
    model = LinearTempInstICA(x_dim=cfg.x_dim, z_dim=cfg.h_dim, M_mask=SONG_M_MASK).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=SONG_LR, weight_decay=SONG_WD)

    history = []
    for step in tqdm(range(steps), desc="song"):
        X_np, _, _ = make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2)
        X = torch.tensor(X_np, dtype=torch.float32).to(device)
        outputs = model(X)
        kl_div = torch.abs(outputs["eps_hat"]).mean()
        recon_loss = F.mse_loss(outputs["x_hat"], X)
        B_sparsity = torch.abs(model.B).sum()
        M_sparsity = torch.abs(model.get_M()).sum()
        loss = (recon_loss + kl_div * SONG_KL_COEFF
                + M_sparsity * SONG_M_SPARSITY + B_sparsity * b_sparsity_coeff)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % (cfg.log_interval * 10) == 0:
            history.append({"step": step, "loss": float(loss.item()),
                            "recon_loss": float(recon_loss.item()),
                            "kl_div": float(kl_div.item())})

    model.eval()
    with torch.no_grad():
        X_np, H_np, _ = make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2)
        X = torch.tensor(X_np, dtype=torch.float32).to(device)
        out = model(X)
        H_hat = out["z_hat"].cpu().numpy()
        B_est = model.B.detach().cpu().numpy()
        M_est = model.get_M().detach().cpu().numpy()
    return H_np, H_hat, B_est, M_est, history


def main():
    parser = argparse.ArgumentParser(description="先行研究(Song et al.)の公式実装を回す")
    parser.add_argument("--config", default="configs/repro_song.yaml",
                        help="データ生成の設定。モデル側の設定(M_mask 等)は原実装の値を使うため無視される")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--b-sparsity", type=float, default=None,
                        help="B の L1 係数を上書きする(公平性チェック用)。"
                             "既定は公式実装の 1e-8 だが、本手法は 1e-3 を使うので、"
                             "構造復元の差がハイパラ由来でないことを確かめるのに使う。")
    parser.add_argument("--tag", default=None)
    parser.add_argument("--results-root", default=None)
    args = parser.parse_args()

    cfg = GCLSAEConfig.from_yaml(args.config)
    cfg.seed = args.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_root = args.results_root or os.path.join(repo_root, "results", "synthetic")
    tag = args.tag or f"baseline_song_s{cfg.seed}"
    out_dir = os.path.join(results_root, f"{datetime.now():%Y%m%d_%H%M%S}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[results] {out_dir}")

    gt = rebuild_ground_truth(cfg)     # 本手法と完全に同一の真値・ドメインパラメータ
    B_true, M_true = gt[0], gt[1]
    torch.manual_seed(cfg.seed)

    b_sp = args.b_sparsity if args.b_sparsity is not None else SONG_B_SPARSITY
    H_np, H_hat, B_est, M_est, history = run_song(cfg, gt, device, args.steps, b_sp)
    scores = align_and_score(H_np, H_hat, B_est, M_est, B_true, M_true, cfg.shd_threshold)
    scores.update({"method": "song", "seed": cfg.seed, "steps": args.steps,
                   "lr": SONG_LR, "wd": SONG_WD, "config": args.config,
                   "coeffs": {"kl_div": SONG_KL_COEFF, "M_sparsity": SONG_M_SPARSITY,
                              "B_sparsity": b_sp, "M_mask": SONG_M_MASK}})

    print("\n" + "=" * 60)
    print(f"song(seed={cfg.seed})  MCC={scores['mcc']:.4f}")
    for name in ["raw", "aligned"]:
        s = scores[name]
        print(f"  [{name:7s}] B_err={s['B_err']:.3f} M_err={s['M_err']:.3f} "
              f"sum={s['sum_err']:.3f} SHD={s['shd_total']} (B {s['shd_B']} / M {s['shd_M']})")
    print("=" * 60)

    cfg.save_yaml(os.path.join(out_dir, "config.yaml"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, "history.jsonl"), "w") as f:
        for row in history:
            f.write(json.dumps(row) + "\n")
    for name, mat in [("B_matrix_aligned", np.array(scores["aligned"]["B_est"])),
                      ("M_matrix_aligned", np.array(scores["aligned"]["M_est"]))]:
        fig = create_matrix_figure(mat, title=f"{name} (song)", vmin=0, vmax=1)
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
    print(f"[saved] {out_dir}")


if __name__ == "__main__":
    main()
