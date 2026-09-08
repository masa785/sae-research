"""スケール実験の失敗原因の切り分け(診断): 真の h を与えて因果側だけを学習する。

背景:
    非線形度を揃えた過完備度スイープ(2026-09-06)で、h_dim=8 は比を 1 まで下げても
    構造の完全復元が 0/10 だった。一方 MCC は 0.9694 と高い。失敗が
    (a) エンコーダ側(h を正しく作れていない)なのか
    (b) 因果側の目的関数・最適化(M, B を選べていない)なのか
    が切り分けられていない。

方法:
    エンコーダ・デコーダを完全に外し、**データ生成器が出した真の h をそのまま与えて**
    M, B と GCL スコアラーだけを学習する。損失は本手法から再構成項と z スパース項を
    除いたもの:

        L = alpha * |eps|_1 + beta * (|M|_1 + |B|_1) + delta * L_GCL + eta * L_DAG
        eps = (I - M) h_t - B h_{t-1}

    真の h を使うので置換・スケールの不定性がなく、推定した M, B は真値と直接比較できる
    (MCC による整列が不要)。

判定:
    - h_dim=8 でもオラクル h なら復元できる → 因果側は健全。**失敗はエンコーダ側**
    - h_dim=8 ではオラクル h でも復元できない → **因果側の目的関数か最適化**が原因

使い方:
    ../.venv/bin/python diag_oracle_h_scale.py --configs pmd_mlp03.yaml,pmd_h5_nl28.yaml,pmd_h8_nl28.yaml \
        --seeds 44,45,46,47,48 --steps 20000 --out ../results/synthetic/diag_oracle_h
"""

import argparse
import json
import os

import numpy as np
import torch

from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_synthetic_data
from gcl_sae.losses import notears_acyclicity_penalty
from gcl_sae.metrics import compute_shd
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE
from utils import set_seed


def run_one(cfg_path, seed, steps, device):
    cfg = GCLSAEConfig.from_yaml(f"configs/{cfg_path}")
    cfg.seed = seed
    set_seed(seed)
    B_true, M_true, A, U, dmu, dsc, A2 = rebuild_ground_truth(cfg)

    # M, B, GCL スコアラーだけを持つモデル。エンコーダ/デコーダは使わない。
    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form, gcl_neg_resample=cfg.gcl_neg_resample,
    ).to(device)
    params = [model.M, model.B, *model.gcl_parameters()]
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.wd)

    c = cfg.target_coeffs
    a_kl, b_sp = c.get("kl_div", 0.1), c.get("M_sparsity", 1e-3)
    d_gcl, e_dag = c.get("gcl", 0.5), c.get("notears", 1.0)

    for step in range(steps):
        batch = generate_synthetic_data(
            B=B_true, M=M_true, A=A, U=U, num_samples=cfg.batch_size,
            noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
            num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
            domain_mu_range=cfg.domain_mu_range, domain_mu=dmu, domain_scale=dsc,
            h0_scale=cfg.h0_scale, mixing_mode=cfg.mixing_mode, A2=A2,
            mlp_slope=cfg.mlp_slope)
        # **真の h をそのまま使う**(エンコーダを通さない)
        H = torch.tensor(batch["H"][:, -2:, :], dtype=torch.float32, device=device)
        u = torch.tensor(batch["u"], dtype=torch.long, device=device)

        eps = model.estimate_prior(H)
        M_cur = model.get_M()
        loss = (a_kl * eps.abs().mean()
                + b_sp * (M_cur.abs().sum() + model.B.abs().sum())
                + d_gcl * model.gcl_loss(eps, u)
                + e_dag * notears_acyclicity_penalty(M_cur))
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        M_est = model.get_M().cpu().numpy()
        B_est = model.B.cpu().numpy()
    shd = compute_shd(B_est, M_est, B_true, M_true)
    return {
        "config": cfg_path, "seed": seed, "h_dim": cfg.h_dim, "steps": steps,
        "B_err": float(np.abs(np.abs(B_est) - np.abs(B_true)).sum()),
        "M_err": float(np.abs(np.abs(M_est) - np.abs(M_true)).sum()),
        "shd_total": shd["shd_total"], "shd_B": shd["shd_B"], "shd_M": shd["shd_M"],
        "true_edges": 2 * cfg.h_dim, "final_loss": float(loss.item()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", required=True)
    p.add_argument("--seeds", default="44,45,46,47,48")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = "cpu"
    rows = []
    for cfg_path in args.configs.split(","):
        for seed in [int(s) for s in args.seeds.split(",")]:
            r = run_one(cfg_path.strip(), seed, args.steps, device)
            rows.append(r)
            print(f"[{r['config']} s{r['seed']}] h_dim={r['h_dim']} "
                  f"SHD={r['shd_total']}/{r['true_edges']} "
                  f"(B {r['shd_B']} / M {r['shd_M']}) B+M err={r['B_err']+r['M_err']:.3f}",
                  flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print("\n=== まとめ ===")
    for cfg_path in args.configs.split(","):
        sel = [r for r in rows if r["config"] == cfg_path.strip()]
        shd = np.array([r["shd_total"] for r in sel], float)
        err = np.array([r["B_err"] + r["M_err"] for r in sel])
        h = sel[0]["h_dim"]
        print(f"h_dim={h} ({cfg_path.strip()}): SHD 中央値 {np.median(shd):.1f} / "
              f"エッジ {2*h} | SHD=0 {int((shd == 0).sum())}/{len(sel)} | "
              f"B+M err {err.mean():.3f}")
    print(f"[saved] {args.out}.json")


if __name__ == "__main__":
    main()
