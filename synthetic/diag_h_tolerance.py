"""診断: 表現 h の劣化に対して構造復元がどこまで耐えるか。

背景:
    `diag_oracle_h_scale.py` で、真の h を与えれば h_dim=8 でも構造を完全復元できることが
    分かった。一方で本学習の h_dim=8 は MCC 0.9694 と高いのに構造復元は 0/10。
    つまり「MCC 0.97 の h では構造復元に足りない」ことになるが、**どの程度の h が必要か**
    が分かっていない。

方法:
    真の h に強さ lam の摂動を加え、(a) 摂動後の h の MCC と (b) その h で学習した
    M, B の SHD を同時に測る。これで「h の MCC → 構造復元の成否」の対応が引ける。

    摂動は 2 種類。
      - `mix`  : h' = h + lam * (R h)、R は対角ゼロのランダム行列。**成分間の漏れ**を模す。
                 エンコーダの誤りは座標系の混ざりとして出るので、こちらが現実的。
      - `noise`: h' = h + lam * std(h) * N(0,1)。成分ごとの独立な加法ノイズ。

    因果側の学習は diag_oracle_h_scale.py と同一(再構成項と z スパース項を持たない)。

使い方:
    ../.venv/bin/python diag_h_tolerance.py --config pmd_h8_nl28.yaml \
        --lams 0,0.02,0.05,0.1,0.2,0.4 --seeds 44,45,46 --steps 10000 \
        --out ../results/synthetic/diag_h_tolerance_h8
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
from utils import compute_mcc, set_seed


def perturb(H, lam, mode, R):
    """H: (n, 2, m)。lam=0 で恒等。"""
    if lam == 0.0:
        return H
    if mode == "mix":
        return H + lam * (H @ R.T)
    if mode == "noise":
        return H + lam * H.std() * np.random.randn(*H.shape).astype(np.float32)
    raise ValueError(mode)


def run_one(cfg_path, seed, lam, mode, steps, device):
    cfg = GCLSAEConfig.from_yaml(f"configs/{cfg_path}")
    cfg.seed = seed
    set_seed(seed)
    B_true, M_true, A, U, dmu, dsc, A2 = rebuild_ground_truth(cfg)
    m = cfg.h_dim

    # 摂動行列は seed/lam に依らず条件内で固定(lam だけを効かせるため)
    rng = np.random.RandomState(1000 + seed)
    R = rng.randn(m, m).astype(np.float32)
    np.fill_diagonal(R, 0.0)
    R /= np.linalg.norm(R, ord=2)

    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=m, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form, gcl_neg_resample=cfg.gcl_neg_resample,
    ).to(device)
    opt = torch.optim.Adam([model.M, model.B, *model.gcl_parameters()],
                           lr=cfg.lr, weight_decay=cfg.wd)
    c = cfg.target_coeffs
    a_kl, b_sp = c.get("kl_div", 0.1), c.get("M_sparsity", 1e-3)
    d_gcl, e_dag = c.get("gcl", 0.5), c.get("notears", 1.0)

    mcc_acc = []
    for step in range(steps):
        batch = generate_synthetic_data(
            B=B_true, M=M_true, A=A, U=U, num_samples=cfg.batch_size,
            noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
            num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
            domain_mu_range=cfg.domain_mu_range, domain_mu=dmu, domain_scale=dsc,
            h0_scale=cfg.h0_scale, mixing_mode=cfg.mixing_mode, A2=A2,
            mlp_slope=cfg.mlp_slope)
        H_true = batch["H"][:, -2:, :]
        H_pert = perturb(H_true, lam, mode, R)
        if step < 20:   # 摂動後 h の MCC(真の h に対する)を先頭数バッチで測る
            a = H_true.reshape(-1, m).T
            b = H_pert.reshape(-1, m).T
            mcc_acc.append(float(compute_mcc(a, b)))

        H = torch.tensor(H_pert, dtype=torch.float32, device=device)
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
        M_est, B_est = model.get_M().cpu().numpy(), model.B.cpu().numpy()
    shd = compute_shd(B_est, M_est, B_true, M_true)
    return {"config": cfg_path, "seed": seed, "lam": lam, "mode": mode, "h_dim": m,
            "mcc_h": float(np.mean(mcc_acc)), "shd_total": shd["shd_total"],
            "true_edges": 2 * m,
            "err": float(np.abs(np.abs(B_est) - np.abs(B_true)).sum()
                         + np.abs(np.abs(M_est) - np.abs(M_true)).sum())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--lams", default="0,0.02,0.05,0.1,0.2,0.4")
    p.add_argument("--mode", default="mix", choices=["mix", "noise"])
    p.add_argument("--seeds", default="44,45,46")
    p.add_argument("--steps", type=int, default=10000)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    rows = []
    for lam in [float(x) for x in args.lams.split(",")]:
        for seed in [int(s) for s in args.seeds.split(",")]:
            r = run_one(args.config, seed, lam, args.mode, args.steps, "cpu")
            rows.append(r)
            print(f"[lam={lam:<5} s{seed}] h の MCC={r['mcc_h']:.4f} "
                  f"SHD={r['shd_total']}/{r['true_edges']}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(rows, open(args.out + ".json", "w"), ensure_ascii=False, indent=2)

    print("\n=== まとめ(h の MCC → 構造復元)===")
    print("| lam | h の MCC | SHD 中央値 | SHD=0 |")
    print("|---|---|---|---|")
    for lam in [float(x) for x in args.lams.split(",")]:
        sel = [r for r in rows if r["lam"] == lam]
        shd = np.array([r["shd_total"] for r in sel], float)
        mcc = np.mean([r["mcc_h"] for r in sel])
        print(f"| {lam} | {mcc:.4f} | {np.median(shd):.1f} | "
              f"{int((shd == 0).sum())}/{len(sel)} |")
    print(f"[saved] {args.out}.json")


if __name__ == "__main__":
    main()
