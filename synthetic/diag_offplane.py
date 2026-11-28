"""診断: エンコーダが出す z のうち、有効潜在部分空間 range(U) の外にある成分の割合。

背景:
    定式化 §2.1 は z_t = U h_t、すなわち **z は U が張る m 次元平面の上にしか乗らない**
    と仮定している。一方エンコーダは z を TopK で疎化するので、z が動くのは
    「どの k 個が発火するかで切り替わる座標部分空間の寄せ集め」であり、固定平面 range(U)
    とは別の幾何になる。この非整合が次元とともに悪化しているのではないか、というのが仮説。

    model.z_to_h は h = z U(列ベクトル規約では h = U^T z)なので、range(U) への射影は
    z U U^T。残差 z - z U U^T が「平面の外に捨てられている成分」にあたる。

指標:
    offplane = ||z - z U U^T||_F / ||z||_F     (0 なら仮定を厳密に満たす)

判定:
    h_dim とともに offplane が増える → 高次元での h 推定失敗は**幾何の非整合**が原因
    h_dim によらず一定       → 非整合は主因ではない。エンコーダ容量など別の要因

使い方:
    ../.venv/bin/python diag_offplane.py '../results/synthetic/*ours_mlp03_s*' \
        '../results/synthetic/*ours_h5nl28_s*' '../results/synthetic/*ours_h8nl28_s*'
"""

import argparse
import glob
import os

import numpy as np
import torch

from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_synthetic_data
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE


def measure(run_dir, device, eval_seed=12345):
    ckpt = torch.load(os.path.join(run_dir, "model.pt"), map_location=device,
                      weights_only=False)
    cfg = GCLSAEConfig.from_dict(ckpt["config"])
    B, M, A, U, dmu, dsc, A2 = rebuild_ground_truth(cfg)
    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form, gcl_neg_resample=cfg.gcl_neg_resample,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    np.random.seed(eval_seed)
    batch = generate_synthetic_data(
        B=B, M=M, A=A, U=U, num_samples=2048, noise_type=cfg.noise_type,
        noise_scale=cfg.noise_scale, length=cfg.length, num_domains=cfg.num_domains,
        nonlinear_scale=cfg.nonlinear_scale, domain_mu_range=cfg.domain_mu_range,
        domain_mu=dmu, domain_scale=dsc, h0_scale=cfg.h0_scale,
        mixing_mode=cfg.mixing_mode, A2=A2, mlp_slope=cfg.mlp_slope)
    X = torch.tensor(batch["X"][:, -2:, :], dtype=torch.float32, device=device)

    with torch.no_grad():
        Uz = model.U                                   # (z_dim, h_dim)、列が正規直交
        z = torch.stack([model.encode_z(X[:, t, :]) for t in range(X.shape[1])], dim=1)
        z_flat = z.reshape(-1, cfg.z_dim)              # (n, z_dim)
        proj = z_flat @ Uz @ Uz.T                      # range(U) への射影
        resid = z_flat - proj
        offplane = float(torch.linalg.norm(resid) / torch.linalg.norm(z_flat))
    return {"run": os.path.basename(run_dir), "h_dim": cfg.h_dim, "z_dim": cfg.z_dim,
            "topk": cfg.topk, "offplane": offplane}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("patterns", nargs="+")
    args = p.parse_args()

    print("| 条件 | h_dim | z_dim | topk | 平面外成分の割合(平均 ± 標準偏差) | n |")
    print("|---|---|---|---|---|---|")
    for pat in args.patterns:
        rows = [measure(d, "cpu") for d in sorted(glob.glob(pat)) if os.path.exists(
            os.path.join(d, "model.pt"))]
        if not rows:
            print(f"| {pat} | — | — | — | 該当なし | 0 |")
            continue
        v = np.array([r["offplane"] for r in rows])
        r0 = rows[0]
        label = r0["run"].split("_s")[0].split("_", 2)[-1]
        print(f"| {label} | {r0['h_dim']} | {r0['z_dim']} | {r0['topk']} | "
              f"**{v.mean():.4f} ± {v.std(ddof=1):.4f}** | {len(rows)} |")


if __name__ == "__main__":
    main()
