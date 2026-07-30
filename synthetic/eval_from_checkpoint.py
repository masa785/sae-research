"""学習済みチェックポイントから後処理・評価だけを再実行する。

用途: 指標を後から追加したとき(例: SHD の導入 2026-07-26)に、過去のランを
学習し直さずに揃える。`results/synthetic/<run>/model.pt` と `config.yaml` があれば動く。

使い方:
    ../.venv/bin/python eval_from_checkpoint.py ../results/synthetic/2026*_sp1e3_100k_s4*
    ../.venv/bin/python eval_from_checkpoint.py <run_dir> --overwrite-metrics

出力は各ランの `metrics_reeval.json`(既定。元の metrics.json は壊さない)。
`--overwrite-metrics` を付けると metrics.json の "postprocess" も差し替える。

**注意**: ドメインパラメータ (domain_mu/domain_scale) は model.pt に保存されていないため、
train.py と同じ乱数消費順序 (set_seed -> A -> U -> domain params) を再現して復元する。
復元した A/U が保存値と一致するかを検証し、食い違えばエラーで止める(この検証が通れば
domain params も同一系列から出ているので一致している)。
評価用バッチは毎回 np.random から引くため、MCC 等は元の値と厳密一致はしない(±0.001 程度)。
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
from scipy.stats import special_ortho_group

from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_orthonormal_U, make_domain_params, make_true_matrices
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE
from gcl_sae.postprocess import run_lingam_postprocess
from utils import set_seed


def rebuild_ground_truth(cfg):
    """train.py と同一の乱数消費順序で真値・ドメインパラメータを再生成する。"""
    set_seed(cfg.seed)
    B, M = make_true_matrices(cfg.true_matrix_variant, w_inst=cfg.w_inst, h_dim=cfg.h_dim)
    A = special_ortho_group.rvs(cfg.x_dim).astype(np.float32)[:, :cfg.h_dim]
    # mlp 混合の第2層。train.py と同じ位置(A の直後・U の前)で引くこと。
    # tanh モードでは乱数を消費しないので既存ランと完全に一致する。
    A2 = (special_ortho_group.rvs(cfg.x_dim).astype(np.float32)
          if cfg.mixing_mode == "mlp" else None)
    U = generate_orthonormal_U(cfg.z_dim, cfg.h_dim)
    domain_mu, domain_scale = make_domain_params(
        cfg.domain_param_mode, cfg.num_domains, cfg.h_dim,
        mu_range=cfg.domain_mu_range,
        scale_low=cfg.domain_scale_low, scale_high=cfg.domain_scale_high,
    )
    return B, M, A, U, domain_mu, domain_scale, A2


def evaluate_run(run_dir, device, wandb_mode="disabled", eval_seed=12345,
                 overwrite_metrics=False, save_figures=False):
    ckpt_path = os.path.join(run_dir, "model.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = GCLSAEConfig.from_dict(ckpt["config"])

    B, M, A, U, domain_mu, domain_scale, A2 = rebuild_ground_truth(cfg)
    for name, regenerated, saved in [("A", A, ckpt["A_true"]), ("U", U, ckpt["U_true"]),
                                     ("B", B, ckpt["B_true"]), ("M", M, ckpt["M_true"])]:
        if not np.allclose(regenerated, saved, atol=1e-6):
            raise RuntimeError(
                f"{run_dir}: {name} の再生成値が保存値と一致しない。乱数消費順序が変わっている "
                f"可能性があるため中断する(ドメインパラメータも信用できない)。")

    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form, gcl_neg_resample=cfg.gcl_neg_resample,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 評価バッチの乱数は固定する(ラン間で評価条件を揃えるため)
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)

    class _FakeRun:
        id = os.path.basename(run_dir)

    post = run_lingam_postprocess(
        model, cfg, B, M, A, U, device, _FakeRun(), wandb_mode=wandb_mode,
        out_dir=run_dir if save_figures else None,
        domain_mu=domain_mu, domain_scale=domain_scale, A2=A2,
    )
    if post is None:
        raise RuntimeError(f"{run_dir}: LiNGAM 後処理に失敗した(lingam 未インストール?)")

    out = {"run_dir": os.path.abspath(run_dir), "eval_seed": eval_seed, "postprocess": post}
    with open(os.path.join(run_dir, "metrics_reeval.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    if overwrite_metrics:
        metrics_path = os.path.join(run_dir, "metrics.json")
        with open(metrics_path) as f:
            metrics = json.load(f)
        metrics["postprocess"] = post
        metrics["postprocess_reevaluated"] = True
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
    return out


def main():
    parser = argparse.ArgumentParser(description="学習済みチェックポイントの再評価")
    parser.add_argument("run_dirs", nargs="+", help="results/synthetic 配下のランディレクトリ(glob 可)")
    parser.add_argument("--wandb-mode", default="disabled", choices=["online", "offline", "disabled"])
    parser.add_argument("--eval-seed", type=int, default=12345)
    parser.add_argument("--overwrite-metrics", action="store_true",
                        help="metrics.json の postprocess も差し替える(既定は metrics_reeval.json のみ)")
    parser.add_argument("--save-figures", action="store_true", help="行列図・MCC ヒートマップを上書き保存")
    args = parser.parse_args()

    run_dirs = []
    for pattern in args.run_dirs:
        run_dirs.extend(sorted(glob.glob(pattern)) or [pattern])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    failures = []
    for run_dir in run_dirs:
        if not os.path.isfile(os.path.join(run_dir, "model.pt")):
            print(f"[skip] model.pt が無い: {run_dir}")
            continue
        print(f"\n{'#' * 70}\n# {run_dir}\n{'#' * 70}")
        try:
            out = evaluate_run(run_dir, device, wandb_mode=args.wandb_mode,
                               eval_seed=args.eval_seed,
                               overwrite_metrics=args.overwrite_metrics,
                               save_figures=args.save_figures)
            p = out["postprocess"]
            print(f"[done] MCC={p['final_mcc']:.4f} "
                  f"sum_err(mcc)={p['B_err_mcc'] + p['M_err_mcc']:.4f} "
                  f"SHD(mcc)={p['shd_mcc']['shd_total']}")
        except Exception as e:  # noqa: BLE001 — 1本失敗しても残りを続ける
            print(f"[FAILED] {run_dir}: {e}")
            failures.append((run_dir, str(e)))

    if failures:
        print("\n失敗したラン:")
        for run_dir, msg in failures:
            print(f"  {run_dir}: {msg}")


if __name__ == "__main__":
    main()
