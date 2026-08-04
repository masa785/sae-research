"""ベースライン比較(Phase B): 非線形観測下で線形手法 / 事後 LiNGAM が失敗することを示す。

同一の合成データ(paper_min_delta プロトコル)に対して 2 つのベースラインを回す:

1. `linear_idol` — 線形 IDOL(`examples/linear_idol_model.py` の実装をそのまま使用)。
   線形エンコーダ・デコーダ + tril M + ラグ B + 非ガウス性(Laplace)による独立化。
   ドメイン変調も GCL も持たない。**線形観測を前提とした手法**なので、
   x = Ah + 0.25·tanh(Ah) の非線形混合を逆写像できないはず、というのが仮説。
2. `sae_lingam` — 通常の TopK SAE(再構成 + z のスパース性のみ)を学習し、
   得られた h_hat に事後的に DirectLiNGAM をかけて M を、最小二乗で B を推定する。
   **「表現学習 → 因果探索」の二段構え**の代表。表現が同定されていないため
   事後の因果探索も当たらない、というのが仮説。

評価は両者とも本手法と同じ MCC / B_err / M_err / SHD。ただしスケール不定性の扱いで
2 通り出す:
- `raw`  : 置換補正のみ(本手法の既存報告と同じ протокол)
- `aligned`: 置換 + 成分ごとのスケール補正(ĥ = D P h を仮定して M̂ を真値座標へ戻す)。
  線形 IDOL / 素の SAE は h のスケールを固定する項を持たないため、raw では
  スケール不定性の分だけ不利になる。**ベースラインに有利な側**の数字も併記して
  「スケールを合わせてもなお失敗する」ことを示すためのもの。

使い方:
    ../.venv/bin/python baselines.py --method linear_idol --seed 44
    ../.venv/bin/python baselines.py --method sae_lingam  --seed 44 --steps 100000
結果は results/synthetic/<timestamp>_baseline_<method>_s<seed>/ に保存する。
"""

import argparse
import importlib.util
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_synthetic_data
from gcl_sae.metrics import align_signs, compute_shd
from gcl_sae.model import OvercompleteTemporalCausalGCLSAE, topk_sparsify
from utils import compute_mcc, create_matrix_figure

EXAMPLES_IDOL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "linear_idol_model.py")


def load_linear_idol_class():
    """examples/linear_idol_model.py を(パッケージ化されていないので)ファイル指定で読み込む。

    examples/ にも utils.py があり `import utils` が衝突するため、sys.path は触らない。
    """
    spec = importlib.util.spec_from_file_location("examples_linear_idol_model", EXAMPLES_IDOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LinearIDOL


def make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2=None):
    """train.py と同一の設定でバッチを1つ作り、最終2時刻を返す。"""
    batch = generate_synthetic_data(
        B=B, M=M, A=A, U=U, num_samples=cfg.batch_size,
        noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
        num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
        domain_mu_range=cfg.domain_mu_range,
        domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale,
        mixing_mode=cfg.mixing_mode, A2=A2, mlp_slope=cfg.mlp_slope,
    )
    return batch["X"][:, -2:, :], batch["H"][:, -2:, :], batch["u"]


def align_and_score(H_true, H_hat, B_est, M_est, B_true, M_true, shd_threshold):
    """置換補正(raw)と 置換+スケール補正(aligned)の 2 通りで指標を出す。

    ĥ = D P h(D は成分ごとのスケール)を仮定すると、推定方程式
    ĥ_t = M̂ ĥ_t + B̂ ĥ_{t-1} は真値座標で
    M_aligned = P^T D^{-1} M̂ D P、B_aligned も同形に戻る。
    """
    h_dim = H_true.shape[-1]
    h_flat = H_true.reshape(-1, h_dim).T
    h_hat_flat = H_hat.reshape(-1, h_dim).T
    mcc = compute_mcc(h_flat, h_hat_flat, dict_size=h_dim, return_dict=True)
    col_ind = mcc["col_ind"]

    B_perm = B_est[col_ind][:, col_ind]
    M_perm = M_est[col_ind][:, col_ind]

    # スケール: 置換後の推定成分 i は真の成分 i に対応する
    std_true = h_flat.std(axis=1)
    std_hat = h_hat_flat[col_ind].std(axis=1)
    d = np.where(std_true > 1e-8, std_hat / np.maximum(std_true, 1e-8), 1.0)
    D_ratio = np.outer(1.0 / np.maximum(d, 1e-8), d)   # (i,j) -> d_j / d_i
    B_aligned = B_perm * D_ratio
    M_aligned = M_perm * D_ratio

    # 相関行列(MCC ヒートマップ)。対角が一致ペアの相関になるよう並べ替えて保存する。
    # ベースラインはチェックポイントを残さないので、ここで残しておかないと
    # 後から図(本手法との並置)を作れない。
    cc = np.abs(mcc["cc"][:, col_ind])
    out = {"mcc": float(mcc["mcc"]), "scale_factors": [float(x) for x in d],
           "cc": cc.tolist()}
    for name, B_c, M_c in [("raw", B_perm, M_perm), ("aligned", B_aligned, M_aligned)]:
        b_err = float(np.abs(np.abs(B_c) - B_true).sum())
        m_err = float(np.abs(np.abs(M_c) - M_true).sum())
        # 符号整合版: 成分ごとの |.| は同定の等価類より緩く、どんな符号パターンでも通す。
        # 許されるのは s_i s_j 倍の連動した反転だけなので、符号ベクトルを全探索して合わせる。
        signed = align_signs(B_c, M_c, B_true, M_true)
        out[name] = {
            "B_err": b_err, "M_err": m_err, "sum_err": b_err + m_err,
            "signed_B_err": signed["B_err"], "signed_M_err": signed["M_err"],
            "signed_sum_err": signed["sum_err"], "signs": signed["signs"],
            **compute_shd(np.abs(B_c), np.abs(M_c), B_true, M_true, threshold=shd_threshold),
            "B_est": np.abs(B_c).tolist(), "M_est": np.abs(M_c).tolist(),
        }
    return out


def run_linear_idol(cfg, gt, device, steps, lr, wd, out_dir, coeffs):
    """線形 IDOL(examples 実装)を合成データで学習する。

    既定のハイパラは examples/main.py に合わせる(lr 0.01 / wd 1e-4 / lap /
    l_* = 0.1 / mse_Zt 無効 / topk 無効)。tau=1 は本設定(1次ラグ)に対応。

    **注意(2026-07-27)**: examples の既定値は z_dim=8192 の実 LLM 活性化向けに
    調整されたもので、z_dim=3 の合成データでは L1(l_spB/l_spM = 0.1)が
    B/M を動かす唯一の項(l_ind = 0.1 の |E_t|)と同じ重みになり、
    **B も M も全成分がゼロに潰れる**(誤差が真値の総和 3.4 と一致する)。
    比較として成立させるには係数のスイープが要るため、CLI から差し替えられるようにしてある。
    """
    B, M, A, U, domain_mu, domain_scale, A2 = gt
    LinearIDOL = load_linear_idol_class()
    model = LinearIDOL(x_dim=cfg.x_dim, z_dim=cfg.h_dim, tau=1, w=0.5,
                       noise_mode="lap", topk_sparsity=0).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    l_ind, l_spB, l_spM, l_spZ = coeffs["l_ind"], coeffs["l_spB"], coeffs["l_spM"], coeffs["l_spZ"]
    l_mse_Zt = 1.0 if coeffs["mse_Zt"] else 0.0

    def project():
        """毎ステップ後に掛ける射影。2 つの縮退を潰す(どちらもベースラインに有利な変更)。

        1. **自己ループの禁止**(`no_self_loop`): examples 実装の瞬間的因果は
           `M = tril(self.M, diagonal=1)` で、**対角(自己ループ)を残す**。すると
           `Z_t = M Z_t` を M=I で満たせて残差 E_t が厳密に 0 になる自明解が存在し、
           実際に学習は M → I / B → 0 に収束する(2026-07-27 に確認: 対角 1.000/1.001/0.998)。
           SEM に自己ループは無いので、M の対角をゼロに射影して縮退を潰す。
        2. **潜在スケールのゲージ固定**(`fix_latent_scale`): Z のスケールは自由
           (F_enc で縮めて F_dec で戻せば再構成は不変)で、独立性損失もスパース損失も
           Z のスケールに比例するため、**Z を縮めるだけで構造側の損失が下がる**。
           実際 h_hat が真値の 0.07〜0.12 倍まで縮み、ゼロ初期化の B は勾配が消えて動かない。
           本手法ではこのゲージを kl_div(ε を固定スケールの事前分布に合わせる)が固定している。
           ベースラインには対応物が無いため、**再構成を厳密に保ったまま**
           F_enc の列ノルムを 1 に射影して補う(F_enc[:,h] /= s、F_dec[h,:] *= s)。
        """
        with torch.no_grad():
            if coeffs["no_self_loop"]:
                model.M.fill_diagonal_(0.0)
            if coeffs["fix_latent_scale"]:
                norms = model.F_enc.norm(dim=0, keepdim=True).clamp_min(1e-8)   # (1, z_dim)
                model.F_enc.div_(norms)
                model.F_dec.mul_(norms.T)

    project()

    history = []
    for step in tqdm(range(steps), desc="linear_idol"):
        X_np, _, _ = make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2)
        # LinearIDOL の入力は (batch, x_dim, tau+1)
        Xp = torch.tensor(X_np, dtype=torch.float32).permute(0, 2, 1).to(device)
        loss_mse_Xt, loss_mse_Zt, loss_indep, loss_sp_B, loss_sp_M, loss_sp_Z = model(Xp)
        loss = (loss_mse_Xt + l_mse_Zt * loss_mse_Zt + l_ind * loss_indep + l_spB * loss_sp_B
                + l_spM * loss_sp_M + l_spZ * loss_sp_Z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        project()
        if step % (cfg.log_interval * 10) == 0:
            history.append({"step": step, "loss": float(loss.item()),
                            "recon_loss": float(loss_mse_Xt.item()),
                            "indep_loss": float(loss_indep.item())})

    model.eval()
    with torch.no_grad():
        X_np, H_np, _ = make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2)
        Xp = torch.tensor(X_np, dtype=torch.float32).permute(0, 2, 1).to(device)
        # h_hat = F_enc^T x(線形エンコーダ)
        H_hat = torch.einsum("hd,bdt->bth", model.F_enc.T, Xp).cpu().numpy()
        M_est = torch.tril(model.M, diagonal=1).cpu().numpy()
        B_est = model.Bs[0].detach().cpu().numpy()
    # 真の M は対角ゼロ。examples 実装の tril(diagonal=1) は対角(自己ループ)を
    # 残す仕様なので、ベースラインに有利な側に倒して対角は評価から外す。
    M_est = M_est * (1 - np.eye(cfg.h_dim))
    return H_np, H_hat, B_est, M_est, history


def run_sae_lingam(cfg, gt, device, steps, lr, wd, out_dir):
    """通常の TopK SAE(再構成 + z スパース性のみ)を学習し、事後に LiNGAM をかける。

    アーキテクチャは本手法と同一(encoder x→z→h、decoder h→x)にして、
    **因果系の損失(GCL / kl_div / notears / M・B のスパース性)を一切使わない**。
    差分を「同時学習するか、後付けするか」だけに絞るため。
    """
    from lingam import DirectLiNGAM

    B, M, A, U, domain_mu, domain_scale, A2 = gt
    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U, num_domains=cfg.num_domains,
        hidden_dim=cfg.hidden_dim, topk=cfg.topk, M_mask=cfg.M_mask, M_scale=cfg.M_scale,
        gcl_score_form=cfg.gcl_score_form,
    ).to(device)
    # B・M・GCL スコアラーは使わないので最適化対象から外す
    params = [*model.encoder.parameters(), *model.decoder.parameters()]
    optimizer = torch.optim.Adam(params, lr=lr, weight_decay=wd)
    z_sparsity_coeff = cfg.target_coeffs.get("z_sparsity", 1e-4)

    history = []
    for step in tqdm(range(steps), desc="sae_lingam"):
        X_np, _, _ = make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2)
        X = torch.tensor(X_np, dtype=torch.float32).to(device)
        z_list, x_hat_list = [], []
        for t in range(X.shape[1]):
            z_t = topk_sparsify(model.encoder(X[:, t, :]), model.topk)
            z_list.append(z_t)
            x_hat_list.append(model.decode(model.z_to_h(z_t)))
        z_hat = torch.stack(z_list, dim=1)
        x_hat = torch.stack(x_hat_list, dim=1)
        recon = F.mse_loss(x_hat, X)
        loss = recon + z_sparsity_coeff * z_hat.abs().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % (cfg.log_interval * 10) == 0:
            history.append({"step": step, "loss": float(loss.item()),
                            "recon_loss": float(recon.item())})

    model.eval()
    with torch.no_grad():
        h_prev, h_curr, H_list, H_hat_list = [], [], [], []
        for _ in range(cfg.lingam_eval_batches):
            X_np, H_np, _ = make_batch(cfg, B, M, A, U, domain_mu, domain_scale, A2)
            X = torch.tensor(X_np, dtype=torch.float32).to(device)
            h0 = model.z_to_h(topk_sparsify(model.encoder(X[:, 0, :]), model.topk)).cpu().numpy()
            h1 = model.z_to_h(topk_sparsify(model.encoder(X[:, 1, :]), model.topk)).cpu().numpy()
            h_prev.append(h0); h_curr.append(h1)
            H_list.append(H_np); H_hat_list.append(np.stack([h0, h1], axis=1))
    h_prev = np.concatenate(h_prev); h_curr = np.concatenate(h_curr)
    H_np = np.concatenate(H_list); H_hat = np.concatenate(H_hat_list)

    # 事後因果探索は VAR-LiNGAM(Hyvärinen et al. 2010)の標準手順で行う:
    #   1. VAR を最小二乗で推定: h_t = B_var h_{t-1} + r_t
    #   2. 残差 r_t に LiNGAM → 瞬間的因果 M(r = M r + eps)
    #   3. 構造係数へ戻す: B = (I - M) B_var
    # (h_t に直接 LiNGAM をかけるのは誤り。ノイズ B h_{t-1} + eps が独立でないため。
    #  2026-07-26 のオラクル検証を参照)
    B_var = np.linalg.lstsq(h_prev, h_curr, rcond=None)[0]      # h_prev @ B_var ≈ h_curr
    residual = h_curr - h_prev @ B_var
    lingam_model = DirectLiNGAM()
    lingam_model.fit(residual)
    M_est = np.asarray(lingam_model.adjacency_matrix_, dtype=np.float64)
    M_est = M_est * (1 - np.eye(cfg.h_dim))
    B_est = (np.eye(cfg.h_dim) - M_est) @ B_var.T
    history.append({"causal_order": [int(x) for x in lingam_model.causal_order_]})
    return H_np, H_hat, B_est, M_est, history


def main():
    parser = argparse.ArgumentParser(description="ベースライン比較")
    parser.add_argument("--method", required=True, choices=["linear_idol", "sae_lingam"])
    parser.add_argument("--config", default="configs/paper_min_delta.yaml")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--lr", type=float, default=None,
                        help="既定: linear_idol=0.01(examples/main.py 準拠)、sae_lingam=config の lr")
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--results-root", default=None)
    # linear_idol の損失係数(既定は examples/main.py と同じ)
    parser.add_argument("--l-ind", type=float, default=0.1)
    parser.add_argument("--l-sp-b", type=float, default=0.1)
    parser.add_argument("--l-sp-m", type=float, default=0.1)
    parser.add_argument("--l-sp-z", type=float, default=0.1)
    parser.add_argument("--mse-zt", action="store_true",
                        help="Zt の再構成 MSE を有効にする(examples 既定は無効)")
    parser.add_argument("--fix-latent-scale", action="store_true",
                        help="F_enc の列ノルムを 1 に射影して潜在スケールのゲージを固定する"
                             "(既定の目的関数では Z が縮んで B/M がゼロのまま動かないため)")
    parser.add_argument("--no-self-loop", action="store_true",
                        help="M の対角(自己ループ)をゼロに射影する。"
                             "examples 実装は tril(M, diagonal=1) で対角を残すため M=I / B=0 の自明解に落ちる")
    args = parser.parse_args()

    cfg = GCLSAEConfig.from_yaml(args.config)
    cfg.seed = args.seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_root = args.results_root or os.path.join(repo_root, "results", "synthetic")
    tag = args.tag or f"baseline_{args.method}_s{cfg.seed}"
    out_dir = os.path.join(results_root, f"{datetime.now():%Y%m%d_%H%M%S}_{tag}")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[results] {out_dir}")

    # 真値・ドメインパラメータは本手法と完全に同じ系列を使う(同一データでの比較)
    gt = rebuild_ground_truth(cfg)
    B_true, M_true = gt[0], gt[1]
    # モデル初期化以降の乱数は手法ごとに異なってよいが、seed は揃えておく
    torch.manual_seed(cfg.seed)

    coeffs = {"l_ind": args.l_ind, "l_spB": args.l_sp_b, "l_spM": args.l_sp_m,
              "l_spZ": args.l_sp_z, "mse_Zt": args.mse_zt,
              "fix_latent_scale": args.fix_latent_scale, "no_self_loop": args.no_self_loop}
    if args.method == "linear_idol":
        lr = args.lr if args.lr is not None else 0.01     # examples/main.py の既定
        wd = args.wd if args.wd is not None else 1e-4
        H_np, H_hat, B_est, M_est, history = run_linear_idol(
            cfg, gt, device, args.steps, lr, wd, out_dir, coeffs)
    else:
        lr = args.lr if args.lr is not None else cfg.lr
        wd = args.wd if args.wd is not None else cfg.wd
        H_np, H_hat, B_est, M_est, history = run_sae_lingam(
            cfg, gt, device, args.steps, lr, wd, out_dir)

    scores = align_and_score(H_np, H_hat, B_est, M_est, B_true, M_true, cfg.shd_threshold)
    scores.update({"method": args.method, "seed": cfg.seed, "steps": args.steps,
                   "lr": lr, "wd": wd, "config": args.config,
                   "coeffs": coeffs if args.method == "linear_idol" else None})

    print("\n" + "=" * 60)
    print(f"{args.method}(seed={cfg.seed})  MCC={scores['mcc']:.4f}")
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
        fig = create_matrix_figure(mat, title=f"{name} ({args.method})", vmin=0, vmax=1)
        fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150)
    print(f"[saved] {out_dir}")


if __name__ == "__main__":
    main()
