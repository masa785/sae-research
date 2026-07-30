"""テスト1: 事後 LiNGAM の適用先をオラクル(真の h)で検証する。

このテストの結論は 2026-07-26 に**覆った**。経緯:

- 初版: eps(残差ノイズ)に LiNGAM をかけていた → 誤り。A1 により eps は成分独立で
  因果構造を含まない(真の eps にかけると隣接行列が全ゼロになる)。
- 二版: h_t そのものにかける → `length=1`(h_0 ~ U(0,1) が独立)の設定では因果順序
  [0,1,2] を復元できたため「正しい」と結論した。
- **現行(三版)**: burn-in(`length=5`)を導入して h が定常に近づくと、`h_{t-1}` の成分間
  相関が 0.5〜0.7 に育つ。h_t に直接かけると LiNGAM が「ノイズ」とみなす
  `B h_{t-1} + eps` が独立でなくなり、**オラクルでさえ因果順序を誤る**。
  正しい適用先はラグ効果を除いた残差で、除去に使うのは構造係数 B ではなく
  **VAR 係数 B_var = (I-M)^{-1}B**(残差がちょうど r = M r + eps の形になる)。

本テストは 3 つの適用先を現行プロトコルと旧プロトコル(length=1)の両方で比較し、
上記の結論を回帰テストとして固定する。プロトコルを変えた際にこの前提が崩れていないかを
毎回ここで確認できる。

実行方法:
    ../.venv/bin/python test1_oracle_lingam.py
"""

import sys

import numpy as np
from lingam import DirectLiNGAM

from eval_from_checkpoint import rebuild_ground_truth
from gcl_sae.config import GCLSAEConfig
from gcl_sae.data import generate_synthetic_data

EXPECTED_ORDER = [0, 1, 2]   # 真の因果構造は h1 -> h2 -> h3 のチェーン


def collect_true_h(cfg, num_batches=20):
    """真の h(推定を一切使わない)を集める。学習と同じ生成過程・最終2時刻。"""
    # train.py と同一の乱数消費順序で真値・ドメインパラメータを作る
    B, M, A, U, domain_mu, domain_scale, A2 = rebuild_ground_truth(cfg)

    batches = []
    for _ in range(num_batches):
        batch = generate_synthetic_data(
            B=B, M=M, A=A, U=U, num_samples=cfg.batch_size,
            noise_type=cfg.noise_type, noise_scale=cfg.noise_scale, length=cfg.length,
            num_domains=cfg.num_domains, nonlinear_scale=cfg.nonlinear_scale,
            domain_mu_range=cfg.domain_mu_range,
            domain_mu=domain_mu, domain_scale=domain_scale, h0_scale=cfg.h0_scale)
        batches.append(batch["H"][:, -2:, :])
    H = np.concatenate(batches, axis=0)
    return H[:, 0, :], H[:, 1, :], B, M


def run_lingam(label, data, M_true):
    """LiNGAM を1回走らせて因果順序と M の誤差を返す。"""
    model = DirectLiNGAM()
    model.fit(data)
    order = [int(x) for x in model.causal_order_]
    M_hat = np.abs(np.asarray(model.adjacency_matrix_))
    M_err = float(np.abs(M_hat - M_true).sum())
    ok = order == EXPECTED_ORDER
    print(f"  {label:34s} order={order} {'✓' if ok else '✗'}  M_err={M_err:.4f}")
    return {"label": label, "order": order, "ok": ok, "M_err": M_err}


def evaluate_protocol(cfg, title):
    print("\n" + "=" * 72)
    print(f"{title}(length={cfg.length}, {cfg.domain_param_mode}, {cfg.true_matrix_variant})")
    print("=" * 72)
    h_prev, h_curr, B, M = collect_true_h(cfg)
    corr = np.corrcoef(h_prev.T)
    off = corr[~np.eye(cfg.h_dim, dtype=bool)]
    print(f"  h_(t-1) の成分間相関: 最小 {off.min():.3f} / 最大 {off.max():.3f}")
    print(f"  サンプル数: {h_curr.shape[0]}  真の因果順序: {EXPECTED_ORDER}\n")

    B_var_true = np.linalg.inv(np.eye(cfg.h_dim) - M) @ B
    B_var_ls = np.linalg.lstsq(h_prev, h_curr, rcond=None)[0]   # h_prev @ B_var_ls ≈ h_curr

    results = {
        "h_direct": run_lingam("(1) h_t 直接", h_curr, M),
        "struct_B": run_lingam("(2) h_t - B h_(t-1)(構造係数)", h_curr - h_prev @ B.T, M),
        "var_true": run_lingam("(3) h_t - B_var h_(t-1)(VAR真値)", h_curr - h_prev @ B_var_true.T, M),
        "var_ls": run_lingam("(4) h_t - B_var h_(t-1)(VAR最小二乗)", h_curr - h_prev @ B_var_ls, M),
    }
    return results


def main():
    cfg = GCLSAEConfig.from_yaml("configs/paper_min_delta.yaml")
    cfg.seed = 44
    current = evaluate_protocol(cfg, "現行プロトコル(paper_min_delta)")

    cfg_old = GCLSAEConfig.from_yaml("configs/paper_min_delta.yaml")
    cfg_old.seed = 44
    cfg_old.length = 1   # burn-in なし = h_0 ~ U(0,1) が独立に近い(旧テストの設定)
    old = evaluate_protocol(cfg_old, "旧プロトコル(burn-in なし)")

    print("\n" + "=" * 72)
    print("判定")
    print("=" * 72)
    failures = []
    if current["h_direct"]["ok"]:
        failures.append("現行プロトコルで h_t 直接が成功している(想定は失敗)。"
                        "h_(t-1) の従属が弱まった可能性があり、前提の再確認が要る。")
    for key in ("var_true", "var_ls"):
        if not current[key]["ok"]:
            failures.append(f"現行プロトコルで {current[key]['label']} が因果順序を誤った。"
                            "後処理(postprocess.py)の前提が崩れている。")
    if current["var_ls"]["M_err"] > current["struct_B"]["M_err"]:
        failures.append("VAR 係数での除去が構造係数での除去より悪い。想定と逆。")

    print("現行プロトコル: h_t 直接は "
          f"{'失敗(想定どおり)' if not current['h_direct']['ok'] else '成功(想定外)'}、"
          f"VAR 残差は {'成功(想定どおり)' if current['var_ls']['ok'] else '失敗(想定外)'}")
    print("旧プロトコル(burn-in なし): h_t 直接は "
          f"{'成功' if old['h_direct']['ok'] else '失敗'} "
          "— 二版の結論が当時は通っていた理由(h_0 が独立に近い)")
    print(f"\nM_err の比較(現行): 構造係数 {current['struct_B']['M_err']:.4f} "
          f"→ VAR 係数 {current['var_ls']['M_err']:.4f}"
          "(構造係数では残留項 M B h_(t-1) が入り M が過大推定される)")

    if failures:
        print("\n[FAIL] 想定と食い違う点:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("\n[OK] 2026-07-26 の結論(LiNGAM は VAR 残差に適用する)が再現した。")


if __name__ == "__main__":
    main()
