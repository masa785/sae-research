"""GCL の負例サンプラーが引いている分布を直接測る。

## なぜ測るのか

v4 で入れた「自己参照(同ドメイン)除外」は、randperm による負例のうち約 1/K が
実際には同じドメインになることを**誤ラベル**とみなして潰す修正だった。しかし
誤ラベル率スイープ(2026-08-02)で、**同じ誤ラベル率 12.5% でも結果が正反対**になった:

    素の randperm(除外なし)   B+M 0.521 / SHD=0 9-of-10   <- 最良
    除外あり(誤ラベル率 0.0)   B+M 0.671 / SHD=0 7-of-10
    除外後に 12.5% 混入        B+M 0.776 / SHD=0 6-of-10   <- 最悪

効いているのは誤ラベル率ではなく**負例の分布そのもの**という仮説になる。

## 何を確かめるか

GCL は正例 (eps, u) ~ p(eps, u) と負例 ~ p(eps) p(u) を判別する。BCE の最適 logit は

    log [ p(eps, u) / (p(eps) p(u)) ] = log [ p(eps|u) / p(eps) ]

で、これが理論(定式化.md §5.1)が要求する量。**負例の u は eps と独立に周辺分布 p(u) から
引かれていなければならない**。randperm はまさにそれを行う。一方、同ドメインを除外すると
負例は p(u' | u' != u) から引かれ、u に依存するので積分布ではなくなり、最適 logit は

    log [ p(eps|u) / p(eps | u' != u) ]

という別物になる。**randperm で偶然生じる同ドメインペアは誤りではなく、積分布が要求するもの**。

本スクリプトは実際のサンプラーを回して P(u_neg | u) を測り、周辺分布 p(u) からの
KL ダイバージェンスでズレを定量する。均一 K ドメインなら除外サンプラーの理論値は
KL = log(K/(K-1)) で、**K が小さいほどズレが大きい** ── v4 の診断が
「n_domains=2 で約 50% が誤ラベル」を根拠にしていたのは、まさに最もズレる条件だった。

使い方:
    ../.venv/bin/python test_negative_sampling.py
"""

import numpy as np
import torch

from gcl_sae.model import OvercompleteTemporalCausalGCLSAE


def sample_u_neg(model, u):
    """model.gcl_loss と同じ手順で u_neg を作る(スコア計算はしない)。"""
    batch_size = u.shape[0]
    if not model.gcl_neg_resample:
        return u[torch.randperm(batch_size)]

    u_neg = u.clone()
    still_same = torch.ones(batch_size, dtype=torch.bool)
    for _ in range(10):
        if not still_same.any():
            break
        candidate = u[torch.randperm(batch_size)]
        update_mask = still_same & (candidate != u)
        u_neg[update_mask] = candidate[update_mask]
        still_same = (u_neg == u)

    if model.gcl_mislabel_rate > 0:
        flip = torch.rand(batch_size) < model.gcl_mislabel_rate
        u_neg = torch.where(flip, u, u_neg)
    return u_neg


def measure(num_domains, resample, mislabel_rate, batch=1024, reps=400, seed=0):
    """P(u_neg | u) を経験的に測り、周辺 p(u) からの KL を返す。"""
    torch.manual_seed(seed)
    model = OvercompleteTemporalCausalGCLSAE(
        x_dim=3, h_dim=3, z_dim=12, U=np.eye(12, 3), num_domains=num_domains,
        topk=3, gcl_score_form="k1", gcl_neg_resample=resample,
        gcl_mislabel_rate=mislabel_rate)

    joint = np.zeros((num_domains, num_domains))
    for _ in range(reps):
        u = torch.randint(0, num_domains, (batch,))
        u_neg = sample_u_neg(model, u)
        np.add.at(joint, (u.numpy(), u_neg.numpy()), 1)

    p_u = joint.sum(1) / joint.sum()
    cond = joint / joint.sum(1, keepdims=True)          # P(u_neg | u)
    marg = joint.sum(0) / joint.sum()                   # 周辺 p(u_neg)
    # 積分布からのズレ: E_u[ KL( P(u_neg|u) || p(u) ) ]
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_rows = np.nansum(np.where(cond > 0, cond * np.log(cond / marg), 0.0), axis=1)
    same_rate = float(np.trace(joint) / joint.sum())
    return {"kl": float((p_u * kl_rows).sum()), "same_rate": same_rate,
            "self_prob": float(np.mean(np.diag(cond)))}


def main():
    print("負例サンプラーが引いている分布(P(u_neg | u) の周辺 p(u) からのズレ)\n")
    for K in (2, 4, 8, 12):
        print(f"num_domains = {K}   (理論値: 除外サンプラーの KL = log(K/(K-1)) = "
              f"{np.log(K / (K - 1)):.4f} nats)")
        print(f"  {'サンプラー':<28s} {'同ドメイン率':>10s} {'KL(p(u_neg|u) || p(u))':>22s}")
        for label, resample, rate in [
            ("素の randperm", False, 0.0),
            ("同ドメイン除外(現行 v4)", True, 0.0),
            ("除外 + 12.5% 混入", True, 0.125),
        ]:
            r = measure(K, resample, rate)
            print(f"  {label:<28s} {r['same_rate']:10.4f} {r['kl']:22.4f}")
        print(f"  {'(理想: 積分布 p(eps)p(u))':<28s} {1 / K:10.4f} {0.0:22.4f}\n")

    print("読み方: KL が 0 なら負例は積分布 p(eps)p(u) から引けており、BCE の最適 logit が")
    print("理論の要求する log[p(eps|u)/p(eps)] に一致する。除外サンプラーは K が小さいほど")
    print("大きくずれる。**同ドメイン率 1/K は誤りではなく積分布が要求する値**。")


if __name__ == "__main__":
    main()
