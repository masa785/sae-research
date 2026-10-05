"""因果構造系の正則化損失と損失重みウォームアップスケジューラ."""

import torch
import torch.nn.functional as F


def notears_acyclicity_penalty(M):
    """
    NOTEARS非巡回性ペナルティ (Zheng et al., 2018)
    h(M) = tr(exp(M∘M)) - h_dim
    h(M) = 0 のときのみ M はDAG(非巡回)である。
    M∘M(要素ごと二乗)を使うことで符号に依存せず、常に非負の
    「エッジの存在強度」として扱える。
    """
    h_dim = M.shape[0]
    M_squared = M * M
    exp_M = torch.matrix_exp(M_squared)
    return torch.trace(exp_M) - h_dim


def anchor_support_loss(M, margin=0.1):
    """
    [2026-07-19 理論改訂により理論上の根拠を喪失 — v4再現用にのみ残す]
    理論改訂でアンカーサポート仮定は証明から除去された(P=I はラベル付け規約に
    格下げ。docs/papers/非線形モデルにおける同定可能性.md 注意1)。さらに真の M が
    ゼロ列を持つ場合に偽エントリを作る害が診断1で確認済み。
    論文プロトコル(configs/paper_min_delta.yaml)では係数 0。

    旧: A5Block条件(アンカーサポート)の明示的な正則化。

    「Mの各列 l は、他の列と共有されない一意なサポートインデックス k_l
    を持つ」という理論の仮定を、以下のexclusivityマージン損失で促す。

    exclusivity[i, l] = |M[i,l]| - sum_{l' != l} |M[i,l']|

    各列 l について、少なくとも1つの行 i で exclusivity が margin を
    超えることを要求する(ヒンジ損失)。
    """
    h_dim = M.shape[0]
    abs_M = M.abs()
    row_sum = abs_M.sum(dim=1, keepdim=True)          # (h_dim, 1)
    other_sum = row_sum - abs_M                         # (h_dim, h_dim)
    exclusivity = abs_M - other_sum                      # (h_dim, h_dim)
    max_exclusivity_per_col = exclusivity.max(dim=0).values  # (h_dim,)
    return F.relu(margin - max_exclusivity_per_col).mean()


def diagonal_persistence_loss(B, margin=0.1):
    """
    [2026-07-19 理論改訂により理論上の根拠を喪失 — v4再現用にのみ残す]
    アンカー系仮定の除去に伴い理論上は不要(anchor_support_loss と同様)。
    論文プロトコル(configs/paper_min_delta.yaml)では係数 0。

    旧: Bにおけるアンカー条件の対応物。
    Corollary 1のB版は「B_tauの対角成分が非ゼロであること」を要求する
    (論文Discussion: "the counterpart of Corollary 1 requires nonzero
    diagonal entries in B_tau")。
    L1スパース正則化がB全体にかかるため、対角成分まで潰れてしまう
    ことを防ぐために追加する。
    """
    diag = torch.diagonal(B).abs()
    return F.relu(margin - diag).mean()


def innovation_penalty(eps, h_prev, eps_floor=1e-6):
    """eps_t と h_{t-1} のバッチ内相互相関の二乗平均(A2 の革新性、2026-09-29)。

    A2 のもとで eps_t は革新であり E[eps_t | 過去] = 0。**スケールは u_t に依存してよく、
    u_t は過去から予測できることもある**ので |eps_t| が h_{t-1} に依存するのは真のモデルでも
    起こる。しかし平均はゼロのまま動かない。したがって eps_t と h_{t-1} の線形相関は真の解
    (および同値類 ĥ = PD h + c のすべて)で母集団上ゼロであり、この項は同定解を歪めない。

    効くのは実データで観測した退化解に対して: エンコーダが u を読める遅い特徴を h に
    書き込むと、eps_t = (I-M) h_t - B h_{t-1} がその特徴を h_{t-1} ごと受け継ぎ、h_{t-1} と
    強く相関する(realdata 2026-09-29)。損失はこれまで A2 を仮定するだけで課していなかった。

    相関(共分散ではなく)にしてあるのは、eps や h の全体スケールを縮めるだけで罰則を
    回避できないようにするため。

    Args:
        eps: (batch, h_dim) 推定ノイズ eps_hat_t
        h_prev: (batch, h_dim) 1 時刻前の潜在 h_hat_{t-1}
    """
    e = eps - eps.mean(dim=0, keepdim=True)
    h = h_prev - h_prev.mean(dim=0, keepdim=True)
    cov = e.T @ h / e.shape[0]
    denom = e.std(dim=0, unbiased=False)[:, None] * h.std(dim=0, unbiased=False)[None, :]
    corr = cov / (denom + eps_floor)
    return (corr ** 2).mean()


class LossWeightScheduler:
    """
    再構成損失を先に安定させてから、GCL・NOTEARS・アンカー損失を
    線形にウォームアップして導入するスケジューラ。

    問題の背景: 学習初期はz_hat, h_hatがほぼランダムでeps_hatも
    無意味な値になる。この状態でGCL損失やNOTEARS制約を強くかけると、
    意味のない残差構造に対して誤った因果順序やDAG構造を「学習」して
    しまい、局所解に固まるリスクがある。
    """

    def __init__(self, target_coeffs: dict, warmup_start_step: dict, warmup_end_step: dict):
        self.target_coeffs = target_coeffs
        self.warmup_start = warmup_start_step
        self.warmup_end = warmup_end_step

    def get(self, name: str, step: int) -> float:
        target = self.target_coeffs[name]
        start = self.warmup_start.get(name, 0)
        end = self.warmup_end.get(name, 0)

        if step < start:
            return 0.0
        if end <= start:
            return target
        frac = min(1.0, (step - start) / (end - start))
        return target * frac
