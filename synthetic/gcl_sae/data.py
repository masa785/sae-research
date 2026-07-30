"""合成データ生成: (I - M) h_t = B h_{t-1} + eps_t に従う時系列潜在変数と非線形観測."""

import numpy as np


def generate_orthonormal_U(n_dim, h_dim):
    q, _ = np.linalg.qr(np.random.randn(n_dim, h_dim))
    return q[:, :h_dim].astype(np.float32)


def make_true_matrices(variant, w_inst=0.2, h_dim=3):
    """真の因果行列 (B, M) を返す。

    variant:
        "paper"    : 原論文 (arXiv:2509.23323) の行列。**A8(構造最小性)に違反する**:
                     M の (3,2) エッジは B 側に吸収してもサポート総数が同数
                     (h_3 がシンクのため吸収がゼロコスト)。v4再現用。h_dim=3 のみ。
        "a8_fixed" : B の 0.6 エッジを h2→h1 から h3→h1 に移動(エッジ数・値は
                     原論文と同一、M 不変)。A8 成立を identifiability.py で検証済み。
                     論文プロトコルはこちらを使う(2026-07-19 決定)。

    h_dim > 3(スケール実験、2026-07-26)では a8_fixed を次のように一般化する:
        M: 下副対角のチェーン h_1 → h_2 → ... → h_m(各 w_inst)
        B: 対角の自己持続(先頭のみ 0.4、他は 1.0)+ シンク h_m → h_1 の 0.6
    h_dim=3 ではこの規則が既存の a8_fixed 行列と完全に一致する(後方互換)。
    A8 成立は m=3,5,8 で check_a8_structural_minimality により確認済み。
    """
    if variant == "paper":
        if h_dim != 3:
            raise ValueError("true_matrix_variant='paper' は h_dim=3 専用(原論文の真値)。")
        M = np.array([[0, 0, 0], [w_inst, 0, 0], [0, w_inst, 0]], dtype=np.float32)
        B = np.array([[0.4, 0.6, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        return B, M
    if variant != "a8_fixed":
        raise ValueError("Invalid true_matrix_variant. Choose 'paper' or 'a8_fixed'.")

    M = np.zeros((h_dim, h_dim), dtype=np.float32)
    for i in range(1, h_dim):
        M[i, i - 1] = w_inst
    B = np.eye(h_dim, dtype=np.float32)
    B[0, 0] = 0.4
    B[0, h_dim - 1] = 0.6
    return B, M


def make_domain_params(mode, num_domains, h_dim, mu_range=1.0,
                       scale_low=0.6, scale_high=1.4):
    """ドメインパラメータ (domain_mu, domain_scale) を生成する。

    mode:
        "shared"    : None, None を返す(従来デフォルト = 全成分共有 linspace。
                      SV条件を満たさないことが診断1で確定しており、v4再現用)。
        "perdim"    : mu, scale とも成分ごとに独立な一様乱数。
        "scaleonly" : mu=0 固定、scale のみ成分ごとに独立
                      (原論文プロトコル最小差分。理論改訂 2026-07-19 の
                      スケール変調ラプラス k=1 と整合する唯一のモード。
                      位置変調 mu(u) は固定十分統計量の指数族に属さず
                      理論の前提 A2 を満たさない)。

    注意: np.random を消費するため、呼び出し位置(set_seed 後の乱数消費順序)に注意。
    """
    if mode == "shared":
        return None, None
    if mode == "perdim":
        domain_mu = np.random.uniform(
            -mu_range, mu_range, (num_domains, h_dim)).astype(np.float32)
    elif mode == "scaleonly":
        domain_mu = np.zeros((num_domains, h_dim), dtype=np.float32)
    else:
        raise ValueError("Invalid domain_param_mode. Choose 'shared', 'perdim', or 'scaleonly'.")
    domain_scale = np.random.uniform(
        scale_low, scale_high, (num_domains, h_dim)).astype(np.float32)
    return domain_mu, domain_scale


def check_sv_condition(domain_scale):
    """SV条件(sufficient variability)のランク検証。

    スケール変調ラプラス(k=1)では自然パラメータは λ_i(u) = -1/b_i(u)。
    基準ドメイン u^(0) との差分行列 [λ(u^(j)) - λ(u^(0))]_{j=1..D-1} の
    ランクが h_dim 以上であれば、正則な L̄ ∈ R^{m×m} を与える m+1 点が存在する
    (docs/papers/非線形モデルにおける同定可能性.md の仮定A3)。
    必要ドメイン数は h_dim + 1(理論改訂で 2*h_dim+1 から緩和)。
    """
    domain_scale = np.asarray(domain_scale, dtype=np.float64)
    num_domains, h_dim = domain_scale.shape
    lam = -1.0 / domain_scale                     # (D, m)
    diff = lam[1:] - lam[0]                       # (D-1, m)
    rank = int(np.linalg.matrix_rank(diff))
    return {
        "rank": rank,
        "required_rank": h_dim,
        "num_domains": num_domains,
        "required_domains": h_dim + 1,
        "ok": rank >= h_dim and num_domains >= h_dim + 1,
    }


def nonlinear_observation(H, A, nonlinear_scale=0.25, mixing_mode="tanh",
                          A2=None, mlp_slope=0.2):
    """潜在 h から観測 x を作る混合写像。理論は可逆な滑らかな写像(微分同相)を要求する。

    mixing_mode:
      "tanh" (既定, 従来動作): x = A h + s·tanh(A h)
          各座標で u -> u + s·tanh(u) と単調増加(導関数 1 + s·sech^2(u) > 0)なので
          s によらず可逆。ただし**線形写像 + 座標ごとの単調な歪み**でしかなく、
          座標をまたいだ非線形な相互作用が生じない。実測でも s=4.0 で線形当てはめの
          1-R^2 が 6.4% にとどまる(2026-07-28)。
      "mlp": x = A2 · LeakyReLU(A h; slope)
          非線形 ICA 系(TCL / iVAE)の標準的な混合。非線形変換のあとに再度混ぜるため
          **座標をまたいだ相互作用**が入る。A・A2 が可逆(直交行列)で LeakyReLU が
          単調(slope > 0)なので合成も可逆。
          **slope が非線形性の連続ノブになる**: slope=1.0 で LeakyReLU は恒等写像となり
          x = A2 A h の**厳密な線形**(同じ混合族の中に完全な対照条件を含む)。
          slope を下げるほど非線形性が強まる。
    """
    linear = np.matmul(H, A.T)
    if mixing_mode == "tanh":
        return linear + nonlinear_scale * np.tanh(linear)
    if mixing_mode == "mlp":
        if A2 is None:
            raise ValueError("mixing_mode='mlp' には A2(第2層の混合行列)が必要。")
        activated = np.where(linear > 0, linear, mlp_slope * linear)
        return np.matmul(activated, A2.T)
    raise ValueError("Invalid mixing_mode. Choose 'tanh' or 'mlp'.")


def invert_observation(X, A, A2, mlp_slope=0.2):
    """mlp 混合の逆写像(可逆性の数値確認用)。x -> A2^{-1} -> inverse-LeakyReLU -> A^{-1}。"""
    pre = np.linalg.solve(A2, X.T).T
    activated = np.where(pre > 0, pre, pre / mlp_slope)
    return np.linalg.solve(A, activated.T).T


def generate_synthetic_data(
    B: np.ndarray,
    M: np.ndarray,
    A: np.ndarray,
    U: np.ndarray,
    num_samples: int = 1024,
    noise_type: str = "laplace",
    noise_scale: float = 1.0,
    length: int = 1,
    num_domains: int = 8,
    nonlinear_scale: float = 0.25,
    domain_mu_range: float = 0.05,
    domain_mu: np.ndarray | None = None,
    domain_scale: np.ndarray | None = None,
    h0_scale: float = 1.0,
    mixing_mode: str = "tanh",
    A2: np.ndarray | None = None,
    mlp_slope: float = 0.2,
):
    """domain_mu / domain_scale に (num_domains, h_dim) 行列を渡すと、
    ドメインパラメータを成分ごとに変えられる(SV条件の検証用。make_domain_params 参照)。
    None の場合は従来通り「全成分で同一の mu/scale」(linspace を複製)。
    注意: 従来のデフォルト動作は全成分共有のため、ドメイン間変動が
    実質2次元となり SV条件のランクを満たさない(test6 診断1で確定)。

    h0_scale: h_0 ~ Uniform(0, h0_scale)。デフォルト1.0は従来挙動。
    Var(h_0)=h0_scale^2/12 が B・h_0 項の信号強度を決めるため、
    ノイズスケールに対して小さすぎると B が識別できない(test6 参照)。
    """
    h_dim = B.shape[1]
    z_dim = U.shape[0]

    # SV条件(sufficient variability、Hyvärinen 系 GCL 由来。原論文の A3 とは別物)。
    # 理論改訂(2026-07-19、k=1 スケール変調)により必要ドメイン数は h_dim+1。
    required_domains = h_dim + 1
    if num_domains < required_domains:
        print(
            f"[WARNING] num_domains={num_domains} は SV条件 "
            f"(必要ドメイン数 = h_dim+1 = {required_domains}) を満たしていません。"
        )

    if domain_mu is None:
        domain_mu = np.linspace(-domain_mu_range, domain_mu_range, num_domains).reshape(num_domains, 1)
        domain_mu = np.repeat(domain_mu, h_dim, axis=1).astype(np.float32)
    else:
        domain_mu = np.asarray(domain_mu, dtype=np.float32)
        assert domain_mu.shape == (num_domains, h_dim)
    if domain_scale is None:
        domain_scale = np.linspace(0.6, 1.4, num_domains).reshape(num_domains, 1)
        domain_scale = np.repeat(domain_scale, h_dim, axis=1).astype(np.float32)
    else:
        domain_scale = np.asarray(domain_scale, dtype=np.float32)
        assert domain_scale.shape == (num_domains, h_dim)

    h_0 = np.random.uniform(0, h0_scale, (num_samples, h_dim)).astype(np.float32)
    H = [h_0]
    U_labels = []

    h_l = h_0
    I_M_inv = np.linalg.inv(np.eye(h_dim, dtype=np.float32) - M.astype(np.float32))

    eps_last = None
    u_last = None

    for t in range(length):
        u_t = np.random.randint(0, num_domains, size=(num_samples,))
        mu_t = domain_mu[u_t]
        scale_t = domain_scale[u_t] * noise_scale

        if noise_type == "normal":
            noise = np.random.normal(mu_t, scale_t).astype(np.float32)
        elif noise_type == "laplace":
            noise = np.random.laplace(mu_t, scale_t).astype(np.float32)
        else:
            raise ValueError("Unsupported noise type. Choose 'normal' or 'laplace'.")

        h_hist = np.dot(h_l, B.T)
        h_t = np.dot(h_hist + noise, I_M_inv.T).astype(np.float32)

        H.append(h_t)
        U_labels.append(u_t)
        h_l = h_t

        eps_last = noise
        u_last = u_t

    H = np.array(H).transpose((1, 0, 2)).astype(np.float32)
    Z = np.matmul(H, U.T).astype(np.float32)
    X = nonlinear_observation(H, A, nonlinear_scale, mixing_mode=mixing_mode,
                              A2=A2, mlp_slope=mlp_slope).astype(np.float32)

    return {
        "H": H, "Z": Z, "X": X,
        "u": u_last.astype(np.int64),
        "eps": eps_last.astype(np.float32),
    }
