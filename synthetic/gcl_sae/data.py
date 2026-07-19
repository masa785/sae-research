"""合成データ生成: (I - M) h_t = B h_{t-1} + eps_t に従う時系列潜在変数と非線形観測."""

import numpy as np


def generate_orthonormal_U(n_dim, h_dim):
    q, _ = np.linalg.qr(np.random.randn(n_dim, h_dim))
    return q[:, :h_dim].astype(np.float32)


def nonlinear_observation(H, A, nonlinear_scale=0.25):
    linear = np.matmul(H, A.T)
    nonlinear = nonlinear_scale * np.tanh(linear)
    return linear + nonlinear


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
):
    """domain_mu / domain_scale に (num_domains, h_dim) 行列を渡すと、
    ドメインパラメータを成分ごとに変えられる(A3ランク条件の検証用)。
    None の場合は従来通り「全成分で同一の mu/scale」(linspace を複製)。
    注意: 従来のデフォルト動作は全成分共有のため、ドメイン間変動が
    実質2次元となり A3 のランク条件を満たさない疑いがある(test6 参照)。

    h0_scale: h_0 ~ Uniform(0, h0_scale)。デフォルト1.0は従来挙動。
    Var(h_0)=h0_scale^2/12 が B・h_0 項の信号強度を決めるため、
    ノイズスケールに対して小さすぎると B が識別できない(test6 参照)。
    """
    h_dim = B.shape[1]
    z_dim = U.shape[0]

    required_domains = h_dim * 2 + 1
    if num_domains < required_domains:
        print(
            f"[WARNING] num_domains={num_domains} は A3条件 "
            f"(rank = h_dim*k+1 = {required_domains}) を満たしていません。"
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
    X = nonlinear_observation(H, A, nonlinear_scale).astype(np.float32)

    return {
        "H": H, "Z": Z, "X": X,
        "u": u_last.astype(np.int64),
        "eps": eps_last.astype(np.float32),
    }
