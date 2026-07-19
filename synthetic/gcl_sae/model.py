"""GCL-SAE モデル本体: Overcomplete SAE + 時系列因果構造 (I-M)h_t = B h_{t-1} + eps_t + GCL."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def topk_sparsify(z, topk):
    if topk is None or topk <= 0 or topk >= z.shape[-1]:
        return z
    _, idx = torch.topk(torch.abs(z), k=topk, dim=-1)
    mask = torch.zeros_like(z)
    mask.scatter_(-1, idx, 1.0)
    return z * mask


class OvercompleteTemporalCausalGCLSAE(nn.Module):
    def __init__(
        self,
        x_dim,
        h_dim,
        z_dim,
        U,
        num_domains,
        hidden_dim=64,
        topk=3,
        M_mask="off_diag",   # [v2修正1] tril/off_diag_perm ではなく off_diag をデフォルトに
        M_scale=2.0,          # [v2修正1補足] NOTEARS安定化のためのMの値域制限
    ):
        super().__init__()
        self.x_dim = x_dim
        self.h_dim = h_dim
        self.z_dim = z_dim
        self.topk = topk
        self.M_mask = M_mask
        self.M_scale = M_scale

        self.register_buffer("U", torch.tensor(U, dtype=torch.float32))

        self.encoder = nn.Sequential(
            nn.Linear(x_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(h_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, x_dim),
        )

        self.B = nn.Parameter(torch.randn(h_dim, h_dim) * 0.1)
        self.M = nn.Parameter(torch.randn(h_dim, h_dim) * 0.1)

        self.u_embedding = nn.Embedding(num_domains, hidden_dim)
        self.gcl_param_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, 2 * h_dim),
        )

    def encode_z(self, x):
        z = self.encoder(x)
        z = topk_sparsify(z, self.topk)
        return z

    def z_to_h(self, z):
        return torch.matmul(z, self.U)

    def encode(self, x):
        z_hat = self.encode_z(x)
        h_hat = self.z_to_h(z_hat)
        return z_hat, h_hat

    def decode(self, h):
        return self.decoder(h)

    def get_M(self):
        """
        [v2修正1] デフォルトはoff_diag(順序を仮定しない自由な行列)。
        NOTEARSペナルティの数値安定性のため、tanhでMの値域を
        [-M_scale, M_scale] に制限する。
        tril/off_diag_permはレガシーオプションとして残すが、
        NOTEARS運用時はoff_diag推奨。
        """
        M_bounded = torch.tanh(self.M) * self.M_scale
        eye = torch.eye(self.h_dim, device=self.M.device)

        if self.M_mask == "off_diag":
            return M_bounded * (1 - eye)
        elif self.M_mask == "tril":
            return torch.tril(M_bounded, diagonal=-1)
        elif self.M_mask == "off_diag_perm":
            no_self_loop_M = M_bounded * (1 - eye)
            _, permutation = torch.sort(no_self_loop_M.abs().sum(dim=1))
            perm_tril = torch.tril(no_self_loop_M[permutation][:, permutation])
            inverse_permutation = torch.zeros_like(permutation)
            inverse_permutation[permutation] = torch.arange(self.h_dim, device=self.M.device)
            return perm_tril[inverse_permutation][:, inverse_permutation]
        raise ValueError("Invalid M_mask value. Choose 'off_diag' (recommended), 'tril', or 'off_diag_perm'.")

    def estimate_prior(self, h):
        h_t0 = h[:, 0, :]
        h_t1 = h[:, 1, :]
        I_M = torch.eye(self.h_dim, device=self.M.device) - self.get_M()
        h_t1_I_M_T = torch.matmul(h_t1, I_M.T)
        eps = h_t1_I_M_T - torch.matmul(h_t0, self.B.T)
        return eps

    def gcl_score(self, eps, u):
        emb = self.u_embedding(u)
        params = self.gcl_param_net(emb)
        a, b = params[:, :self.h_dim], params[:, self.h_dim:]
        return torch.sum(a * eps + b * torch.abs(eps), dim=-1)

    def gcl_loss(self, eps, u):
        pos_score = self.gcl_score(eps, u)

        # [v4修正] 自己参照(同ドメイン)を確実に除外する負例サンプリング
        # 単純な randperm は n_domains が小さいほど「負例」のうち
        # 実際は同じドメイン(誤ラベル)である割合が高くなる
        # (n_domains=2で約50%, n_domains=8で約12.5%の誤ラベル)。
        # これがGCL損失が学習しない根本原因だったため、自己参照を
        # 明示的に除外するリトライループを追加する。
        batch_size = u.shape[0]
        u_neg = u.clone()
        still_same = torch.ones(batch_size, dtype=torch.bool, device=u.device)
        max_retries = 10
        for _ in range(max_retries):
            if not still_same.any():
                break
            perm = torch.randperm(batch_size, device=u.device)
            candidate = u[perm]
            update_mask = still_same & (candidate != u)
            u_neg[update_mask] = candidate[update_mask]
            still_same = (u_neg == u)

        neg_score = self.gcl_score(eps, u_neg)
        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        return pos_loss + neg_loss

    def forward(self, x, u):
        batch_size, period, x_dim = x.shape
        z_hat_list, h_hat_list, x_hat_list = [], [], []

        for t in range(period):
            z_hat_t, h_hat_t = self.encode(x[:, t, :])
            x_hat_t = self.decode(h_hat_t)
            z_hat_list.append(z_hat_t)
            h_hat_list.append(h_hat_t)
            x_hat_list.append(x_hat_t)

        z_hat = torch.stack(z_hat_list, dim=1)
        h_hat = torch.stack(h_hat_list, dim=1)
        x_hat = torch.stack(x_hat_list, dim=1)

        eps_hat = self.estimate_prior(h_hat)
        gcl_loss = self.gcl_loss(eps_hat, u)

        return {
            "x_hat": x_hat, "z_hat": z_hat, "h_hat": h_hat,
            "eps_hat": eps_hat, "gcl_loss": gcl_loss,
        }
