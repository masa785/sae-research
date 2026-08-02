"""計算量の比較: 非線形化の代償を払っていないことを次元スケーリングで実測する。

## なぜ測るのか

先行研究 Song et al. の Limitation L1 は「bounded nonlinearity を**計算可能性を保ったまま**
導入する」と書かれており、計算量の維持が条件に含まれている。Song が線形化を選んだ理由も
「既存の非線形 CRL は Jacobian 計算がボトルネックで高次元に載らない」だった。

本手法は**エンコーダを非線形にしながら因果モデルは線形**(M・B は行列)なので、
学習ループのどこでも Jacobian を計算しない。つまり Song が線形化で得た利点をそのまま
保っているはずで、それを次元に対する時間・メモリの実測で示す。

## 3 本の曲線

- ours : 本手法の 1 ステップ(SAE エンコーダ/デコーダ + M・B + GCL + notears)
- song : 先行研究の 1 ステップ(公式実装のモデル)
- jacobian : **非線形 CRL が 1 ステップごとに必要とする Jacobian 計算だけ**のコスト。
  本手法にも Song にも存在しない項で、「線形化しなければ払っていたはずのコスト」の
  参照線として置く(デコーダの入力 h に対する Jacobian をバッチ分求める)。

## 使い方

**他のジョブを止めてから実行すること**(時間もメモリも汚れる)。

    ../.venv/bin/python measure_cost.py --dims 4,8,16,32,64,128 --out ../results/figures
"""

import argparse
import json
import os
import resource
import statistics as st
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def peak_rss_mb():
    """このプロセスのピーク常駐メモリ(MB)。macOS の ru_maxrss はバイト単位。"""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 2) if sys.platform == "darwin" else rss / 1024


def _sum_losses(out):
    """forward の出力(dict / tuple)から勾配を持つテンソルを拾って合計する。

    計測が目的なので損失の中身は問わない。実際の学習と同じ計算グラフを一通り
    たどらせて backward を走らせられればよい。
    """
    import torch
    vals = out.values() if isinstance(out, dict) else out
    terms = [v.mean() for v in vals
             if torch.is_tensor(v) and v.dtype.is_floating_point and v.requires_grad]
    return sum(terms)


def bench(method, d, steps=30, warmup=5, batch=1024):
    """1 プロセス 1 条件で計測する(ピーク RSS を条件ごとに独立させるため)。"""
    import torch

    from gcl_sae.config import GCLSAEConfig
    from gcl_sae.model import OvercompleteTemporalCausalGCLSAE
    from gcl_sae.data import generate_orthonormal_U

    # torch のインポート直後を基準にして、モデル側が使った分だけを取り出す
    # (インタプリタと torch 本体で 380 MB ほど載っており、そのままでは差が埋もれる)
    rss_base = peak_rss_mb()
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = GCLSAEConfig.from_yaml(os.path.join(HERE, "configs", "paper_min_delta.yaml"))
    cfg.x_dim = cfg.h_dim = d
    cfg.z_dim = 4 * d
    cfg.topk = d
    U = generate_orthonormal_U(cfg.z_dim, cfg.h_dim)
    X = torch.randn(batch, 2, cfg.x_dim)
    u = torch.randint(0, cfg.num_domains, (batch,))

    if method == "song":
        from baseline_song import SONG_LR, SONG_M_MASK, SONG_WD, load_song_model_class
        cls = load_song_model_class()
        # 原実装の z_dim は潜在次元そのもの(過完備でない)= 本リポジトリの h_dim。
        model = cls(x_dim=cfg.x_dim, z_dim=cfg.h_dim, M_mask=SONG_M_MASK)
        opt = torch.optim.Adam(model.parameters(), lr=SONG_LR, weight_decay=SONG_WD)

        def step():
            opt.zero_grad()
            out = model(X)               # 公式実装は u を取らない(ドメイン変調を使わない)
            loss = _sum_losses(out)
            loss.backward()
            opt.step()
    else:
        model = OvercompleteTemporalCausalGCLSAE(
            x_dim=cfg.x_dim, h_dim=cfg.h_dim, z_dim=cfg.z_dim, U=U,
            num_domains=cfg.num_domains, hidden_dim=cfg.hidden_dim, topk=cfg.topk,
            M_mask=cfg.M_mask, M_scale=cfg.M_scale, gcl_score_form=cfg.gcl_score_form,
            gcl_neg_resample=cfg.gcl_neg_resample)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

        if method == "ours":
            def step():
                opt.zero_grad()
                out = model(X, u)
                loss = _sum_losses(out)
                loss.backward()
                opt.step()
        elif method == "jacobian":
            # 非線形 CRL が要求する「デコーダの入力に対する Jacobian」だけを測る。
            # 本手法にも Song にも無い項で、線形化しなければ払っていたコストの参照線。
            nj = 64          # バッチ全体は非現実的なので固定本数で測り、比較の形だけ見る
            h = torch.randn(nj, cfg.h_dim, requires_grad=True)

            def step():
                torch.autograd.functional.jacobian(
                    lambda z: model.decode(z) if hasattr(model, "decode")
                    else model.decoder(z), h, vectorize=True)
        else:
            raise ValueError(method)

    for _ in range(warmup):
        step()
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        step()
        times.append(time.perf_counter() - t0)
    peak = peak_rss_mb()
    return {"method": method, "d": d, "sec_per_step": st.median(times),
            "peak_rss_mb": peak, "rss_base_mb": rss_base, "rss_delta_mb": peak - rss_base}


def main():
    ap = argparse.ArgumentParser(description="次元に対する時間とメモリを測る")
    ap.add_argument("--dims", default="4,8,16,32,64,128")
    ap.add_argument("--methods", default="ours,song,jacobian")
    ap.add_argument("--out", default=None)
    ap.add_argument("--child", default=None, help="内部用: 子プロセスで 1 条件だけ測る")
    args = ap.parse_args()

    if args.child:                       # 子プロセス: 1 条件を測って JSON を返す
        method, d = args.child.split(":")
        print(json.dumps(bench(method, int(d))))
        return

    rows = []
    for method in args.methods.split(","):
        for d in [int(x) for x in args.dims.split(",")]:
            cmd = [sys.executable, __file__, "--child", f"{method}:{d}"]
            p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            if p.returncode != 0:
                print(f"[skip] {method} d={d}: {p.stderr.strip().splitlines()[-1:]}")
                continue
            r = json.loads(p.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"{method:9s} d={d:4d}  {r['sec_per_step'] * 1e3:9.2f} ms/step  "
                  f"RSS 増分 {r['rss_delta_mb']:8.1f} MB  (peak {r['peak_rss_mb']:.0f})")

    out_dir = args.out or os.path.join(os.path.dirname(HERE), "results", "figures")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "cost_scaling.json")
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[saved] {path}")


if __name__ == "__main__":
    main()
