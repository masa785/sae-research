"""計算量の比較: 非線形化の代償を払っていないことを次元・バッチ・デバイスで実測する。

## なぜ測るのか

先行研究 Song et al. の Limitation L1 は「bounded nonlinearity を**計算可能性を保ったまま**
導入する」と書かれており、計算量の維持が条件に含まれている。Song が線形化を選んだ理由も
「既存の非線形 CRL は Jacobian 計算がボトルネックで高次元に載らない」だった。

本手法は**エンコーダを非線形にしながら因果モデルは線形**(M・B は行列)なので、
学習ループのどこでも Jacobian を計算しない。つまり Song が線形化で得た利点をそのまま
保っているはずで、それを時間・メモリの実測で示す。

## 3 本の曲線

- ours : 本手法の 1 ステップ(SAE エンコーダ/デコーダ + M・B + GCL + notears)
- song : 先行研究の 1 ステップ(公式実装のモデル)
- jacobian : **非線形 CRL が 1 ステップごとに必要とする Jacobian 計算だけ**のコスト。
  本手法にも Song にも存在しない項で、「線形化しなければ払っていたはずのコスト」の
  参照線として置く(デコーダの入力 h に対する Jacobian をバッチ分求める)。

## 2 つの軸(2026-08-04 追加)

- **次元** (`--dims`): バッチ固定で d を振る。従来からの図。
- **バッチ** (`--batches`): d 固定でバッチを振る。**Jacobian はサンプルごとに独立な
  ヤコビ行列を要求するのでバッチに比例するはず**で、次元だけ見ていると見落とす軸。
  次元スイープでは参照線を固定 64 本で測っているが、**バッチスイープでは
  `n_jacobian = batch`** にする(実際の学習と同じ条件にしないと比較にならない)。

デバイスは `--device cpu|mps|cuda|auto`。Song は GPU の図を出しているので、CPU の数値
だけでは土俵が違う。**このマシンには CUDA が無く GPU は Apple MPS** なので、CUDA 機で
回し直せるよう `cuda` も同じコードパスで通るようにしてある(WINDOWS_CUDA.md 参照)。

## 使い方

**他のジョブを止めてから実行すること**(時間もメモリも汚れる)。

    ../.venv/bin/python measure_cost.py --dims 4,8,16,32,64,128 --device cpu
    ../.venv/bin/python measure_cost.py --batches 128,256,512,1024,2048,4096 \
        --dim 32 --device mps --out-name cost_scaling_batch_mps.json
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


def resolve_device(name):
    import torch
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    """デバイス側のキューを流し切る。GPU では同期しないと時間を測れない。"""
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def reset_mem(device):
    import torch
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def device_mem_mb(device):
    """デバイス側の使用メモリ(MB)と、その指標が何かを返す。

    CPU は RSS しか無いので呼び出し側で扱う。CUDA はピーク割当、MPS はピークを
    取る API が無いので計測直後のドライバ割当量(実質のハイウォーターマーク)。
    """
    import torch
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2), "cuda_max_alloc"
    if device == "mps":
        return torch.mps.driver_allocated_memory() / (1024 ** 2), "mps_driver_alloc"
    return None, "rss_delta"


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


def bench(method, d, steps=30, warmup=5, batch=1024, device="cpu", n_jacobian=None):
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
    X = torch.randn(batch, 2, cfg.x_dim, device=device)
    u = torch.randint(0, cfg.num_domains, (batch,), device=device)
    reset_mem(device)

    if method == "song":
        from baseline_song import SONG_LR, SONG_M_MASK, SONG_WD, load_song_model_class
        cls = load_song_model_class()
        # 原実装の z_dim は潜在次元そのもの(過完備でない)= 本リポジトリの h_dim。
        model = cls(x_dim=cfg.x_dim, z_dim=cfg.h_dim, M_mask=SONG_M_MASK).to(device)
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
            gcl_neg_resample=cfg.gcl_neg_resample).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

        if method == "ours":
            def step():
                opt.zero_grad()
                out = model(X, u)
                loss = _sum_losses(out)
                loss.backward()
                opt.step()
        elif method in ("jacobian", "jacobian_full"):
            # 非線形 CRL が要求する「デコーダの入力に対する Jacobian」だけを測る。
            # 本手法にも Song にも無い項で、線形化しなければ払っていたコストの参照線。
            # 次元スイープでは 64 本固定(比較の形だけ見る)、バッチスイープでは
            # batch 本(= 実際の学習と同じ条件。バッチ比例性そのものが測りたい量)。
            nj = n_jacobian or 64
            h = torch.randn(nj, cfg.h_dim, device=device, requires_grad=True)
            dec = model.decode if hasattr(model, "decode") else model.decoder

            if method == "jacobian":
                # **公平な参照線**: サンプルごとの (x_dim, h_dim) を vmap で並べる。
                # 非線形 CRL が実際に要るのは各サンプルの ∂x/∂h だけで、
                # サンプル間の交差ブロック(恒等的にゼロ)は不要。
                from torch.func import jacrev, vmap
                per_sample = vmap(jacrev(lambda hv: dec(hv.unsqueeze(0)).squeeze(0)))

                def step():
                    per_sample(h)
            else:
                # 旧実装(2026-08-02 の図で使っていたもの)。バッチ全体を 1 つの関数と
                # みなすので (nj, x_dim, nj, h_dim) を作り、**メモリを nj 倍過大に見積もる**。
                # 不公平さを数値で示すために残してある。
                def step():
                    torch.autograd.functional.jacobian(dec, h, vectorize=True)
        else:
            raise ValueError(method)

    for _ in range(warmup):
        step()
    sync(device)
    times = []
    for _ in range(steps):
        t0 = time.perf_counter()
        step()
        sync(device)                     # GPU は投げっぱなしだと時間が測れない
        times.append(time.perf_counter() - t0)
    peak = peak_rss_mb()
    dev_mem, mem_kind = device_mem_mb(device)
    row = {"method": method, "d": d, "batch": batch, "device": device,
           "sec_per_step": st.median(times), "peak_rss_mb": peak,
           "rss_base_mb": rss_base, "rss_delta_mb": peak - rss_base,
           "mem_kind": mem_kind, "status": "ok"}
    row["mem_mb"] = dev_mem if dev_mem is not None else row["rss_delta_mb"]
    if method == "jacobian":
        row["n_jacobian"] = n_jacobian or 64
    return row


def is_oom(text):
    t = text.lower()
    return "out of memory" in t or "cannot allocate" in t or "insufficient memory" in t


def main():
    ap = argparse.ArgumentParser(description="次元・バッチ・デバイスに対する時間とメモリを測る")
    ap.add_argument("--dims", default=None, help="次元スイープ(例 4,8,16,32,64,128)")
    ap.add_argument("--batches", default=None, help="バッチスイープ(例 128,...,4096)")
    ap.add_argument("--dim", type=int, default=32, help="バッチスイープで固定する次元")
    ap.add_argument("--batch", type=int, default=1024, help="次元スイープで固定するバッチ")
    ap.add_argument("--methods", default="ours,song,jacobian")
    ap.add_argument("--device", default="cpu", help="cpu / mps / cuda / auto")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-name", default=None, help="出力 JSON のファイル名")
    ap.add_argument("--n-jacobian", default=None,
                    help="Jacobian 参照線の本数。'batch' で学習と同数(公平)、整数で固定本数。"
                         "既定はバッチスイープなら batch、次元スイープなら 64(旧図と同条件)")
    ap.add_argument("--child", default=None, help="内部用: 子プロセスで 1 条件だけ測る")
    args = ap.parse_args()

    if args.child:                       # 子プロセス: 1 条件を測って JSON を返す
        method, d, batch, device = args.child.split(":")
        d, batch = int(d), int(batch)
        # バッチスイープのときだけ Jacobian をバッチ本数に合わせる
        if args.n_jacobian:
            nj = batch if args.n_jacobian == "batch" else int(args.n_jacobian)
        else:
            nj = batch if args.batches else None
        print(json.dumps(bench(method, d, batch=batch, device=device, n_jacobian=nj)))
        return

    device = resolve_device(args.device)
    if args.dims and args.batches:
        ap.error("--dims と --batches は同時に指定しない(軸を混ぜると図が読めない)")
    if not args.dims and not args.batches:
        args.dims = "4,8,16,32,64,128"

    if args.dims:
        conds = [(d, args.batch) for d in [int(x) for x in args.dims.split(",")]]
        default_name = f"cost_scaling_{device}.json" if device != "cpu" else "cost_scaling.json"
    else:
        conds = [(args.dim, b) for b in [int(x) for x in args.batches.split(",")]]
        default_name = f"cost_scaling_batch_{device}.json"

    rows = []
    for method in args.methods.split(","):
        for d, batch in conds:
            cmd = [sys.executable, __file__, "--child", f"{method}:{d}:{batch}:{device}"]
            if args.batches:
                cmd += ["--batches", args.batches]      # 子に Jacobian 本数の方針を伝える
            if args.n_jacobian:
                cmd += ["--n-jacobian", args.n_jacobian]
            p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            if p.returncode != 0:
                status = "oom" if is_oom(p.stderr) else "error"
                tail = p.stderr.strip().splitlines()[-1:] or [""]
                rows.append({"method": method, "d": d, "batch": batch, "device": device,
                             "status": status, "error": tail[0][:300]})
                print(f"[{status}] {method} d={d} batch={batch}: {tail[0][:120]}")
                continue
            r = json.loads(p.stdout.strip().splitlines()[-1])
            rows.append(r)
            print(f"{method:9s} d={r['d']:4d} batch={r['batch']:5d} {device:4s} "
                  f"{r['sec_per_step'] * 1e3:9.2f} ms/step  "
                  f"mem {r['mem_mb']:8.1f} MB ({r['mem_kind']})")

    out_dir = args.out or os.path.join(os.path.dirname(HERE), "results", "figures")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, args.out_name or default_name)
    with open(path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\n[saved] {path}")


if __name__ == "__main__":
    main()
