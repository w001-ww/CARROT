# -*- coding: utf-8 -*-
# ======================================================================
# 补充实验（回应 ChatGPT 评估 创新点一 + 优先级二第6条）：
#  A. 增强方式消融：none / 随机插值 / 普通线性插值 / 最近邻增强 / OT，10 个独立种子
#  B. 不同时间点细胞数量档位：30 / 50 / 100 细胞每时间点
#  C. 独立中间时间点留出：在真实留出细胞上测重建可预测性（非合成数据稳定性）
# 全部基于真实 GSE106340，复用实验1的 train_dag 与 TRRUST 金标准。
# ======================================================================
import os, time, csv, importlib.util
import numpy as np
from scipy.stats import spearmanr, wilcoxon, t as t_dist

BASE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "exp1pub", os.path.join(BASE, "实验1_时序因果GNN_OT增强_发表级.py"))
e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
OUT = os.path.join(e1.RESULT_DIR, "exp1")
os.makedirs(OUT, exist_ok=True)

print("[0] 加载真实数据 ...", flush=True)
X, genes, obs, _ = e1.load_gse106340()
Xh, genes_h, tf_set = e1.build_trrust_panel(X, genes)
A_prior = e1.build_prior(genes_h)
n = len(genes_h); day = np.asarray(obs["day"])
gold = e1.gold_edges(genes_h)
tf_rows = [i for i in range(n) if genes_h[i] in tf_set]
cand = [(i, j) for i in tf_rows for j in range(n) if j != i]
act = Xh.mean(0) > 0.1
cand_act = [(i, j) for (i, j) in cand if act[i] and act[j]]
gold_act = {(i, j) for (i, j) in gold if act[i] and act[j]}
y = np.array([1 if p in gold_act else 0 for p in cand_act])
print(f"  面板 {Xh.shape}，活性真边 {len(gold_act)}，候选 {len(cand_act)}", flush=True)

from sklearn.metrics import roc_auc_score

def auc(W):
    s = np.nan_to_num(np.array([abs(W[i, j]) for (i, j) in cand_act]))
    return roc_auc_score(y, s)

def flat_absW(W):
    return np.abs(np.nan_to_num(W))[~np.eye(n, dtype=bool)]

# ---------------- 五种增强方式（统一生成 400 个虚拟细胞） ----------------
def _pairs(days, X, day_labels, rng, cap=200):
    """返回相邻时间点的 (a,b) 细胞块列表。"""
    out = []
    for d0, d1 in zip(days[:-1], days[1:]):
        a = X[day_labels == d0]; b = X[day_labels == d1]
        if len(a) == 0 or len(b) == 0:
            continue
        out.append((a[:cap], b[:cap], d0, d1))
    return out

def augment(X, day_labels, method, seed, n_virtual=400):
    """按 method 生成虚拟细胞并返回增广矩阵；none 原样返回。"""
    if method == "none":
        return X
    rng = np.random.default_rng(seed + 1000)
    days = np.unique(day_labels)
    blocks = _pairs(days, X, day_labels, rng)
    if not blocks:
        return X
    k = max(1, n_virtual // len(blocks))
    virtual = []
    for a, b, d0, d1 in blocks:
        if method == "OT":
            import ot
            C = np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2)
            C = (C - C.min()) / (C.max() - C.min() + 1e-8)
            T = ot.emd(np.ones(len(a)) / len(a), np.ones(len(b)) / len(b), C)
            pairs = np.argwhere(T > 1e-6)
            for _ in range(k):
                i, j = pairs[rng.integers(len(pairs))]
                t = rng.random()
                virtual.append(t * a[i] + (1 - t) * b[j])
        elif method == "random_interp":
            # 随机配对 + 随机插值系数（不经 OT 匹配）
            for _ in range(k):
                i, j = rng.integers(len(a)), rng.integers(len(b))
                t = rng.random()
                virtual.append(t * a[i] + (1 - t) * b[j])
        elif method == "linear_interp":
            # 普通线性插值：相邻时间点的重心之间按均匀系数过渡
            ma, mb = a.mean(0), b.mean(0)
            for q in range(k):
                t = (q + 0.5) / k
                virtual.append(t * ma + (1 - t) * mb)
        elif method == "nearest_neighbor":
            # 最近邻增强：对源细胞找目标时间点的最近邻并复制（极小扰动）
            for _ in range(k):
                i = rng.integers(len(a))
                d = np.sum((b - a[i][None, :]) ** 2, axis=1)
                j = int(np.argmin(d))
                virtual.append(b[j] + rng.normal(0, 1e-3, b.shape[1]))
        else:
            raise ValueError(method)
        if len(virtual) >= n_virtual:
            break
    return np.vstack([X, np.asarray(virtual[:n_virtual])])

METHODS = ["none", "random_interp", "linear_interp", "nearest_neighbor", "OT"]

def sparse_sample(rng, n_per_day, exclude_day=None):
    sel = []
    for d in np.unique(day):
        if exclude_day is not None and d == exclude_day:
            continue
        idx = np.where(day == d)[0]
        sel.append(rng.choice(idx, min(n_per_day, len(idx)), replace=False))
    return np.concatenate(sel)

# ---------------- A. 10 种子消融 ----------------
print("\n[A] 增强方式消融：10 个独立种子，每时间点 30 细胞 ...", flush=True)
t0 = time.time()
rows_a = []
W_store = {}
for s in range(10):
    rng = np.random.default_rng(100 + s)
    sel = sparse_sample(rng, 30)
    Xs, ds = Xh[sel], day[sel]
    for m in METHODS:
        Xa = augment(Xs, ds, m, s)
        W, _ = e1.train_dag(Xa, A_prior, verbose=False)
        a = auc(W); W_store[(s, m)] = flat_absW(W)
        rows_a.append({"seed": s, "method": m, "auroc": round(a, 4),
                       "n_train": len(Xa)})
    print(f"  seed {s}: " + "  ".join(
        f"{m}={rows_a[-len(METHODS)+k]['auroc']:.3f}" for k, m in enumerate(METHODS))
        + f"  ({time.time()-t0:.0f}s)", flush=True)

with open(os.path.join(OUT, "ot_ablation_seeds10.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["seed", "method", "auroc", "n_train"]); w.writeheader(); w.writerows(rows_a)

def summarize(rows, seeds, label):
    out = []
    for m in METHODS:
        v = np.array([r["auroc"] for r in rows if r["method"] == m and r["seed"] in seeds])
        out.append({"protocol": label, "method": m, "n": len(v),
                    "auroc_mean": round(v.mean(), 4), "auroc_sd": round(v.std(ddof=1), 4),
                    "auroc_ci_lo": round(v.mean() - t_dist.ppf(0.975, len(v)-1) * v.std(ddof=1)/np.sqrt(len(v)), 4),
                    "auroc_ci_hi": round(v.mean() + t_dist.ppf(0.975, len(v)-1) * v.std(ddof=1)/np.sqrt(len(v)), 4),
                    "gain_vs_none": round(v.mean() - np.mean([r["auroc"] for r in rows if r["method"]=="none" and r["seed"] in seeds]), 4)})
    base = np.array([r["auroc"] for r in rows if r["method"]=="none" and r["seed"] in seeds])
    for o in out:
        m = o["method"]
        if m == "none": o["wilcoxon_p_vs_none"] = 1.0; continue
        v = np.array([r["auroc"] for r in rows if r["method"]==m and r["seed"] in seeds])
        try: p = wilcoxon(v, base).pvalue
        except Exception: p = float("nan")
        o["wilcoxon_p_vs_none"] = round(float(p), 5)
    # 稳定性（成对 Spearman）
    for m in METHODS:
        Ws = [W_store[(s, m)] for s in seeds if (s, m) in W_store]
        if len(Ws) > 1:
            ss = [spearmanr(Ws[a], Ws[b]).statistic for a in range(len(Ws)) for b in range(a+1, len(Ws))]
            st = float(np.mean(ss))
        else: st = float("nan")
        for o in out:
            if o["method"] == m: o["stability"] = round(st, 4)
    return out

sum_a = summarize(rows_a, list(range(10)), "sparse30_10seeds")
with open(os.path.join(OUT, "ot_ablation_summary.csv"), "w", newline="", encoding="utf-8") as f:
    keys = ["protocol", "method", "n", "auroc_mean", "auroc_sd", "auroc_ci_lo", "auroc_ci_hi",
            "gain_vs_none", "wilcoxon_p_vs_none", "stability"]
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
    for r in sum_a: w.writerow({k: r.get(k, "") for k in keys})
print("\n[A] 汇总：", flush=True)
for r in sum_a:
    print(f"  {r['method']:18s} AUROC {r['auroc_mean']:.4f}±{r['auroc_sd']:.4f} "
          f"CI[{r['auroc_ci_lo']:.4f},{r['auroc_ci_hi']:.4f}] 增益{r['gain_vs_none']:+.4f} "
          f"p={r['wilcoxon_p_vs_none']} 稳定性={r.get('stability')}", flush=True)

# ---------------- B. 密度档位扫描 ----------------
print("\n[B] 不同时间点细胞数量：30 / 50 / 100，5 方法 × 3 种子 ...", flush=True)
rows_b = []
for ncell in [30, 50, 100]:
    for s in range(3):
        rng = np.random.default_rng(200 + s)
        sel = sparse_sample(rng, ncell)
        Xs, ds = Xh[sel], day[sel]
        for m in METHODS:
            Xa = augment(Xs, ds, m, 300 + s)
            W, _ = e1.train_dag(Xa, A_prior, verbose=False)
            rows_b.append({"n_per_day": ncell, "seed": s, "method": m, "auroc": round(auc(W), 4)})
        print(f"  n={ncell} seed={s} ({time.time()-t0:.0f}s)", flush=True)
with open(os.path.join(OUT, "ot_density_scan.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["n_per_day", "seed", "method", "auroc"]); w.writeheader(); w.writerows(rows_b)
sum_b = []
for ncell in [30, 50, 100]:
    sub = [r for r in rows_b if r["n_per_day"] == ncell]
    for m in METHODS:
        v = np.array([r["auroc"] for r in sub if r["method"] == m])
        base = np.array([r["auroc"] for r in sub if r["method"] == "none"])
        sum_b.append({"n_per_day": ncell, "method": m, "auroc_mean": round(v.mean(), 4),
                      "gain_vs_none": round(v.mean()-base.mean(), 4)})
with open(os.path.join(OUT, "ot_density_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["n_per_day", "method", "auroc_mean", "gain_vs_none"]); w.writeheader(); w.writerows(sum_b)
print("[B] 汇总：", flush=True)
for r in sum_b: print("  ", r, flush=True)

# ---------------- C. 独立中间时间点留出（真实状态可预测性） ----------------
print("\n[C] 独立中间时间点留出：真实留出细胞上的重建可预测性 ...", flush=True)
HOLD_DAY = 10.0
hold_idx = np.where(day == HOLD_DAY)[0]
rng = np.random.default_rng(999)
X_hold = Xh[rng.choice(hold_idx, min(150, len(hold_idx)), replace=False)]
rows_c = []
for s in range(3):
    rng = np.random.default_rng(400 + s)
    sel = sparse_sample(rng, 30, exclude_day=HOLD_DAY)
    Xs, ds = Xh[sel], day[sel]
    for m in METHODS:
        Xa = augment(Xs, ds, m, 500 + s)
        W, _ = e1.train_dag(Xa, A_prior, verbose=False)
        pred = X_hold @ W
        mse = float(np.mean((X_hold - pred) ** 2))
        # 逐基因预测-观测相关（真实状态可预测性）
        rr = np.array([spearmanr(X_hold[:, j], pred[:, j]).statistic for j in range(n)])
        rows_c.append({"seed": s, "method": m, "holdout_day": HOLD_DAY,
                       "holdout_mse": round(mse, 5),
                       "per_gene_spearman": round(float(np.nanmean(rr)), 4),
                       "auroc": round(auc(W), 4)})
    print(f"  seed={s} ({time.time()-t0:.0f}s)", flush=True)
with open(os.path.join(OUT, "ot_holdout_timepoint.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["seed", "method", "holdout_day", "holdout_mse", "per_gene_spearman", "auroc"]); w.writeheader(); w.writerows(rows_c)
sum_c = []
for m in METHODS:
    sub = [r for r in rows_c if r["method"] == m]
    sum_c.append({"method": m, "mse_mean": round(np.mean([r["holdout_mse"] for r in sub]), 5),
                  "spearman_mean": round(np.mean([r["per_gene_spearman"] for r in sub]), 4),
                  "auroc_mean": round(np.mean([r["auroc"] for r in sub]), 4)})
with open(os.path.join(OUT, "ot_holdout_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["method", "mse_mean", "spearman_mean", "auroc_mean"]); w.writeheader(); w.writerows(sum_c)
print("[C] 汇总：", flush=True)
for r in sum_c: print("  ", r, flush=True)

print(f"\nALL DONE  total {time.time()-t0:.0f}s", flush=True)
