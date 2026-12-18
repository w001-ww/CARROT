# -*- coding: utf-8 -*-
# ======================================================================
# 补充实验（回应 ChatGPT 评估 优先级二第4条：增加现代因果 GRN 比较方法）
# 实现 DAGMA 线性版（Bello, Aragam & Ravikumar, NeurIPS 2022）作为代表性现代
# 因果 DAG 学习基线：用 log-det 无环约束替代 NOTEARS 的 tr(exp())，中心路径求解。
# 与 CARROT / vanilla NOTEARS 使用完全相同的真实数据、基因面板、
# BEELINE 式候选空间与 TRRUST v2 金标准，保证公平。
# ======================================================================
import os, time, csv, importlib.util
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "exp1pub", os.path.join(BASE, "实验1_时序因果GNN_OT增强_发表级.py"))
e1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e1)
OUT = os.path.join(e1.RESULT_DIR, "exp1")

print("[0] 加载真实数据 ...", flush=True)
X, genes, obs, _ = e1.load_gse106340()
Xh, genes_h, tf_set = e1.build_trrust_panel(X, genes)
A_prior = e1.build_prior(genes_h)
gold = e1.gold_edges(genes_h)
n = len(genes_h)
tf_rows = [i for i in range(n) if genes_h[i] in tf_set]
cand = [(i, j) for i in tf_rows for j in range(n) if j != i]
y = np.array([1 if (i, j) in gold else 0 for (i, j) in cand])
print(f"  面板 {Xh.shape}，候选 {len(cand)}，正例 {int(y.sum())}", flush=True)

# 与实验1 相同的逐基因 z-score
mu_, sd_ = Xh.mean(0, keepdims=True), Xh.std(0, keepdims=True) + 1e-8
Xz = (Xh - mu_) / sd_

def auc_of(W):
    s = np.nan_to_num(np.array([abs(W[i, j]) for (i, j) in cand]),
                      nan=0.0, posinf=0.0, neginf=0.0)
    return roc_auc_score(y, s)

# ---------------- DAGMA 线性版 ----------------
def dagma_linear(Xn, lambda1=0.01, s_list=(1.0, 0.7, 0.5, 0.3),
                 epochs=150, lr=1e-3, mu_init=1.0, mu_mult=2.0, verbose=True):
    p = Xn.shape[1]
    Xt = torch.tensor(Xn, dtype=torch.float64)
    W = torch.zeros(p, p, dtype=torch.float64, requires_grad=True)
    I = torch.eye(p, dtype=torch.float64)
    mu = mu_init
    for t, s in enumerate(s_list):
        opt = torch.optim.Adam([W], lr=lr)
        for e in range(epochs):
            opt.zero_grad()
            M = s * I - W * W
            try:
                sign, logdet = torch.linalg.slogdet(M)
            except Exception:
                with torch.no_grad(): W.mul_(0.85)
                continue
            if sign.item() <= 0 or not torch.isfinite(logdet):
                with torch.no_grad(): W.mul_(0.85)
                continue
            h = -logdet + p * np.log(s)
            loss = ((Xt - Xt @ W) ** 2).sum() + lambda1 * W.abs().sum() + mu * h
            loss.backward(); opt.step()
        if verbose:
            with torch.no_grad():
                rho = torch.linalg.eigvalsh(W * W).max().item()
                ac = auc_of(W.detach().numpy())
            print(f"  [DAGMA t={t}] s={s} mu={mu:.1f} rho={rho:.3f} "
                  f"h={h.item():.3f} AUROC={ac:.4f}", flush=True)
        mu *= mu_mult
    return W.detach().numpy()

print("\n[1] 训练 DAGMA 线性基线（全采样 7700 细胞，与表 3 同协议）...", flush=True)
t0 = time.time()
W_dagma = dagma_linear(Xz)
a_dagma = auc_of(W_dagma)
print(f"  DAGMA AUROC = {a_dagma:.4f}  ({time.time()-t0:.0f}s)", flush=True)

# 与现有 NOTEARS 系结果同协议复算（保证同一评估口径）
print("\n[2] 同协议复算 vanilla NOTEARS 作为锚点 ...", flush=True)
W_nt, _ = e1.train_dag(Xh, None, verbose=False)
a_nt = auc_of(W_nt)
print(f"  vanilla NOTEARS AUROC = {a_nt:.4f}", flush=True)

# 已有的 CARROT 全采样网络
fW = os.path.join(OUT, "W_full.npy")
a_carrot = auc_of(np.load(fW)) if os.path.exists(fW) else float("nan")
print(f"  CARROT(存档 W_full) AUROC = {a_carrot:.4f}", flush=True)

# 结构对比：top-500 边重叠
def top_edges(W, k=500):
    A = np.abs(np.nan_to_num(W)).copy(); np.fill_diagonal(A, 0)
    flat = np.argsort(A.ravel())[::-1][:k]
    return set(zip(*np.unravel_index(flat, A.shape)))
s_d, s_n, s_c = top_edges(W_dagma), top_edges(W_nt), top_edges(np.load(fW)) if os.path.exists(fW) else set()
j_dn = len(s_d & s_n) / max(1, len(s_d | s_n))
j_dc = len(s_d & s_c) / max(1, len(s_d | s_c))
print(f"  top-500 Jaccard: DAGMA vs NOTEARS={j_dn:.4f}, DAGMA vs CARROT={j_dc:.4f}", flush=True)

rows = [
    ["DAGMA-linear", f"{a_dagma:.4f}", "log-det 无环约束，中心路径；同数据/同面板/同金标准"],
    ["vanilla_NOTEARS", f"{a_nt:.4f}", "tr(exp(W∘W)) 无环约束，ALM；同协议复算锚点"],
    ["CARROT_full", f"{a_carrot:.4f}", "软先验 + NOTEARS；存档 W_full"],
    ["top500_jaccard_DAGMA_NOTEARS", f"{j_dn:.4f}", "结构一致性"],
    ["top500_jaccard_DAGMA_CARROT", f"{j_dc:.4f}", "结构一致性"],
]
with open(os.path.join(OUT, "dagma_baseline.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["method", "value", "note"]); w.writerows(rows)
np.save(os.path.join(OUT, "W_dagma.npy"), W_dagma)
print("\nDAGMA DONE", flush=True)
