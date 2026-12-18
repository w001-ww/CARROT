# -*- coding: utf-8 -*-
# ======================================================================
# 实验1 · OT 组件公平检验（真实数据·稀疏场景）
# OT 的设计主张是"数据不够时补虚拟细胞"。全部 7700 细胞下 OT 增益≈0
# 是预期行为（数据不稀疏）。本脚本在稀疏真实数据（每时间点少量细胞）
# 下检验：w/o OT vs full+OT 的活性子集 AUROC 与网络稳定性。
# ======================================================================
import os
import importlib.util
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "exp1pub", os.path.join(BASE, "实验1_时序因果GNN_OT增强_发表级.py"))
e1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e1)

print("[1/3] 加载真实数据 ...")
X, genes, obs, _ = e1.load_gse106340()
Xh, genes_h, tf_set = e1.build_trrust_panel(X, genes)
A_prior = e1.build_prior(genes_h)
n = len(genes_h)
day = np.asarray(obs["day"])
gold = e1.gold_edges(genes_h)
tf_rows = [i for i in range(n) if genes_h[i] in tf_set]
cand = [(i, j) for i in tf_rows for j in range(n) if j != i]
act = Xh.mean(0) > 0.1
cand_act = [(i, j) for (i, j) in cand if act[i] and act[j]]
gold_act = {(i, j) for (i, j) in gold if act[i] and act[j]}


def auc(W):
    y = np.array([1 if p in gold_act else 0 for p in cand_act])
    s = np.nan_to_num(np.array([abs(W[i, j]) for (i, j) in cand_act]))
    return roc_auc_score(y, s)


def flat_absW(W):
    W = np.abs(np.nan_to_num(W))
    return W[~np.eye(n, dtype=bool)]


# 稀疏采样：每个时间点仅 30 个细胞（≈330 细胞，模拟"数据不够"）
print("[2/3] 稀疏场景：每时间点 30 细胞，3 次重采样 × (w/o OT vs +OT) ...")
rng = np.random.default_rng(0)
rows = [["evidence", "value", "说明"]]
a_no, a_ot, Ws_no, Ws_ot = [], [], [], []
for b in range(3):
    sel = []
    for d in np.unique(day):
        idx_d = np.where(day == d)[0]
        sel.append(rng.choice(idx_d, min(30, len(idx_d)), replace=False))
    sel = np.concatenate(sel)
    Xs = Xh[sel]; ds = day[sel]
    W1, _ = e1.train_dag(Xs, A_prior, verbose=False)
    a_no.append(auc(W1)); Ws_no.append(flat_absW(W1))
    Xs_ot = e1.ot_augment(Xs, ds)
    W2, _ = e1.train_dag(Xs_ot, A_prior, verbose=False)
    a_ot.append(auc(W2)); Ws_ot.append(flat_absW(W2))
    print(f"  重采样 {b}: w/o OT AUROC={a_no[-1]:.3f}  "
          f"+OT AUROC={a_ot[-1]:.3f}", flush=True)


def stability(Ws):
    ss = [spearmanr(Ws[a], Ws[b]).statistic
          for a in range(3) for b in range(a + 1, 3)]
    return float(np.mean(ss))


s_no, s_ot = stability(Ws_no), stability(Ws_ot)
print(f"\n[3/3] 稀疏场景汇总（活性子集 {len(gold_act)} 真边）")
print(f"  AUROC：w/o OT = {np.mean(a_no):.3f}±{np.std(a_no):.3f}   "
      f"+OT = {np.mean(a_ot):.3f}±{np.std(a_ot):.3f}   "
      f"增益 {np.mean(a_ot)-np.mean(a_no):+.3f}")
print(f"  稳定性：w/o OT = {s_no:.3f}   +OT = {s_ot:.3f}   "
      f"增益 {s_ot-s_no:+.3f}")
rows += [
    ["sparse_auroc_woOT", f"{np.mean(a_no):.3f}±{np.std(a_no):.3f}",
     f"每时间点30细胞，3次重采样（{len(gold_act)} 活性真边）"],
    ["sparse_auroc_fullOT", f"{np.mean(a_ot):.3f}±{np.std(a_ot):.3f}",
     "同协议 + OT 虚拟细胞"],
    ["sparse_OT_auroc_gain",
     f"{np.mean(a_ot)-np.mean(a_no):+.3f}", "OT 的 AUROC 增益"],
    ["sparse_stab_woOT", f"{s_no:.3f}", "稀疏场景网络复制间稳定性"],
    ["sparse_stab_fullOT", f"{s_ot:.3f}", "同协议 + OT"],
    ["sparse_OT_stab_gain", f"{s_ot-s_no:+.3f}", "OT 的稳定性增益"],
]
out = os.path.join(e1.RESULT_DIR, "exp1")
np.savetxt(os.path.join(out, "innovation1_OT_sparse_test.csv"),
           rows, fmt="%s", delimiter=",")
print(f"已存 {out}/innovation1_OT_sparse_test.csv")
print("SPARSE OT DONE")
