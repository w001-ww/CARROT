# -*- coding: utf-8 -*-
"""
实验1 附加分析：无环约束是否系统性压制反馈环边？（先验-DAG 分层检验）

做法：
  1. 取 TRRUST v2 小鼠边在 567 基因面板上的子图（= 实验1 的金标准 1425 条边）；
  2. 用强连通分量（SCC）把边分为"环状边"（两端点同处一个 SCC）与"无环边"；
  3. 在实验1 学到的 W（results/exp1/exp1_model.npz）中，比较两组边的 |W| 秩百分位；
  4. 置换检验：随机打乱环标注 2000 次，双侧经验 p 值。

输出：results/exp1/prior_dag_stratified.csv
"""
import os
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(BASE, "results", "exp1", "exp1_model.npz")
TRRUST = os.path.join(BASE, "data", "prior", "mouse_trust.txt")
OUT = os.path.join(BASE, "results", "exp1", "prior_dag_stratified.csv")

d = np.load(NPZ, allow_pickle=True)
W = d["W"]
genes = [str(g) for g in d["genes"]]
gold = set(map(tuple, d["gold"].tolist()))
tf_set = set(str(t) for t in d["tf_set"])
n = len(genes)
idx = {g: i for i, g in enumerate(genes)}

# 1) TRRUST 子图（与 gold_edges 一致）
E = []
with open(TRRUST, encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4:
            tf, tg = p[0], p[1]
            if tf in idx and tg in idx and tf != tg:
                E.append((idx[tf], idx[tg]))
E = sorted(set(E))
assert set(E) == gold, "TRRUST panel edges != gold"

# 2) SCC -> 环状/无环
g = csr_matrix((np.ones(len(E)), ([u for u, v in E], [v for u, v in E])), shape=(n, n))
ncomp, lab = connected_components(g, directed=True, connection="strong")
size = np.bincount(lab)
cyc = {(u, v) for (u, v) in E if lab[u] == lab[v] and size[lab[u]] >= 2}
acy = set(E) - cyc

# 3) 秩百分位（与 3.1 节先验机制验证同口径：全矩阵升序秩 / 元素总数）
flat = np.abs(W).ravel()
N = flat.size
ranks = np.argsort(np.argsort(np.nan_to_num(flat))) / N
pct = np.zeros((n, n))
pct.ravel()[:] = ranks

pc = np.array([pct[e] for e in cyc])
pa = np.array([pct[e] for e in acy])

# 4) 置换检验（全矩阵口径）
rng = np.random.default_rng(0)
allp = np.array([pct[e] for e in E])
isc = np.array([e in cyc for e in E])
obs = allp[isc].mean() - allp[~isc].mean()
perm = np.array([(lambda q: q[isc].mean() - q[~isc].mean())(rng.permutation(allp))
                 for _ in range(2000)])
p_full = float((np.abs(perm) >= abs(obs)).mean())

# 5) 候选空间口径（TF 行 → 全部基因，与表 3 的 AUROC 同口径）
tf_rows = [i for i in range(n) if genes[i] in tf_set]
cand = [(i, j) for i in tf_rows for j in range(n) if j != i]
vals = np.array([abs(W[i, j]) for i, j in cand])
from scipy.stats import rankdata
rk = rankdata(vals) / len(vals)
pct_c = {(i, j): rk[k] for k, (i, j) in enumerate(cand)}

pc_c = np.array([pct_c[e] for e in cyc])
pa_c = np.array([pct_c[e] for e in acy])
obs_c = pc_c.mean() - pa_c.mean()

def auc_sub(es):
    y = np.array([1 if (i, j) in es else 0 for i, j in cand])
    return float(roc_auc_score(y, vals))

rng2 = np.random.default_rng(1)
allp_c = np.array([pct_c[e] for e in E])
perm_c = np.array([(lambda q: q[isc].mean() - q[~isc].mean())(rng2.permutation(allp_c))
                   for _ in range(2000)])
p_cand = float((np.abs(perm_c) >= abs(obs_c)).mean())

rows = [
    ("n_gold_edges", len(E), "TRRUST v2 小鼠边在 567 基因面板上的子图"),
    ("n_scc_nontrivial", int((size >= 2).sum()), "非平凡强连通分量个数"),
    ("n_genes_in_scc", int(size[size >= 2].sum()), "位于强连通分量内的基因数"),
    ("n_cyclic_edges", len(cyc), "环状边（两端点同处一个 SCC）"),
    ("n_acyclic_edges", len(acy), "无环边"),
    ("mean_pct_cyclic_full", round(float(pc.mean()), 4), "全矩阵口径平均秩百分位（环状）"),
    ("mean_pct_acyclic_full", round(float(pa.mean()), 4), "全矩阵口径平均秩百分位（无环）"),
    ("diff_full", round(float(obs), 4), "环状 − 无环"),
    ("perm_p_full", round(p_full, 4), "置换检验（2000 次，双侧）"),
    ("mean_pct_cyclic_cand", round(float(pc_c.mean()), 4), "候选空间口径平均秩百分位（环状）"),
    ("mean_pct_acyclic_cand", round(float(pa_c.mean()), 4), "候选空间口径平均秩百分位（无环）"),
    ("diff_cand", round(float(obs_c), 4), "环状 − 无环"),
    ("perm_p_cand", round(p_cand, 4), "置换检验（2000 次，双侧）"),
    ("auroc_cyclic_cand", round(auc_sub(cyc), 4), "候选空间内环状边恢复 AUROC"),
    ("auroc_acyclic_cand", round(auc_sub(acy), 4), "候选空间内无环边恢复 AUROC"),
]

with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
    f.write("metric,value,说明\n")
    for m, v, s in rows:
        f.write(f"{m},{v},{s}\n")

for m, v, s in rows:
    print(f"{m:26s} {v}")
print("saved:", OUT)
