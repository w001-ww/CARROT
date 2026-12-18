# -*- coding: utf-8 -*-
# ======================================================================
# 严格版体内干预验证：从 CARROT 迁移网络"识别"重要调控因子（预注册），
# 而非事后在候选 TF 中挑最佳，并用置换检验消除多重比较。
#  - 候选池 = 与 B1 相同的 32 个 TRRUST/核心环候选 TF（可干预）
#  - top-k 由 CORAL 迁移网络 W_mixed 的 |W| 出度决定（不看实测响应 → 无选择偏差）
#  - 报告 top-k 的整体性能 + 从 32 个中随机抽 k 个的 2000 次置换 null
#  - 对照：直接迁移网络 W_src 用同一协议
# ======================================================================
import os, csv, importlib.util
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(BASE, path))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
e3 = load("e3real", "实验3_真实数据预处理与运行.py")
e2 = load("e2", "实验2_真实数据_do干预验证.py")
RES = e3.RESULT_DIR

COND = [
    ("SA6_miR124T", "7d"), ("SA6_miR124T", "7d"), ("SA6_miR124T", "7d"),
    ("ctrl_miR124T", "7d"), ("ctrl_miR124T", "7d"), ("ctrl_miR124T", "7d"),
    ("SA6_noMiR", "50d"), ("SA6_noMiR", "50d"), ("SA6_noMiR", "50d"),
    ("ctrl_miR124T", "50d"), ("ctrl_miR124T", "50d"), ("ctrl_miR124T", "50d"),
    ("SA6_miR124T", "50d"), ("SA6_miR124T", "50d"), ("SA6_miR124T", "50d"),
    ("SA6_noMiR", "7d"), ("SA6_noMiR", "7d"), ("SA6_noMiR", "7d"),
]
PAIRS = [("7d", ("SA6_miR124T", "7d"), ("ctrl_miR124T", "7d")),
         ("50d", ("SA6_miR124T", "50d"), ("ctrl_miR124T", "50d"))]

print("[0] 数据 ...", flush=True)
Xall, ref = e3.load_t288733(cells_per_sample=400)
ref = [str(x) for x in ref]
w = np.load(os.path.join(RES, "exp3_real_weights.npz"), allow_pickle=True)
genes = [str(x) for x in w["genes_GSE288733"]]
gi = {g: i for i, g in enumerate(ref)}
keep = [gi[g] for g in genes if g in gi]
gname = [g for g in genes if g in gi]
Xd = Xall[:, keep].toarray().astype(np.float64)
blocks = [Xd[i*400:(i+1)*400] for i in range(18)]
GROUPS = sorted(set(COND))
cond_data = {g: np.vstack([blocks[k] for k in range(18) if COND[k] == g]) for g in GROUPS}
print(f"  {len(gname)} 基因，18 样本 / 6 条件", flush=True)

W_mixed = w["WsrcCORAL_GSE288733_seed3"]
W_src = w["Wsrc_GSE288733_seed3"]

def zs(X): return (X - X.mean(0)) / (X.std(0) + 1e-8)
def de_metrics(pred, obs, frac=0.10):
    n = len(obs); k = max(5, int(n * frac))
    order = np.argsort(np.abs(obs))[::-1]
    pos, neg = order[:k], order[-int(n * 0.5):]
    y = [1] * len(pos) + [0] * len(neg)
    s = np.abs(pred)[np.concatenate([pos, neg])]
    return roc_auc_score(y, np.nan_to_num(s, nan=0.0)), float(np.mean(np.sign(pred[pos]) == np.sign(obs[pos])))

OBS = {}
for tag, sa, ct in PAIRS:
    A, B = cond_data[sa], cond_data[ct]
    Z = zs(np.vstack([A, B]))
    OBS[tag] = Z[:len(A)].mean(0) - Z[len(A):].mean(0)

# 候选池：与 B1 完全相同的 32 个可干预调控因子
trrust = e2.load_trrust()
tset = {t.upper() for t in trrust}
pool = [i for i, g in enumerate(gname) if g in trrust or g.upper() in tset]
if len(pool) > 60: pool = pool[:60]
print(f"  候选池 {len(pool)} 个调控因子", flush=True)

# 预注册：按 CORAL 迁移网络出度排序（不看实测响应）
def outdeg(W):
    A = np.abs(np.nan_to_num(W)).copy(); np.fill_diagonal(A, 0)
    return A.sum(1)
rank_mixed = sorted(pool, key=lambda i: -outdeg(W_mixed)[i])
rank_src = sorted(pool, key=lambda i: -outdeg(W_src)[i])
print("  CORAL 网络 top-10 出度 TF:", [gname[i] for i in rank_mixed[:10]], flush=True)

# 预计算每个候选 TF 的 do 预测指标（4 组：2 时间点 × 2 网络）
METRIC = {}
for tag, sa, ct in PAIRS:
    obs = OBS[tag]; Xbase = cond_data[ct]
    for nm, W in [("CORAL_mixed", W_mixed), ("no_adapt", W_src)]:
        arr = []
        for i in pool:
            pred = e2.do_shift(W, Xbase, i, mode="oe")
            au, da = de_metrics(pred, obs)
            arr.append((au, da, spearmanr(pred, obs).correlation))
        METRIC[(tag, nm)] = np.array(arr)
        print(f"  预计算 {tag} {nm}: 平均 AUROC {np.mean(METRIC[(tag,nm)][:,0]):.4f}", flush=True)

# 置换检验：从 32 个中随机抽 k 个（预注册集合 vs 随机集合）
rng = np.random.default_rng(0)
NPERM = 2000
rows = []
for tag, sa, ct in PAIRS:
    obs_mean = np.mean([OBS[t] for t, _, _ in PAIRS], axis=0)
    for nm, rank in [("CORAL_mixed", rank_mixed), ("no_adapt", rank_src)]:
        M = METRIC[(tag, nm)]
        pool_pos = {p: j for j, p in enumerate(pool)}
        for k in [10, 20]:
            sel = [pool_pos[i] for i in rank[:k]]
            ob = float(M[sel, 0].mean())
            null = np.array([M[rng.choice(len(pool), k, replace=False), 0].mean()
                             for _ in range(NPERM)])
            p = (1 + int((null >= ob).sum())) / (1 + NPERM)
            rows.append({
                "timepoint": tag, "network": nm, "k": k,
                "topk_tfs": ", ".join(gname[i] for i in rank[:k]),
                "topk_mean_auroc": round(ob, 4),
                "topk_mean_dir_acc": round(float(M[sel, 1].mean()), 4),
                "topk_mean_spearman": round(float(np.nanmean(M[sel, 2])), 4),
                "null_mean": round(float(null.mean()), 4),
                "null_sd": round(float(null.std()), 4),
                "perm_p": round(p, 5),
                "n_perm": NPERM})
            print(f"  {tag} {nm:12s} k={k:2d} AUROC={ob:.4f} "
                  f"null={null.mean():.4f}±{null.std():.4f} p={p:.5f}", flush=True)

with open(os.path.join(RES, "preregistered_tf_validation.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print("PREREGISTERED TF VALIDATION DONE", flush=True)
