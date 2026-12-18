# -*- coding: utf-8 -*-
# ======================================================================
# 补充实验 B1：条件分层的独立体内干预验证 + 条件化 CORAL
# （ChatGPT 优先级一第3条、优先级三第7/8条、最推荐实验）
# GSE288733 的 18 个样本在 GEO SOFT 中有完整条件标签：
#   6 组条件 × 3 生物学重复；其中 SA6 = AAV-GFAP 驱动 Ascl1SA6 体内过表达，
#   "SA6+miR124T vs ctrl+miR124T"（同时间点、同载体骨架）构成干净的体内 do(TF=OE) 干预。
# 全部数据在本地，不下载新数据；W 只在源域学习，扰动/条件数据只出现在验证侧。
# ======================================================================
import os, csv, time, importlib.util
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

# 18 个样本按 sorted(mtx) 顺序 = GSM8774075..GSM8774092（文件名自带 GSM 编号）
COND = [
    ("SA6_miR124T", "7d"), ("SA6_miR124T", "7d"), ("SA6_miR124T", "7d"),
    ("ctrl_miR124T", "7d"), ("ctrl_miR124T", "7d"), ("ctrl_miR124T", "7d"),
    ("SA6_noMiR", "50d"), ("SA6_noMiR", "50d"), ("SA6_noMiR", "50d"),
    ("ctrl_miR124T", "50d"), ("ctrl_miR124T", "50d"), ("ctrl_miR124T", "50d"),
    ("SA6_miR124T", "50d"), ("SA6_miR124T", "50d"), ("SA6_miR124T", "50d"),
    ("SA6_noMiR", "7d"), ("SA6_noMiR", "7d"), ("SA6_noMiR", "7d"),
]
GROUPS = sorted(set(COND))

print("[0] 加载 GSE288733 的 18 个样本 ...", flush=True)
Xall, ref = e3.load_t288733(cells_per_sample=400)
ref = [str(x) for x in ref]
print("  Xall", Xall.shape, flush=True)
w = np.load(os.path.join(RES, "exp3_real_weights.npz"), allow_pickle=True)
genes = [str(x) for x in w["genes_GSE288733"]]
gi = {g: i for i, g in enumerate(ref)}
keep = [gi[g] for g in genes if g in gi]
gname = [g for g in genes if g in gi]
Xd = Xall[:, keep].toarray().astype(np.float64)   # 7200 × ~513
print(f"  投影到 {len(gname)} 个共同基因，{Xd.shape[0]} 细胞", flush=True)

blocks = [Xd[i*400:(i+1)*400] for i in range(18)]
cond_data = {g: np.vstack([blocks[k] for k in range(18) if COND[k] == g]) for g in GROUPS}
for g in GROUPS: print(f"    {g}: {cond_data[g].shape}", flush=True)

# 干净对比：同时间点、同 miR124T 骨架，唯一差别是 SA6 过表达
PAIRS = [("7d", ("SA6_miR124T", "7d"), ("ctrl_miR124T", "7d")),
         ("50d", ("SA6_miR124T", "50d"), ("ctrl_miR124T", "50d"))]

def zs(X): return (X - X.mean(0)) / (X.std(0) + 1e-8)

def de_metrics(pred, obs, frac=0.10):
    n = len(obs); k = max(5, int(n * frac))
    order = np.argsort(np.abs(obs))[::-1]
    pos, neg = order[:k], order[-int(n * 0.5):]
    y = [1] * len(pos) + [0] * len(neg)
    s = np.abs(pred)[np.concatenate([pos, neg])]
    return roc_auc_score(y, np.nan_to_num(s, nan=0.0)), float(np.mean(np.sign(pred[pos]) == np.sign(obs[pos])))

# ---------- 1. 实测体内干预响应 ----------
print("\n[1] 实测体内干预响应（SA6 过表达 vs 对照载体）...", flush=True)
OBS = {}
for tag, sa, ct in PAIRS:
    A, B = cond_data[sa], cond_data[ct]
    Z = zs(np.vstack([A, B]))
    OBS[tag] = Z[:len(A)].mean(0) - Z[len(A):].mean(0)
    print(f"  {tag}: |Δobs| mean={np.abs(OBS[tag]).mean():.4f}, "
          f"非零强响应基因={int((np.abs(OBS[tag])>0.3).sum())}", flush=True)

# ---------- 2. 条件化 CORAL：按条件分层对齐 ----------
print("\n[2] 条件化 CORAL（源域 → 各条件，逐条件重新学习 W）...", flush=True)
Xs_raw, genes_s, var_s = e3.load_source_raw()
gsi = {g: i for i, g in enumerate(genes_s)}
ks = [gsi[g] for g in gname if g in gsi]
Xs = Xs_raw[:, ks].toarray().astype(np.float64)
rng = np.random.default_rng(0)
if len(Xs) > 3000: Xs = Xs[rng.choice(len(Xs), 3000, replace=False)]
print(f"  源域表达 {Xs.shape}", flush=True)

t0 = time.time()
W_cond = {}
for g in GROUPS:
    Xt = cond_data[g]
    Xc = e3.coral_align_full(Xs, Xt, epochs=200, lr=1e-2)
    Wc, _ = e3.train_dag(Xc, None, epochs=60, verbose=False)
    W_cond[g] = Wc
    # 与该条件自推参照网络的一致性
    Wr, _ = e3.train_dag(Xt, None, epochs=60, verbose=False)
    sp, jac = e3.consistency_nodiag(Wc, Wr)
    print(f"  {g}: 与条件自推参照 秩相关={sp:.4f} top300-Jaccard={jac:.4f} ({time.time()-t0:.0f}s)", flush=True)

# 已有混合目标域网络
W_mixed = w["WsrcCORAL_GSE288733_seed3"]
W_src = w["Wsrc_GSE288733_seed3"]
W_tgt = w["Wt_GSE288733_seed3"]
NETS = {"no_adapt": W_src, "CORAL_mixed": W_mixed,
        "CORAL_cond_7d_SA6": W_cond[("SA6_miR124T", "7d")],
        "CORAL_cond_7d_ctrl": W_cond[("ctrl_miR124T", "7d")],
        "CORAL_cond_50d_SA6": W_cond[("SA6_miR124T", "50d")],
        "CORAL_cond_50d_ctrl": W_cond[("ctrl_miR124T", "50d")]}

# ---------- 3. 独立体内干预验证：do 预测 vs 实测响应 ----------
print("\n[3] do 预测能否复现体内干预响应 ...", flush=True)
trrust = e2.load_trrust()
tf_up = {g.upper() for g in gname}
cand_tf = [i for i, g in enumerate(gname)
           if g in trrust or g.upper() in {t.upper() for t in trrust}]
if len(cand_tf) > 60: cand_tf = cand_tf[:60]
print(f"  候选可干预 TF/调控因子 {len(cand_tf)} 个", flush=True)

rows = []
for tag, sa, ct in PAIRS:
    obs = OBS[tag]
    Xbase = cond_data[ct]
    for nm, W in NETS.items():
        best = (-9, None, None)
        vals = []
        for i in cand_tf:
            pred = e2.do_shift(W, Xbase, i, mode="oe")
            au, da = de_metrics(pred, obs)
            rho = spearmanr(pred, obs).correlation
            vals.append((au, da, rho))
            if rho > best[0]: best = (rho, i, (au, da))
        aus = [v[0] for v in vals]; das = [v[1] for v in vals]; rhos = [v[2] for v in vals]
        rows.append({"timepoint": tag, "network": nm, "n_tf": len(cand_tf),
                     "best_tf": gname[best[1]] if best[1] is not None else "",
                     "best_spearman": round(float(best[0]), 4),
                     "best_auroc": round(float(best[2][0]), 4) if best[2] else "",
                     "mean_auroc": round(float(np.mean(aus)), 4),
                     "mean_dir_acc": round(float(np.mean(das)), 4),
                     "mean_spearman": round(float(np.nanmean(rhos)), 4)})
        print(f"  {tag} {nm:22s} best={gname[best[1]] if best[1] is not None else '':14s} "
              f"rho={best[0]:.3f} AUROC={np.mean(aus):.3f} dir={np.mean(das):.3f}", flush=True)

with open(os.path.join(RES, "in_vivo_intervention_validation.csv"), "w", newline="", encoding="utf-8") as f:
    wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wtr.writeheader(); wtr.writerows(rows)

# ---------- 4. Systema 式中心化重评（跨时间点的系统性成分） ----------
print("\n[4] 扰动特异性参考中心重评 ...", flush=True)
mean_obs = np.mean([OBS[t] for t, _, _ in PAIRS], axis=0)
sy = []
for nm, W in NETS.items():
    raw, cen = [], []
    for tag, sa, ct in PAIRS:
        obs = OBS[tag]; Xbase = cond_data[ct]
        preds = [e2.do_shift(W, Xbase, i, mode="oe") for i in cand_tf]
        mp = np.mean(preds, axis=0)
        for p in preds:
            raw.append(de_metrics(p, obs)[0])
            cen.append(de_metrics(p - mp, obs - mean_obs)[0])
    sy.append({"network": nm, "raw_auroc": round(np.mean(raw), 4),
               "centered_auroc": round(np.mean(cen), 4),
               "auroc_drop": round(np.mean(raw) - np.mean(cen), 4)})
    print("  ", sy[-1], flush=True)
with open(os.path.join(RES, "in_vivo_systema.csv"), "w", newline="", encoding="utf-8") as f:
    wtr = csv.DictWriter(f, fieldnames=["network", "raw_auroc", "centered_auroc", "auroc_drop"])
    wtr.writeheader(); wtr.writerows(sy)

# ---------- 5. 条件化 CORAL 一致性汇总 ----------
cs = []
for g in GROUPS:
    Wr, _ = e3.train_dag(cond_data[g], None, epochs=60, verbose=False)
    sp_m, jac_m = e3.consistency_nodiag(W_mixed, Wr)
    sp_c, jac_c = e3.consistency_nodiag(W_cond[g], Wr)
    cs.append({"condition": "/".join(g), "mixed_spearman": round(sp_m, 4),
               "conditional_spearman": round(sp_c, 4),
               "mixed_jaccard": round(jac_m, 4), "conditional_jaccard": round(jac_c, 4)})
    print("  ", cs[-1], flush=True)
with open(os.path.join(RES, "conditional_corals.csv"), "w", newline="", encoding="utf-8") as f:
    wtr = csv.DictWriter(f, fieldnames=list(cs[0].keys())); wtr.writeheader(); wtr.writerows(cs)

print("\nIN VIVO VALIDATION DONE", flush=True)
