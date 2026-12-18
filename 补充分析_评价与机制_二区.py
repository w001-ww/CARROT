# -*- coding: utf-8 -*-
# ======================================================================
# 补充分析（回应 ChatGPT 评估 优先级一第2/3条、优先级二第5条、优先级三第9条）
#  A. TF 扰动 vs 非 TF 扰动分组报告 + 95% 置信区间
#  B. Systema 式扰动特异性重评 + 扰动均值基线（检验系统性差异是否抬高指标）
#  C. 生物学机制分析：体内外共享 hub 调控因子 / 共享边 / 核心环保守性
# 全部基于已有真实数据与结果文件，不生成任何合成数据。
# ======================================================================
import os, csv, importlib.util
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as t_dist
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results")
spec = importlib.util.spec_from_file_location("e2", os.path.join(BASE, "实验2_真实数据_do干预验证.py"))
e2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e2)

# ---------------- A. TF vs 非 TF 分组 ----------------
print("[A] TF 与非 TF 扰动分组 ...", flush=True)
df = pd.read_csv(os.path.join(RES, "exp2", "exp2_real_detail.csv"))
k = df[df.dataset == "GSE133344"].copy()
TF_SET = {"AHR", "CEBPB", "EGR1", "JUN"}   # 经典序列特异性转录因子
k["group"] = k.tf.map(lambda x: "TF" if x in TF_SET else "nonTF")

def ci(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2: return (float("nan"), float("nan"))
    se = v.std(ddof=1) / np.sqrt(len(v))
    return (v.mean() - t_dist.ppf(0.975, len(v)-1) * se,
            v.mean() + t_dist.ppf(0.975, len(v)-1) * se)

rows_a = []
for (g, m), sub in k.groupby(["group", "method"]):
    for met in ["dir_acc", "auroc", "spearman"]:
        v = sub[met].dropna().values
        if len(v) == 0: continue
        lo, hi = ci(v)
        rows_a.append({"group": g, "method": m, "metric": met, "n": len(v),
                       "mean": round(v.mean(), 4), "sd": round(v.std(ddof=1), 4) if len(v) > 1 else 0,
                       "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4)})
with open(os.path.join(RES, "exp2", "tf_vs_nontf_ci.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["group", "method", "metric", "n", "mean", "sd", "ci95_lo", "ci95_hi"])
    w.writeheader(); w.writerows(rows_a)
for r in rows_a:
    if r["metric"] in ("dir_acc", "auroc"):
        print(f"  {r['group']:6s} {r['method']:10s} {r['metric']:9s} "
              f"{r['mean']:.4f}±{r['sd']:.4f} CI[{r['ci95_lo']:.4f},{r['ci95_hi']:.4f}] n={r['n']}", flush=True)

# ---------------- B. Systema 式扰动特异性重评 ----------------
print("\n[B] Systema 式扰动特异性中心化 + 扰动均值基线 ...", flush=True)
m = np.load(os.path.join(RES, "exp1", "exp1_model.npz"), allow_pickle=True)
W = m["W"].astype(np.float64); panel = [str(g) for g in m["genes"]]
d = np.load(os.path.join(RES, "exp2", "preprocessed_GSE133344.npz"), allow_pickle=True)
X = d["X"].astype(np.float64); genes_k = [str(g) for g in d["genes"]]
pert = np.array([str(p) for p in d["pert"]])
gi = {g.upper(): i for i, g in enumerate(genes_k)}
shared_pairs = [(g, gi[g.upper()]) for g in panel if g.upper() in gi]
shared = [p[0] for p in shared_pairs]; ps = [panel.index(p[0]) for p in shared_pairs]; ts = [p[1] for p in shared_pairs]
up_names = [g.upper() for g in shared]
ctrl = pert == "NegCtrl"
TFS = sorted(set(pert) - {"NegCtrl"})

def de_metrics(pred, obs, frac=0.10):
    n = len(obs); k = max(5, int(n * frac))
    order = np.argsort(np.abs(obs))[::-1]
    pos, neg = order[:k], order[-int(n * 0.5):]
    y = [1] * len(pos) + [0] * len(neg)
    s = np.abs(pred)[np.concatenate([pos, neg])]
    au = roc_auc_score(y, np.nan_to_num(s, nan=0.0))
    da = float(np.mean(np.sign(pred[pos]) == np.sign(obs[pos])))
    return au, da

rec = {}
rng = np.random.default_rng(0)
for tf in TFS:
    tf = str(tf)
    pl = next((g for g in panel if g.upper() == tf.upper()), None)
    if pl is None: continue
    cells = np.where(pert == tf)[0]
    cs = rng.choice(cells, size=min(400, len(cells)), replace=True)
    c0 = rng.choice(np.where(ctrl)[0], size=min(400, ctrl.sum()), replace=True)
    Xuse = X[np.concatenate([cs, c0])]; n1 = len(cs)
    Z = e2.zscore_cols(Xuse)
    obs = (Z[:n1].mean(0) - Z[n1:].mean(0))[ts]
    Xt = np.zeros((Xuse.shape[0], len(panel))); Xt[:, ps] = Z[:, ts]
    pred = e2.do_shift(W, Xt, panel.index(pl), mode="oe")[ps]
    C = np.nan_to_num(np.corrcoef(Z, rowvar=False), nan=0.0)
    cbase = C[up_names.index(tf.upper()), :]
    rec[tf] = {"obs": obs, "pred": pred, "pearson": cbase}

mean_obs = np.mean([r["obs"] for r in rec.values()], axis=0)
mean_pred = np.mean([r["pred"] for r in rec.values()], axis=0)
mean_pear = np.mean([r["pearson"] for r in rec.values()], axis=0)

def evaluate(pred_fn, mean_vec):
    """raw = 原始指标；centered = 扣除跨扰动平均响应（Systema 式扰动特异性重评）。"""
    aus, das, aus_c, das_c = [], [], [], []
    for tf, r in rec.items():
        obs, pred = r["obs"], pred_fn(tf, r)
        au, da = de_metrics(pred, obs); aus.append(au); das.append(da)
        oc, pc = obs - mean_obs, pred - mean_vec
        au_c, da_c = de_metrics(pc, oc); aus_c.append(au_c); das_c.append(da_c)
    return (np.mean(aus), np.mean(das), np.mean(aus_c), np.mean(das_c))

def f_pred(tf, r): return r["pred"]
def f_pear(tf, r): return r["pearson"]
def f_mean(tf, r): return mean_obs.copy()   # 扰动均值基线：完全不含扰动特异信息

rows_b = []
for name, fn, mv in [("CARROT_do", f_pred, mean_pred),
                     ("Pearson", f_pear, mean_pear),
                     ("perturbation_mean", f_mean, mean_obs)]:
    au, da, au_c, da_c = evaluate(fn, mv)
    rows_b.append({"method": name, "raw_auroc": round(au, 4), "raw_dir_acc": round(da, 4),
                   "centered_auroc": round(au_c, 4), "centered_dir_acc": round(da_c, 4),
                   "auroc_drop": round(au - au_c, 4)})
# 系统性成分强度：各扰动 obs 与 mean_obs 的相关
sysc = [spearmanr(r["obs"], mean_obs).statistic for r in rec.values()]
rows_b.append({"method": "obs_vs_mean_obs_spearman", "raw_auroc": "", "raw_dir_acc": "",
               "centered_auroc": "", "centered_dir_acc": "",
               "auroc_drop": round(float(np.nanmean(sysc)), 4)})
with open(os.path.join(RES, "exp2", "systema_eval.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["method", "raw_auroc", "raw_dir_acc", "centered_auroc", "centered_dir_acc", "auroc_drop"])
    w.writeheader(); w.writerows(rows_b)
for r in rows_b: print("  ", r, flush=True)

# ---------------- C. 体内外机制分析 ----------------
print("\n[C] 体内外共享调控因子与边 ...", flush=True)
d3 = np.load(os.path.join(RES, "exp3_real", "exp3_real_weights.npz"), allow_pickle=True)
g288 = [str(x) for x in d3["genes_GSE288733"]]
Wt = d3["Wt_GSE288733_seed3"]; Wc = d3["WsrcCORAL_GSE288733_seed3"]; Ws = d3["Wsrc_GSE288733_seed3"]

def top_edges(W, k=300):
    A = np.abs(np.nan_to_num(W)).copy(); np.fill_diagonal(A, 0)
    idx = np.argsort(A.ravel())[::-1][:k]
    return set(zip(*np.unravel_index(idx, A.shape)))
E_t, E_c, E_s = top_edges(Wt), top_edges(Wc), top_edges(Ws)

def hub(W, k=15):
    A = np.abs(np.nan_to_num(W)).copy(); np.fill_diagonal(A, 0)
    o = np.argsort(A.sum(1))[::-1][:k]
    return [g288[i] for i in o]
h_t, h_c = hub(Wt), hub(Wc)

# 核心环基因
CORE = ["Pou5f1", "Sox2", "Nanog", "Klf4", "Myc", "Esrrb"]
core_present = [g for g in CORE if g in g288]

def rank_of(W, a, b):
    A = np.abs(np.nan_to_num(W)).copy(); np.fill_diagonal(A, 0)
    flat = np.sort(A.ravel())[::-1]
    return float(np.searchsorted(-flat, -A[g288.index(a), g288.index(b)], side="left") / len(flat))

rows_c = [
    {"item": "top300_shared_Wt_vs_CORAL", "value": round(len(E_t & E_c) / 300, 4),
     "note": f"{len(E_t & E_c)}/300 条体内参照 top 边在 CORAL 网络 top 边中"},
    {"item": "top300_shared_Wt_vs_noadapt", "value": round(len(E_t & E_s) / 300, 4),
     "note": f"{len(E_t & E_s)}/300 条，直接迁移对照"},
    {"item": "hub_top15_overlap", "value": round(len(set(h_t) & set(h_c)) / 15, 4),
     "note": "体内参照与 CORAL 网络 top-15 出度 hub 重叠比例"},
]
with open(os.path.join(RES, "exp3_real", "mechanism_analysis.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["item", "value", "note"]); w.writeheader(); w.writerows(rows_c)
    w.writerow({"item": "hub_Wt_top15", "value": "", "note": ", ".join(h_t)})
    w.writerow({"item": "hub_CORAL_top15", "value": "", "note": ", ".join(h_c)})
    w.writerow({"item": "shared_hubs", "value": "", "note": ", ".join(sorted(set(h_t) & set(h_c)))})
    w.writerow({"item": "core_genes_present", "value": "", "note": ", ".join(core_present)})
for r in rows_c: print("  ", r, flush=True)
print("  体内参照 top-15 hub:", ", ".join(h_t), flush=True)
print("  CORAL 网络 top-15 hub:", ", ".join(h_c), flush=True)
print("  共享 hub:", ", ".join(sorted(set(h_t) & set(h_c))), flush=True)

print("\nALL ANALYSIS DONE", flush=True)
