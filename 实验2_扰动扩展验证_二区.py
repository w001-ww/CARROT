# -*- coding: utf-8 -*-
# ======================================================================
# 补充实验 A：扩大真实扰动 + 严格区分 TF/非 TF（ChatGPT 优先级一第2条）
# 从 GSE133344 原始数据重解析：旧预处理丢弃了 132 个组合扰动、
# 且只用了 15 个面板内单基因扰动中的 10 个。
# 本脚本从原始 mtx 流式提取 15 个单基因 + 9 个"双基因都在面板内"的组合扰动，
# 在训练/验证严格分离（复用实验1 的 W，绝不重训）下评估。
# ======================================================================
import os, csv, gzip, time, importlib.util, collections
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, os.path.join(BASE, path))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
e1 = load("e1", "实验1_时序因果GNN_OT增强_发表级.py")
e2 = load("e2", "实验2_真实数据_do干预验证.py")
pp = load("pp", "实验2_真实数据预处理.py")
RES = os.path.join(BASE, "results", "exp2")
DATA = os.path.join(BASE, "data", "GSE133344")

print("[0] 模型与面板 ...", flush=True)
m = np.load(os.path.join(BASE, "results", "exp1", "exp1_model.npz"), allow_pickle=True)
W = m["W"].astype(np.float64); panel = [str(g) for g in m["genes"]]
up = {g.upper(): g for g in panel}
print("  W", W.shape, "panel", len(panel), flush=True)

# ---------- 1. 解析 guide ----------
print("[1] 解析原始 guide_identity ...", flush=True)
ident = pd.read_csv(os.path.join(DATA, "GSE133344_filtered_cell_identities.csv.gz"))
ident = ident[ident["good_coverage"].astype(str).str.lower().isin(["true", "1"])]
guide2label, combo_guides, single_guides, ctrl_guides = {}, [], [], []
for g in ident["guide_identity"].unique():
    parts = str(g).split("__")[0].split("_")
    real = [p for p in parts if not p.startswith("NegCtrl")]
    if len(real) == 0:
        guide2label[g] = "NegCtrl"; ctrl_guides.append(g)
    elif len(real) == 1 and len(parts) == 2 and real[0].upper() in up:
        guide2label[g] = real[0]; single_guides.append(g)
    elif len(real) == 2 and len(set(real)) == 2 and all(r.upper() in up for r in real):
        lab = "+".join(real)
        guide2label[g] = lab; combo_guides.append(g)
print(f"  单基因扰动 {len(single_guides)}：{sorted(guide2label[g] for g in single_guides)}", flush=True)
print(f"  双基因组合扰动 {len(combo_guides)}：{sorted(guide2label[g] for g in combo_guides)}", flush=True)
print(f"  对照 {len(ctrl_guides)}", flush=True)

chosen = set(single_guides + combo_guides + ctrl_guides)
sub = ident[ident["guide_identity"].isin(chosen)].copy()
sub = pd.concat([x.head(600) for _, x in sub.groupby("guide_identity", sort=False)],
                ignore_index=True)
bc_all = pd.read_csv(os.path.join(DATA, "GSE133344_filtered_barcodes.tsv.gz"),
                     header=None)[0].astype(str).tolist()
bidx = {b: i + 1 for i, b in enumerate(bc_all)}
keep_cells = sorted({bidx[b] for b in sub["cell_barcode"].astype(str) if b in bidx})
print(f"  选中细胞 {len(keep_cells)}", flush=True)

syms = pd.read_csv(os.path.join(DATA, "GSE133344_filtered_genes.tsv.gz"),
                   sep="\t", header=None, names=["ens", "sym"])["sym"].astype(str).tolist()
upi = {s.upper(): i + 1 for i, s in enumerate(syms)}
keep_g = sorted({upi[s.upper()] for s in panel if s.upper() in upi})
keep_gsym = [syms[i - 1] for i in keep_g]
print(f"  面板在 K562 可测 {len(keep_g)} 基因", flush=True)

# ---------- 2. 流式提取表达 ----------
t0 = time.time()
print("[2] 流式扫描原始 mtx（约 3~4 分钟）...", flush=True)
M = pp.stream_mtx_subset(os.path.join(DATA, "GSE133344_filtered_matrix.mtx.gz"),
                         set(keep_g), set(keep_cells),
                         shape_hint=(len(syms), len(bc_all)), tag="EXT")
X = M[keep_g, :][:, keep_cells].T.toarray()
lib = X.sum(1, keepdims=True); lib[lib == 0] = 1.0
Xn = np.log1p(X / lib * 1e4).astype(np.float64)
bsel = [bc_all[c - 1] for c in keep_cells]
lab = sub.set_index("cell_barcode").reindex(bsel)["guide_identity"].astype(str)
pert = np.array([guide2label.get(str(g), "NegCtrl") for g in lab.values], dtype=object)
np.savez_compressed(os.path.join(RES, "preprocessed_GSE133344_extended.npz"),
                    X=Xn.astype(np.float32), genes=np.array(keep_gsym, dtype=object),
                    pert=pert)
print(f"  扩展数据 {Xn.shape}，扰动种类 {len(set(pert))}，耗时 {time.time()-t0:.0f}s", flush=True)

# ---------- 3. 评估 ----------
shared = [g for g in panel if g.upper() in {s.upper() for s in keep_gsym}]
ps = [panel.index(g) for g in shared]
ts = [ [s.upper() for s in keep_gsym].index(g.upper()) for g in shared ]
up_names = [s.upper() for s in keep_gsym]
ctrl = pert == "NegCtrl"
print(f"  共同基因 {len(shared)}", flush=True)

def do_shift_multi(W, Xz, idxs, mode="oe", delta=2.0, n_iter=60):
    X0 = Xz; Xi = X0.copy()
    for i in idxs: Xi[:, i] = (X0[:, i] + delta) if mode == "oe" else 0.0
    for _ in range(n_iter):
        Xi = Xi @ W
        for i in idxs: Xi[:, i] = (X0[:, i] + delta) if mode == "oe" else 0.0
    return (Xi - X0).mean(0)

def de_metrics(pred, obs, frac=0.10):
    n = len(obs); k = max(5, int(n * frac))
    order = np.argsort(np.abs(obs))[::-1]
    pos, neg = order[:k], order[-int(n * 0.5):]
    y = [1] * len(pos) + [0] * len(neg)
    s = np.abs(pred)[np.concatenate([pos, neg])]
    return roc_auc_score(y, np.nan_to_num(s, nan=0.0)), float(np.mean(np.sign(pred[pos]) == np.sign(obs[pos])))

def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)

TFS = {"AHR", "CEBPA", "CEBPB", "EGR1", "JUN"}
rng = np.random.default_rng(0)
rows = []
obs_map, pred_map, base_map = {}, {}, {}
for p in sorted(set(pert)):
    if p == "NegCtrl": continue
    cells = np.where(pert == p)[0]
    if len(cells) < 20: continue
    cs = rng.choice(cells, size=min(400, len(cells)), replace=True)
    c0 = rng.choice(np.where(ctrl)[0], size=min(400, ctrl.sum()), replace=True)
    Xu = Xn[np.concatenate([cs, c0])]; n1 = len(cs)
    Z = zscore(Xu)
    obs = (Z[:n1].mean(0) - Z[n1:].mean(0))[ts]
    Xt = np.zeros((Xu.shape[0], len(panel))); Xt[:, ps] = Z[:, ts]
    names = p.split("+")
    idxs = [panel.index(up[n.upper()]) for n in names]
    pred = do_shift_multi(W, Xt, idxs)[ps]
    C = np.nan_to_num(np.corrcoef(Z, rowvar=False), nan=0.0)
    cbase = np.mean([C[up_names.index(n.upper()), :] for n in names], axis=0)
    au, da = de_metrics(pred, obs)
    au_c, da_c = de_metrics(cbase, obs)
    rho = spearmanr(pred, obs).correlation
    rows.append({"pert": p, "kind": "single" if "+" not in p else "combo",
                 "group": ("TF" if all(n.upper() in TFS for n in names) else "nonTF") if "+" not in p else "combo",
                 "n_cells": len(cells), "auroc": round(au, 4), "dir_acc": round(da, 4),
                 "spearman": round(rho, 4), "pearson_auroc": round(au_c, 4),
                 "pearson_dir_acc": round(da_c, 4)})
    obs_map[p], pred_map[p], base_map[p] = obs, pred, cbase
    print(f"  {p:18s} n={len(cells):4d} AUROC={au:.3f} dir={da:.3f} Pearson={au_c:.3f}", flush=True)

# Systema 式中心化 + 扰动均值基线
mean_obs = np.mean(list(obs_map.values()), axis=0)
mean_pred = np.mean(list(pred_map.values()), axis=0)
sy = []
for name, pm, mv in [("CARROT_do", pred_map, mean_pred), ("Pearson", base_map, None),
                     ("perturbation_mean", {k: mean_obs for k in obs_map}, mean_obs)]:
    aus, centered = [], []
    for k in obs_map:
        au, _ = de_metrics(pm[k], obs_map[k]); aus.append(au)
        au2, _ = de_metrics(pm[k] - (mv if mv is not None else np.mean(list(pm.values()), axis=0)),
                            obs_map[k] - mean_obs); centered.append(au2)
    sy.append({"method": name, "raw_auroc": round(np.mean(aus), 4),
               "centered_auroc": round(np.mean(centered), 4)})
sysrho = np.nanmean([spearmanr(v, mean_obs).statistic for v in obs_map.values()])
sy.append({"method": "obs_vs_mean_obs_spearman", "raw_auroc": "", "centered_auroc": round(float(sysrho), 4)})

# 组合效应：双基因 do vs 两个单基因 do 之和
comb_eff = []
for k in obs_map:
    if "+" not in k: continue
    a, b = k.split("+")
    if a in pred_map and b in pred_map:
        s = pred_map[a] + pred_map[b]
        comb_eff.append({"combo": k,
                         "spearman_dual_do": round(spearmanr(pred_map[k], obs_map[k]).correlation, 4),
                         "spearman_sum_of_singles": round(spearmanr(s, obs_map[k]).correlation, 4),
                         "auroc_dual_do": round(de_metrics(pred_map[k], obs_map[k])[0], 4),
                         "auroc_sum": round(de_metrics(s, obs_map[k])[0], 4)})

# 分组汇总
summary = []
for grp in ["single", "combo", "TF", "nonTF"]:
    v = [r["auroc"] for r in rows if r["kind"] == grp or r["group"] == grp]
    d = [r["dir_acc"] for r in rows if r["kind"] == grp or r["group"] == grp]
    if v:
        summary.append({"group": grp, "n": len(v), "auroc_mean": round(np.mean(v), 4),
                        "auroc_sd": round(np.std(v, ddof=1), 4) if len(v) > 1 else 0,
                        "dir_acc_mean": round(np.mean(d), 4)})

with open(os.path.join(RES, "perturbation_extension.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
with open(os.path.join(RES, "perturbation_extension_summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
with open(os.path.join(RES, "perturbation_extension_systema.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["method", "raw_auroc", "centered_auroc"]); w.writeheader(); w.writerows(sy)
if comb_eff:
    with open(os.path.join(RES, "combo_effect.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comb_eff[0].keys())); w.writeheader(); w.writerows(comb_eff)
print("\n[3] 汇总", flush=True)
for s in summary: print("  ", s, flush=True)
for s in sy: print("  ", s, flush=True)
for s in comb_eff: print("  ", s, flush=True)
print("PERTURBATION EXTENSION DONE", flush=True)
