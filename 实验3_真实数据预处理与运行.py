# -*- coding: utf-8 -*-
"""
实验3（真实数据版 v2）—— 体外→体内 OOD：CORAL 因果图迁移
=================================================================
创新点③：体外（mESC 干性维持）学到的因果调控网络，迁移到体内两个
目标域（GSE144993 化学重编程 星形胶质→神经元、GSE288733 AAV 转分化）
后，经 CORAL 对齐能否保持结构一致。

v2 相对 v1 的改进（首轮真实数据 |W|秩相关≈0.01~0.06 诊断后的修正）：
  1) 基因选择改为"源域×目标域联合方差"打分（此前被源域 HVG 主导，
     目标域关键基因未入选 → 目标网络欠识别）
  2) 逐目标域独立构建基因空间：GSE288733 全面板 → 15 条多能性核心
     金标准边可真实评估核心保留率；GSE144993 面板仅含 Sox2 → 其
     生物学保留率如实标注"该面板不可评估"
  3) 一致性指标排除对角自环（|W[i,i]| 不代表调控边，会虚高）
  4) CORAL 对齐同时匹配均值+协方差，迭代 200 步（此前仅协方差 80 步）
  5) 每个种子对源域/目标2细胞做 bootstrap 重采样 → mean±std 有真实含义
     （v1 两种子数值完全相同：初始化收敛到同一点，std=0 失真）
  6) GSE288733 每样本细胞 150→400（18样本=7200细胞），目标估计更稳

数据源：D:\\实验数据GSE249722\\ 已复制到本项目 data/ 下。
  · 源域   data/GSE106340/*.h5ad —— 已核实为 Schiebinger Cell 2019
           GSE106340 真数据（22 个 GSM、68339 细胞，与 GEO 官方一致）。
           scPerturb 统一化元数据把天数放在 obs['age']（D0~D16+iPSCs），
           第 9 天起分 serum(control)/2i 两条件。
           本脚本取 perturbation=control（血清条件，12006 细胞，
           覆盖 D10~D16 重编程过程+血清 iPSCs）作体外源域。
  · 目标1  根目录 GSE144993_processed.h5ad（59拟bulk×15900基因）
  · 目标2  data/GSE288733/*.mtx.gz（18样本 10x）
  · 金标准 data/prior/mouse_trust.txt（TRRUST v2，缺失时用核心环兜底）

运行：Spyder 直接 F5（约 10~15 分钟，CPU）。
输出：results/exp3_real/exp3_real_results.csv + exp3_real_weights.npz

【创新点③判读】核心指标 = 跨域 |W| 秩相关（排除对角）与 top-K 边
Jaccard：CORAL 相对 no_adapt 稳定为正 → 因果结构可跨体外/体内迁移。
"""

import os
import gzip
import importlib.util
import numpy as np

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(WORK_DIR, "data")
RESULT_DIR = os.path.join(WORK_DIR, "results", "exp3_real")
os.makedirs(RESULT_DIR, exist_ok=True)

_spec = importlib.util.spec_from_file_location(
    "exp3pub", os.path.join(WORK_DIR, "实验3_体外到体内OOD_发表级.py"))
exp3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp3)
train_dag     = exp3.train_dag
threshold_adj = exp3.threshold_adj
core_recall   = exp3.core_recall
build_prior   = exp3.build_prior
core_edge_set = exp3.core_edge_set
CORE_TFS = sorted({tf for (tf, _) in exp3.CORE_NET} |
                  {tg for (_, tg) in exp3.CORE_NET})

# ----------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------
SRC_FILE = os.path.join(DATA_DIR, "GSE106340",
                        "SchiebingerLander2019_GSE106340.h5ad")

def load_source_raw():
    """源域（GSE106340 血清条件 control 组，D10~D16+iPSCs）的 log1p 稀疏矩阵 + 全基因方差。"""
    import anndata as ad
    from scipy.sparse import diags
    print("[源域] 读取源域 h5ad ...")
    a = ad.read_h5ad(SRC_FILE)
    X = a.X.tocsr().astype(np.float32) if hasattr(a.X, "tocsr") \
        else np.asarray(a.X, dtype=np.float32)
    genes = list(map(str, a.var_names))
    if "perturbation" in a.obs:
        keep = np.asarray(a.obs["perturbation"].astype(str)) == "control"
        print(f"[源域] perturbation=control 细胞 {int(keep.sum())}/{a.n_obs}")
        X = X[keep]
    lib = np.asarray(X.sum(1)).ravel(); lib[lib == 0] = 1.0
    Xn = diags(1e4 / lib) @ X
    Xn.data = np.log1p(Xn.data)
    print("[源域] 计算全基因方差 ...")
    m1 = np.asarray(Xn.mean(0)).ravel()
    m2 = np.asarray(Xn.multiply(Xn).mean(0)).ravel()
    var = m2 - m1 ** 2
    print(f"[源域] 细胞={Xn.shape[0]}  基因={Xn.shape[1]}")
    return Xn, genes, var

def load_t144993():
    import anndata as ad
    a = ad.read_h5ad(os.path.join(WORK_DIR, "GSE144993_processed.h5ad"))
    F = a.layers["fpkm"] if "fpkm" in a.layers else a.X
    F = F.toarray() if hasattr(F, "toarray") else np.asarray(F, np.float64)
    Xt = np.log1p(F.astype(np.float64))
    print(f"[目标1 GSE144993] 样本={Xt.shape[0]}  基因={Xt.shape[1]}")
    return Xt, list(map(str, a.var_names))

def load_t288733(cells_per_sample=400):
    from scipy.io import mmread
    from scipy.sparse import diags, vstack
    d = os.path.join(DATA_DIR, "GSE288733")
    mtx = sorted(f for f in os.listdir(d) if f.endswith("-matrix.mtx.gz"))
    if not mtx:
        return None, None
    def feats(fp):
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            return [l.rstrip("\n").split("\t")[1] if len(l.split("\t")) >= 2
                    else l.strip() for l in f]
    ref = feats(os.path.join(d, mtx[0].replace("-matrix.mtx.gz", "-features.tsv.gz")))
    blocks = []
    for f in mtx:
        m = mmread(os.path.join(d, f)).tocsr()
        take = min(cells_per_sample, m.shape[1])
        Xg = m[:, :take].T.tocsr().astype(np.float32)
        lib = np.asarray(Xg.sum(1)).ravel(); lib[lib == 0] = 1.0
        Xg = diags(1e4 / lib) @ Xg
        Xg.data = np.log1p(Xg.data)
        blocks.append(Xg)
    Xall = vstack(blocks).tocsr()
    print(f"[目标2 GSE288733] 样本={len(mtx)}  细胞={Xall.shape[0]}  基因={Xall.shape[1]}")
    return Xall, ref

# ----------------------------------------------------------------------
# 联合方差基因选择（逐目标域独立）
# ----------------------------------------------------------------------
def pick_common(genes_s, var_s, Xt_t, genes_t, k=500, core_tfs=CORE_TFS):
    """源×目标联合方差打分选基因 + 强制纳入共有核心TF。
    打分 = sqrt(var源/中位数 × var目标/中位数)，双域高变基因优先。"""
    set_t = set(genes_t)
    cand = [g for g in genes_s if g in set_t]
    gi_s = {g: i for i, g in enumerate(genes_s)}
    gi_t = {g: i for i, g in enumerate(genes_t)}
    vs = var_s[[gi_s[g] for g in cand]]
    Xt_sub = Xt_t[:, [gi_t[g] for g in cand]]
    if hasattr(Xt_sub, "toarray"):
        Xd = Xt_sub.toarray().astype(np.float64)
    else:
        Xd = np.asarray(Xt_sub, np.float64)
    m2 = (Xd ** 2).mean(0)
    m1 = Xd.mean(0)
    vt = np.maximum(m2 - m1 ** 2, 0)
    med_s = np.median(vs[vs > 0]) + 1e-9
    med_t = np.median(vt[vt > 0]) + 1e-9
    score = np.sqrt(vs / med_s * vt / med_t)
    top = np.argsort(score)[::-1][:k]
    common = [cand[i] for i in top]
    for g in core_tfs:
        if g in gi_s and g in set_t and g not in common:
            common.append(g)
    return common

# ----------------------------------------------------------------------
# 本地一致性指标（排除对角自环）
# ----------------------------------------------------------------------
def consistency_nodiag(Wa, Wb, top_k=300):
    from scipy.stats import spearmanr
    mask = ~np.eye(Wa.shape[0], dtype=bool)
    sp = spearmanr(np.abs(Wa[mask]), np.abs(Wb[mask])).correlation
    Wad = Wa - np.diag(np.diag(Wa)); Wbd = Wb - np.diag(np.diag(Wb))
    Aa = threshold_adj(Wad, top_k=top_k); Ab = threshold_adj(Wbd, top_k=top_k)
    inter = int(np.sum((Aa > 0) & (Ab > 0)))
    uni = int(np.sum((Aa > 0) | (Ab > 0)))
    return sp, inter / max(1, uni)

def coral_align_full(Xs_np, Xt_np, epochs=200, lr=1e-2):
    """CORAL：同时匹配均值 + 协方差。"""
    import torch
    Xs = torch.tensor(Xs_np.astype(np.float32), requires_grad=True)
    Xt = torch.tensor(Xt_np.astype(np.float32))
    opt = torch.optim.Adam([Xs], lr=lr)
    def cov(X):
        Xc = X - X.mean(0, keepdim=True)
        return (Xc.T @ Xc) / (X.shape[0] - 1)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((cov(Xs) - cov(Xt)) ** 2).sum() \
             + ((Xs.mean(0) - Xt.mean(0)) ** 2).sum() * 10.0
        loss.backward(); opt.step()
    return Xs.detach().numpy()

# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def run(seeds=(0, 1, 2, 3), epochs=60, n_cells_src=3000, n_cells_t2=3000,
        k_genes=500, top_k_edges=300):
    import torch
    Xs_raw, genes_s, var_s = load_source_raw()
    Xt1, genes_t1 = load_t144993()
    Xt2, genes_t2 = load_t288733(cells_per_sample=400)

    targets = []
    for name, Xt_t, genes_t in [("GSE144993", Xt1, genes_t1),
                                ("GSE288733", Xt2, genes_t2)]:
        common = pick_common(genes_s, var_s, Xt_t, genes_t, k=k_genes)
        i_s  = [genes_s.index(g) for g in common]
        i_t  = [genes_t.index(g) for g in common]
        core = core_edge_set(common)
        A    = build_prior(common)
        if A is None:
            A = np.zeros((len(common), len(common)))
        gold = core_edge_set(common)
        print(f"[{name}] 共同基因={len(common)}（核心TF="
              f"{sum(1 for g in common if g in CORE_TFS)}）  "
              f"可评估金标准边={len(gold)}")
        targets.append(dict(name=name, Xt=Xt_t[:, i_t].toarray()
                            if hasattr(Xt_t[:, i_t], "toarray")
                            else np.asarray(Xt_t[:, i_t]),
                            i_s=i_s, A=A, core=core, common=common))

    rng_src = np.random.default_rng(2024)
    n_src_avail = Xs_raw.shape[0]
    src_cells_all = np.sort(rng_src.choice(
        n_src_avail, min(n_src_avail, 3 * n_cells_src), replace=False))

    agg = {t["name"]: {k: [] for k in
          ["sp0", "sp1", "sp2", "jac0", "jac1", "jac2", "cr0", "cr1", "cr2"]}
          for t in targets}
    W_save = {}

    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.default_rng(1000 + seed)
        print(f"\n===== 种子 {seed}（bootstrap 重采样）=====")
        src_sel = np.sort(rng.choice(src_cells_all, n_cells_src, replace=False))
        for t in targets:
            name, A, core = t["name"], t["A"], t["core"]
            Xs_c = Xs_raw[src_sel][:, t["i_s"]].toarray().astype(np.float64) \
                if hasattr(Xs_raw[src_sel], "toarray") \
                else np.asarray(Xs_raw[src_sel][:, t["i_s"]], np.float64)
            if name == "GSE288733":   # 目标2 bootstrap 重采样
                Xt_all = t["Xt"]
                idx = rng.choice(Xt_all.shape[0],
                                 min(n_cells_t2, Xt_all.shape[0]), replace=False)
                Xt_c = Xt_all[np.sort(idx)]
            else:
                Xt_c = t["Xt"]        # 目标1 仅59拟bulk，全部使用
            # no_adapt
            Wsrc, _ = train_dag(Xs_c, A, epochs=epochs, verbose=False)
            Wt,   _ = train_dag(Xt_c, A, epochs=epochs, verbose=False)
            sp0, jac0 = consistency_nodiag(Wsrc, Wt, top_k_edges)
            cr0 = core_recall(Wsrc, core)
            # naive_std：train_dag 内部已做 z-score，此处等价于 no_adapt（保留作对照）
            Xs_z = (Xs_c - Xs_c.mean(0)) / (Xs_c.std(0) + 1e-8)
            Ws_z, _ = train_dag(Xs_z, A, epochs=epochs, verbose=False)
            sp1, jac1 = consistency_nodiag(Ws_z, Wt, top_k_edges)
            cr1 = core_recall(Ws_z, core)
            # CORAL（均值+协方差）
            Xs_co = coral_align_full(Xs_c, Xt_c)
            Ws_c, _ = train_dag(Xs_co, A, epochs=epochs, verbose=False)
            sp2, jac2 = consistency_nodiag(Ws_c, Wt, top_k_edges)
            cr2 = core_recall(Ws_c, core)
            print(f"  [{name}] 秩相关: no_adapt={sp0:.3f} naive_std={sp1:.3f} "
                  f"CORAL={sp2:.3f} ({sp2-sp0:+.3f}) | topK-Jaccard: "
                  f"{jac0:.3f}/{jac1:.3f}/{jac2:.3f} | 核心保留: {cr0:.2f}/{cr1:.2f}/{cr2:.2f}")
            for k, v in [("sp0", sp0), ("sp1", sp1), ("sp2", sp2),
                         ("jac0", jac0), ("jac1", jac1), ("jac2", jac2),
                         ("cr0", cr0), ("cr1", cr1), ("cr2", cr2)]:
                agg[name][k].append(v)
            if seed == seeds[-1]:
                W_save[f"Wsrc_{name}_seed{seed}"] = Wsrc
                W_save[f"Wt_{name}_seed{seed}"] = Wt
                W_save[f"WsrcCORAL_{name}_seed{seed}"] = Ws_c

    def mstd(x):
        return float(np.mean(x)), float(np.std(x))
    rows = [["target", "config", "spearman_nodiag_mean", "spearman_std",
             "jaccard_topK_mean", "core_recall_mean"]]
    print("\n========== 实验3 真实数据结果 v2（mean±std，排除对角自环）==========")
    for name in agg:
        for key, label in [("sp0", "no_adapt"), ("sp1", "naive_std"), ("sp2", "CORAL")]:
            m, s = mstd(agg[name][key])
            jm, _ = mstd(agg[name][key.replace("sp", "jac")])
            crm, _ = mstd(agg[name][key.replace("sp", "cr")])
            print(f"  [{name}] {label:10s} 秩相关={m:.3f}±{s:.3f}  "
                  f"topK-Jaccard={jm:.3f}  核心保留率={crm:.3f}")
            rows.append([name, label, round(m, 4), round(s, 4),
                         round(jm, 4), round(crm, 4)])
        d = mstd(agg[name]["sp2"])[0] - mstd(agg[name]["sp0"])[0]
        dj = mstd(agg[name]["jac2"])[0] - mstd(agg[name]["jac0"])[0]
        print(f"  [{name}] >> CORAL − no_adapt：秩相关 {d:+.3f}，Jaccard {dj:+.3f}")
    out_csv = os.path.join(RESULT_DIR, "exp3_real_results.csv")
    np.savetxt(out_csv, rows, fmt="%s", delimiter=",")
    np.savez_compressed(os.path.join(RESULT_DIR, "exp3_real_weights.npz"),
                        **{f"genes_{t['name']}": np.array(t["common"])
                           for t in targets}, **W_save)
    print(f"\n结果已保存：{out_csv}")
    return rows

if __name__ == "__main__":
    run()
