# -*- coding: utf-8 -*-
"""
实验2（创新点②）：反事实扰动一致性 —— 复用实验1 模型，真实数据验证
================================================================
严格遵循"第二个实验应用第一个实验的模型与训练集"：
  · 模型：results/exp1/exp1_model.npz 里的 W（实验1 在 GSE106340 上训练的有向无环因果图）
  · 训练集：同一文件里的 Xz（实验1 的训练表达，标准化）——只在需要基线状态时使用
  · 干预：在线性 SEM 上做 do(TF = 过表达)，沿因果图传播到多跳下游

两个真实验证集：
  A) GSE112004（小鼠 pre-B 双命运）
     细胞级标记打分定义终末态：巨噬细胞（Cebpa/Csf1r/Lyz2… 高）vs iPSC（Pou5f1/Sox2/Nanog… 高）
     实测 Δobs = 均值(iPSC) − 均值(巨噬)；预测 do(Cebpa↑) 应给出 −Δobs 方向，
     do(OSKM↑) 应给出 +Δobs 方向。
  B) GSE133344（人 K562 CRISPRa，Norman 2019）
     每个单基因 CRISPRa 扰动：实测 Δobs = 均值(扰动) − 均值(NegCtrl)；
     预测 do(TF↑)，在 TF 的 TRRUST 直接靶点上比对方向。

指标（全部在"实验1面板 ∩ 目标数据"的共同基因上计算）：
  · Spearman(预测位移, 实测位移)      —— 全局一致性
  · 直接靶方向准确率（TRRUST 靶）     —— 因果方向能力（相关性方法无法区分直接/间接）
  · 直接靶 AUROC（|预测| 排序）        —— 排序能力
基线：Pearson 关联（同数据）+ GENIE3 风格随机森林（子集）

运行：Spyder 按 F5（约 5~10 分钟）
输出：results/exp2/exp2_real_results.csv、exp2_real_detail.csv
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "results", "exp2")
os.makedirs(RES, exist_ok=True)
# 常量列做相关系数会产生 0/0（后续已 nan_to_num），这里只静音警告
np.seterr(invalid="ignore", divide="ignore")

MODEL_NPZ = os.path.join(BASE, "results", "exp1", "exp1_model.npz")
TRRUST = os.path.join(BASE, "data", "prior", "mouse_trust.txt")

MAC_MARKERS = ["Cebpa", "Csf1r", "Fcgr3", "Adgre1", "Lyz2", "Mafb", "Cebpb"]
IPS_MARKERS = ["Pou5f1", "Sox2", "Nanog", "Klf4", "Esrrb", "Dppa3", "Zfp42", "Tcl1"]
PLURI_TFS = ["Pou5f1", "Sox2", "Klf4", "Myc", "Nanog", "Esrrb"]

SEEDS = [0, 1, 2]


# ----------------------------------------------------------------------
# 基础工具
# ----------------------------------------------------------------------
def load_trrust():
    m = {}
    if os.path.exists(TRRUST):
        with open(TRRUST, encoding="utf-8", errors="ignore") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3 and p[0].strip() and p[1].strip():
                    m.setdefault(p[0].strip(), set()).add(p[1].strip())
    return m


def do_shift(W, Xz, idx, mode="oe", delta=2.0, n_iter=60):
    """线性 SEM 上的 do-干预：固定被干预基因，迭代传播至均衡，返回平均位移。"""
    X0 = Xz
    Xint = X0.copy()
    Xint[:, idx] = (X0[:, idx] + delta) if mode == "oe" else 0.0
    for _ in range(n_iter):
        Xint = Xint @ W
        Xint[:, idx] = (X0[:, idx] + delta) if mode == "oe" else 0.0
    return (Xint - X0).mean(0)


def zscore_cols(X, mask=None):
    Z = X.astype(np.float64).copy()
    ref = Z if mask is None else Z[mask]
    mu = ref.mean(0)
    sd = ref.std(0) + 1e-8
    return (Z - mu) / sd


def dir_acc(pred, obs, gold_idx, thr=0.5):
    """在 TRRUST 直接靶点（且实测变化显著）上比对方向。"""
    idx = [t for t in gold_idx if abs(obs[t]) > thr]
    if len(idx) < 3:
        idx = list(gold_idx)
    if not idx:
        return np.nan, 0
    return float(np.mean(np.sign(pred[idx]) == np.sign(obs[idx]))), len(idx)


def auroc_gold(score, gold_idx, n_genes, rng):
    gold = set(gold_idx)
    if len(gold) < 3:
        return np.nan
    score = np.nan_to_num(np.asarray(score, dtype=float), nan=0.0,
                          posinf=0.0, neginf=0.0)
    y, s = [], []
    for t in gold:
        y.append(1); s.append(abs(score[t]))
    neg_pool = [t for t in range(n_genes) if t not in gold]
    negs = rng.choice(neg_pool, size=min(len(gold), len(neg_pool)), replace=False)
    for t in negs:
        y.append(0); s.append(abs(score[t]))
    return roc_auc_score(y, s)


def rf_edge_scores(Z, target_genes, n_estimators=8, seed=0, n_jobs=1):
    """GENIE3 风格：对指定靶基因拟合随机森林，返回 (谁→该靶) 重要性矩阵。
    n_jobs=1 避免每次 fit 重复创建进程池（Windows 上极慢且吃内存）。"""
    from sklearn.ensemble import RandomForestRegressor
    n = Z.shape[1]
    S = np.zeros((n, n))
    for t in target_genes:
        rf = RandomForestRegressor(n_estimators=n_estimators, n_jobs=n_jobs,
                                   random_state=seed)
        rf.fit(np.delete(Z, t, axis=1), Z[:, t])
        S[np.arange(n) != t, t] = rf.feature_importances_
    return S


# ----------------------------------------------------------------------
# A) GSE112004
# ----------------------------------------------------------------------
def eval_gse112004(W, panel_genes, tf_set, trrust, seeds=SEEDS):
    print("\n===== A) GSE112004：双命运反事实一致性 =====")
    d = np.load(os.path.join(RES, "preprocessed_GSE112004.npz"), allow_pickle=True)
    X = d["X"]                     # float32，cells × 27869（约 430 MB）
    genes = [str(g) for g in d["genes"]]
    gi = {g: i for i, g in enumerate(genes)}

    def score_set(ms):
        idx = [gi[g] for g in ms if g in gi]
        Z = (X[:, idx] - X[:, idx].mean(0)) / (X[:, idx].std(0) + 1e-8)
        return Z.mean(1)

    s_mac, s_ips = score_set(MAC_MARKERS), score_set(IPS_MARKERS)
    TH = 1.0
    m_mac = (s_mac > TH) & (s_mac > s_ips)
    m_ips = (s_ips > TH) & (s_ips > s_mac)
    print(f"  终末态细胞（标记分 > {TH}）：巨噬 {m_mac.sum()}｜iPSC {m_ips.sum()}")

    # 共同基因（后续全部计算只在共同基因空间内，避免 2.8 万基因的巨型相关矩阵）
    shared = [g for g in panel_genes if g in gi]
    ps = [panel_genes.index(g) for g in shared]
    ts = [gi[g] for g in shared]
    pos = {g: k for k, g in enumerate(shared)}
    Xshare = X[:, ts].astype(np.float64)
    print(f"  实验1面板 ∩ GSE112004：{len(shared)} 个共同基因")

    rows, detail = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        # 细胞 bootstrap（组内重采样）
        sel_mac = rng.choice(np.where(m_mac)[0], size=int(m_mac.sum()), replace=True)
        sel_ips = rng.choice(np.where(m_ips)[0], size=int(m_ips.sum()), replace=True)
        Xuse = Xshare[np.concatenate([sel_mac, sel_ips])]
        nm = len(sel_mac)
        Z = zscore_cols(Xuse)                       # cells × 546（共同基因空间）
        obs = Z[nm:].mean(0) - Z[:nm].mean(0)       # iPSC − 巨噬

        C = np.corrcoef(Z, rowvar=False)            # 546×546，很快
        C = np.nan_to_num(C, nan=0.0)

        for tf in PLURI_TFS + ["Cebpa"]:
            if tf not in pos:
                continue
            pi = panel_genes.index(tf)
            # 目标数据状态映射到面板空间（未测基因置 0 = 均值）
            Xt = np.zeros((Xuse.shape[0], len(panel_genes)))
            Xt[:, ps] = Z
            pred = do_shift(W, Xt, pi, mode="oe", delta=2.0)[ps]
            tgt = -obs if tf == "Cebpa" else obs       # Cebpa↑ 驱动巨噬 = −Δobs
            rho = spearmanr(pred, tgt).correlation
            gold = [pos[g] for g in trrust.get(tf, set()) if g in pos]
            da, nda = dir_acc(pred, tgt, gold)
            au = auroc_gold(pred, gold, len(shared), rng)
            # 基线 1：Pearson 关联（同数据：TF 与各基因相关）
            cbase = C[pos[tf], :]
            rho_c = spearmanr(cbase, tgt).correlation
            da_c, _ = dir_acc(cbase, tgt, gold)
            au_c = auroc_gold(cbase, gold, len(shared), rng)
            rows.append(["GSE112004", tf, seed, "ours_do", rho, da, au, nda])
            rows.append(["GSE112004", tf, seed, "pearson", rho_c, da_c, au_c, nda])
            detail.append(dict(tf=tf, seed=seed, n_mac=int(m_mac.sum()),
                               n_ips=int(m_ips.sum()), n_shared=len(shared)))

        # GENIE3 风格 RF 基线（一次，抽样靶基因 + 全部金标准靶）
        gold_all = set()
        for tf in PLURI_TFS + ["Cebpa"]:
            for g in trrust.get(tf, set()):
                if g in pos:
                    gold_all.add(pos[g])
        tgs = sorted(gold_all | set(rng.choice(len(shared),
                                              size=min(60, len(shared)),
                                              replace=False).tolist()))
        print(f"  [RF 基线] 对 {len(tgs)} 个靶基因拟合随机森林（seed={seed}）...")
        S_rf = rf_edge_scores(Z, tgs, seed=seed)
        for tf in PLURI_TFS + ["Cebpa"]:
            if tf not in pos:
                continue
            tgtv = -obs if tf == "Cebpa" else obs
            gold = [pos[g] for g in trrust.get(tf, set()) if g in pos]
            s_rf = S_rf[pos[tf], :]
            rho_r = spearmanr(s_rf, tgtv).correlation
            au_r = auroc_gold(s_rf, gold, len(shared), rng)
            rows.append(["GSE112004", tf, seed, "RF-GRN", rho_r, np.nan, au_r,
                         len(gold)])

    df = pd.DataFrame(rows, columns=["dataset", "tf", "seed", "method",
                                     "spearman", "dir_acc", "auroc", "n_gold"])
    agg = df.groupby(["dataset", "method"])[["spearman", "dir_acc", "auroc"]] \
            .agg(["mean", "std"]).round(3)
    print("\n  [GSE112004 汇总 mean±std]")
    print(agg.to_string())
    return df, detail


# ----------------------------------------------------------------------
# B) GSE133344
# ----------------------------------------------------------------------
def eval_gse133344(W, panel_genes, tf_set, trrust, seeds=SEEDS,
                   min_cells=30, min_gold=3):
    print("\n===== B) GSE133344：CRISPRa 反事实一致性 =====")
    fp = os.path.join(RES, "preprocessed_GSE133344.npz")
    if not os.path.exists(fp):
        print("  [跳过] 未找到 preprocessed_GSE133344.npz")
        return pd.DataFrame(), {}
    d = np.load(fp, allow_pickle=True)
    X = d["X"].astype(np.float64)
    genes = [str(g) for g in d["genes"]]
    pert = np.array([str(p) for p in d["pert"]])
    gi = {g.upper(): i for i, g in enumerate(genes)}
    print(f"  K562 数据：{X.shape[0]} 细胞 × {X.shape[1]} 基因；"
          f"扰动种类 {len(set(pert))}")

    # 共同基因（人类大写 ↔ 小鼠符号）
    shared_pairs = [(g, gi[g.upper()]) for g in panel_genes if g.upper() in gi]
    shared = [p[0] for p in shared_pairs]
    ps = [panel_genes.index(p[0]) for p in shared_pairs]
    ts = [p[1] for p in shared_pairs]
    print(f"  实验1面板 ∩ K562：{len(shared)} 个共同基因")

    ctrl = pert == "NegCtrl"
    if ctrl.sum() < 30:
        print("  [跳过] 对照细胞不足")
        return pd.DataFrame(), {}
    # 候选扰动 TF：只要 TF 在实验1面板内、细胞数足够（金标准可能为空，用 DE 评价）
    cand = []
    for tf in sorted(set(pert)):
        if tf == "NegCtrl":
            continue
        n = int((pert == tf).sum())
        pl = next((g for g in panel_genes if g.upper() == tf.upper()), None)
        if n >= min_cells and pl is not None:
            gold = [k for k, g in enumerate(shared) if g in trrust.get(tf, set())]
            cand.append((tf, pl, len(gold), n))
    print(f"  可用扰动：{len(cand)} 个（≥{min_cells} 细胞且 TF 在面板内）")
    for c in cand:
        print(f"    {c[0]}: 细胞 {c[3]}，TRRUST 靶在共同基因 {c[2]}")

    def de_metrics(pred, obs, frac=0.10):
        """以实测强差异基因（|obs| 前 10%）为正例，评价预测排序与方向。"""
        n = len(obs)
        k = max(5, int(n * frac))
        order = np.argsort(np.abs(obs))[::-1]
        pos = order[:k]
        neg = order[-int(n * 0.5):]
        y = [1] * len(pos) + [0] * len(neg)
        s = np.abs(pred)[np.concatenate([pos, neg])]
        au = roc_auc_score(y, np.nan_to_num(s, nan=0.0))
        da = float(np.mean(np.sign(pred[pos]) == np.sign(obs[pos])))
        return au, da, k

    rows = []
    up_names = [g.upper() for g in shared]
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for tf, pl, ngold, _ in cand:
            cells = np.where(pert == tf)[0]
            cs = rng.choice(cells, size=min(400, len(cells)), replace=True)
            c0 = rng.choice(np.where(ctrl)[0], size=min(400, ctrl.sum()),
                            replace=True)
            Xuse = X[np.concatenate([cs, c0])]
            n1 = len(cs)
            Z = zscore_cols(Xuse)
            obs = (Z[:n1].mean(0) - Z[n1:].mean(0))[ts]

            Xt = np.zeros((Xuse.shape[0], len(panel_genes)))
            Xt[:, ps] = Z[:, ts]
            pi = panel_genes.index(pl)
            pred = do_shift(W, Xt, pi, mode="oe")[ps]
            rho = spearmanr(pred, obs).correlation
            au, da, k_de = de_metrics(pred, obs)

            # Pearson 基线（同数据 TF 与各基因的相关；过表达方向=相关方向）
            C = np.nan_to_num(np.corrcoef(Z, rowvar=False), nan=0.0)
            cbase = C[up_names.index(tf.upper()), :]
            au_c, da_c, _ = de_metrics(cbase, obs)
            rows.append(["GSE133344", tf, seed, "ours_do", rho, da, au, ngold])
            rows.append(["GSE133344", tf, seed, "pearson",
                         spearmanr(cbase, obs).correlation, da_c, au_c, ngold])
        # RF 基线
        if cand:
            tgs = sorted(set(rng.choice(len(shared), size=min(80, len(shared)),
                                        replace=False).tolist()))
            print(f"  [RF 基线] {len(tgs)} 个靶基因（seed={seed}）...")
            Xrf = X[rng.choice(len(X), size=min(3000, len(X)), replace=False)]
            Zrf_full = zscore_cols(Xrf)
            S_rf = rf_edge_scores(Zrf_full[:, ts], tgs, seed=seed)
            for tf, pl, ngold, _ in cand:
                cells = np.where(pert == tf)[0]
                cs = rng.choice(cells, size=min(400, len(cells)), replace=False)
                c0 = rng.choice(np.where(ctrl)[0], size=min(400, ctrl.sum()),
                                replace=False)
                Xuse = X[np.concatenate([cs, c0])]
                n1 = len(cs); Z = zscore_cols(Xuse)
                obs = (Z[:n1].mean(0) - Z[n1:].mean(0))[ts]
                ti = up_names.index(tf.upper())
                s_rf = S_rf[ti, :]
                au_r, _, _ = de_metrics(s_rf, obs)
                rows.append(["GSE133344", tf, seed, "RF-GRN",
                             spearmanr(s_rf, obs).correlation, np.nan, au_r,
                             ngold])

    df = pd.DataFrame(rows, columns=["dataset", "tf", "seed", "method",
                                     "spearman", "dir_acc", "auroc", "n_gold"])
    if len(df):
        agg = df.groupby(["dataset", "method"])[["spearman", "dir_acc", "auroc"]] \
                .agg(["mean", "std"]).round(3)
        print("\n  [GSE133344 汇总 mean±std]")
        print(agg.to_string())
    return df, {"n_cand": len(cand), "n_shared": len(shared)}


if __name__ == "__main__":
    m = np.load(MODEL_NPZ, allow_pickle=True)
    W = m["W"].astype(np.float64)
    panel = [str(g) for g in m["genes"]]
    tf_set = [str(g) for g in m["tf_set"]]
    print(f"实验1模型：{W.shape[0]}×{W.shape[1]} 基因面板，"
          f"非零边 {int((np.abs(W) > 1e-6).sum())}")
    print(json.loads(str(m["metrics"])))
    trrust = load_trrust()
    df1, _ = eval_gse112004(W, panel, tf_set, trrust)
    df2, _ = eval_gse133344(W, panel, tf_set, trrust)
    all_df = pd.concat([df1, df2], ignore_index=True)
    all_df.to_csv(os.path.join(RES, "exp2_real_detail.csv"), index=False)
    agg = all_df.groupby(["dataset", "method"])[["spearman", "dir_acc", "auroc"]] \
                .agg(["mean", "std"]).reset_index()
    agg.to_csv(os.path.join(RES, "exp2_real_results.csv"), index=False)
    print("\n已保存 results/exp2/exp2_real_results.csv 与 exp2_real_detail.csv")
