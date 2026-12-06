# -*- coding: utf-8 -*-
"""
实验1（创新点①）：真实数据训练 + 模型导出
================================================================
用途
  1) 在真实数据 GSE106340（MEF→iPSC 16 天时序）+ TRRUST v2 上训练有向无环因果图；
  2) 按 BEELINE 式协议评估（TF 限定候选空间、TRRUST 独立金标准）；
  3) 导出模型产物 results/exp1/exp1_model.npz —— 供实验2 直接复用
     （W 因果矩阵、基因面板、训练用标准化表达矩阵、TRRUST TF 集合）。

数据（全部真实，无任何合成成分）
  · data/GSE106340/SchiebingerLander2019_GSE106340.h5ad
  · data/prior/mouse_trust.txt（TRRUST v2，7057 条文献整理调控边）

在 Spyder 中打开按 F5 即可运行（约 6~10 分钟，CPU）。
"""
import os
import sys
import json
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "exp1pub", os.path.join(BASE, "实验1_时序因果GNN_OT增强_发表级.py"))
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)

from sklearn.metrics import roc_auc_score

OUT = os.path.join(BASE, "results", "exp1")
os.makedirs(OUT, exist_ok=True)


def main(epochs=None, use_ot=True):
    print("========== 实验1：真实数据训练 + 模型导出 ==========")
    # ---------- 1) 载入真实数据 ----------
    X, genes, obs, _ = e1.load_gse106340()
    Xh, genes_h, tf_set = e1.build_trrust_panel(X, genes)
    A_prior = e1.build_prior(genes_h)
    gold = e1.gold_edges(genes_h)
    n = len(genes_h)
    tf_rows = [i for i in range(n) if genes_h[i] in tf_set]
    cand = [(i, j) for i in tf_rows for j in range(n) if j != i]
    n_pos = sum(1 for (i, j) in cand if (i, j) in gold)
    print(f"  [面板] {n} 基因（TRRUST TF {len(tf_rows)} 个）｜金标准 {len(gold)} 条"
          f"｜候选 TF→基因 {len(cand)} 对（真边 {n_pos}）")

    # ---------- 2) OT 虚拟细胞增强 + 训练 ----------
    day = np.asarray(obs["day"])
    Xaug = e1.ot_augment(Xh, day) if use_ot else Xh
    print(f"  [OT] 真实细胞 {Xh.shape[0]} → 增强后 {Xaug.shape[0]}")
    W, Xz = e1.train_dag(Xaug, A_prior, epochs=epochs, verbose=True)

    # ---------- 3) 评估（TF 限定候选空间） ----------
    def auc_of(Wm, pairs=None):
        ps = cand if pairs is None else pairs
        y = np.array([1 if (i, j) in gold else 0 for (i, j) in ps])
        s = np.array([abs(Wm[i, j]) for (i, j) in ps])
        return roc_auc_score(y, np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0))

    a_ours = auc_of(W)
    C = np.abs(np.corrcoef(Xh, rowvar=False))
    np.fill_diagonal(C, 0)
    a_pear = auc_of(C)
    W_np, _ = e1.train_dag(Xh, None, epochs=epochs, verbose=False)
    a_van = auc_of(W_np)

    rng = np.random.default_rng(0)
    tg_all = sorted({j for (_i, j) in cand})
    rf_tg = set(rng.choice(tg_all, size=min(100, len(tg_all)),
                           replace=False).tolist())
    cand_sub = [(i, j) for (i, j) in cand if j in rf_tg]
    S_rf = np.zeros_like(W)
    from sklearn.ensemble import RandomForestRegressor
    for t in sorted(rf_tg):
        rf = RandomForestRegressor(n_estimators=10, n_jobs=-1, random_state=0)
        rf.fit(np.delete(Xh, t, axis=1), Xh[:, t])
        S_rf[np.arange(n) != t, t] = rf.feature_importances_
    a_rf = auc_of(S_rf, cand_sub)
    a_ours_s, a_van_s, a_pear_s = (auc_of(W, cand_sub), auc_of(W_np, cand_sub),
                                   auc_of(C, cand_sub))

    print("\n---------- 实验1 结果（真实数据，TRRUST 独立金标准）----------")
    print(f"  ours（先验+OT 有向无环） = {a_ours:.3f} ｜ 子集 {a_ours_s:.3f}")
    print(f"  vanilla NOTEARS（无先验） = {a_van:.3f} ｜ 子集 {a_van_s:.3f}")
    print(f"  Pearson（无向）           = {a_pear:.3f} ｜ 子集 {a_pear_s:.3f}")
    print(f"  RF-GRN（无向，仅子集）    = {a_rf:.3f}（{len(rf_tg)} 靶基因）")

    # ---------- 4) 导出模型产物（供实验2） ----------
    np.savez_compressed(
        os.path.join(OUT, "exp1_model.npz"),
        W=W.astype(np.float32),
        genes=np.array(genes_h, dtype=object),
        Xz=Xz.astype(np.float32),
        tf_set=np.array(sorted(tf_set), dtype=object),
        gold=np.array(sorted(gold), dtype=np.int32),
        prior=np.array(np.argwhere(A_prior > 0), dtype=np.int32),
        metrics=json.dumps({"ours": a_ours, "vanilla": a_van,
                            "pearson": a_pear, "rf": a_rf,
                            "n_genes": n, "n_tf": len(tf_rows),
                            "n_gold": len(gold), "n_cand": len(cand)}),
    )
    print(f"\n  模型已导出：{os.path.join(OUT, 'exp1_model.npz')}")
    print("========== 实验1 完成 ==========")
    return {"ours": a_ours, "vanilla": a_van, "pearson": a_pear, "rf": a_rf}


if __name__ == "__main__":
    main()
