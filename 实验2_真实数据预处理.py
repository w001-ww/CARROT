# -*- coding: utf-8 -*-
"""
实验2（创新点②）数据预处理（真实数据，无任何合成）
================================================================
两个数据集：
  A) GSE112004（小鼠 pre-B 双命运，MARS-Seq，20 库 × 192 细胞）
     · 行名是 Ensembl ID → 用 mygene.info 映射到基因符号（缓存到本地 csv）
     · 原始 counts → CPM/1e4 + log1p
     · 用标记基因判定每个库的身份（巨噬 / iPSC / pre-B 起始态）
  B) GSE133344（人 K562 CRISPRa，Norman 2019）
     · 解析 guide_identity，挑"单基因扰动 + 对照"
     · 流式解析 mtx（3.37 万基因 × 11 万细胞，362M 非零），
       只保留 实验1 面板基因 × 选中细胞，避免内存爆掉
     · CPM/1e4 + log1p

输出：
  data/GSE112004/ensembl2symbol.csv
  results/exp2/preprocessed_GSE112004.npz
  results/exp2/preprocessed_GSE133344.npz

在 Spyder 中按 F5 运行（首次需联网查 mygene，约 3~8 分钟；
GSE133344 的 mtx 流式过滤约 5~15 分钟）。
"""
import os
import gzip
import json
import time
import numpy as np
import pandas as pd
from scipy import sparse

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "results", "exp2")
os.makedirs(OUT, exist_ok=True)

PANEL_NPZ = os.path.join(BASE, "results", "exp1", "exp1_model.npz")

# 标记基因（小鼠符号）
MARKERS = {
    "macrophage": ["Cebpa", "Csf1r", "Fcgr3", "Adgre1", "Lyz2", "Mafb", "Cebpb"],
    "ipsc": ["Pou5f1", "Sox2", "Nanog", "Klf4", "Esrrb", "Dppa3", "Zfp42", "Tcl1"],
    "preB": ["Cd19", "Pax5", "Vpreb1", "Cd79a", "Ebf1", "Cd79b"],
}


# ----------------------------------------------------------------------
# A. GSE112004
# ----------------------------------------------------------------------
def ensembl_to_symbol(ids, cache_csv, batch=800):
    """mygene.info 批量映射 Ensembl gene ID → symbol，带本地缓存。"""
    cache = {}
    if os.path.exists(cache_csv):
        df = pd.read_csv(cache_csv)
        cache = dict(zip(df["ensembl"], df["symbol"]))
    todo = [i for i in ids if i not in cache]
    if todo:
        import requests
        print(f"  [映射] 需联网查询 {len(todo)} 个 Ensembl ID（mygene.info）...")
        for s in range(0, len(todo), batch):
            chunk = todo[s:s + batch]
            try:
                r = requests.post("https://mygene.info/v3/query",
                                  data={"q": ",".join(chunk),
                                        "scopes": "ensembl.gene",
                                        "fields": "symbol",
                                        "species": "mouse"},
                                  timeout=90)
                hits = r.json()
                if not isinstance(hits, list):
                    hits = [hits]
                for qid, h in zip(chunk, hits):
                    sym = h.get("symbol") if isinstance(h, dict) else None
                    cache[qid] = sym if sym else ""
            except Exception as e:
                print(f"  [警告] 映射批次失败（{type(e).__name__}），跳过该批")
                for qid in chunk:
                    cache[qid] = ""
            print(f"    进度 {min(s + batch, len(todo))}/{len(todo)}")
        pd.DataFrame({"ensembl": list(cache.keys()),
                      "symbol": list(cache.values())}).to_csv(
                          cache_csv, index=False)
    return cache


def preprocess_gse112004():
    print("\n===== A) GSE112004（小鼠 pre-B 双命运）=====")
    d = os.path.join(DATA, "GSE112004")
    files = sorted(f for f in os.listdir(d) if f.endswith(".tsv.gz"))
    print(f"  库数：{len(files)}")

    # 1) 收集 Ensembl ID 并映射
    all_ids = set()
    for f in files:
        with gzip.open(os.path.join(d, f), "rt") as fh:
            fh.readline()
            for line in fh:
                all_ids.add(line.split("\t", 1)[0].split(".")[0])
    all_ids = sorted(all_ids)
    print(f"  基因（Ensembl）去重后：{len(all_ids)}")
    mp = ensembl_to_symbol(all_ids, os.path.join(d, "ensembl2symbol.csv"))
    sym_of = {i: (mp.get(i) or "") for i in all_ids}
    n_ok = sum(1 for v in sym_of.values() if v)
    print(f"  成功映射到符号：{n_ok}/{len(all_ids)}")

    # 2) 逐库读取，构建 细胞 × 基因（符号）矩阵
    frames, lib_names = [], []
    for f in files:
        with gzip.open(os.path.join(d, f), "rt") as fh:
            header = fh.readline().rstrip("\n").split("\t")
            cells = header[1:]
            rows, syms = [], []
            for line in fh:
                p = line.rstrip("\n").split("\t")
                sym = sym_of.get(p[0].split(".")[0], "")
                rows.append(np.asarray(p[1:], dtype=np.float32))
                syms.append(sym if sym else "")
        M = pd.DataFrame(np.vstack(rows), index=syms, columns=cells)
        M = M.loc[M.index != ""]
        # 同一符号多行 → 取表达量最高的一行
        M["_s"] = M.mean(1)
        M = M.sort_values("_s", ascending=False)
        M = M[~M.index.duplicated(keep="first")].drop(columns="_s")
        frames.append(M.T)
        lib_names.append(f.replace("GSE112004_counts.", "").replace(".tsv.gz", ""))
        print(f"    {f}: {len(cells)} 细胞 × {M.shape[0]} 基因")

    genes = sorted(set().union(*[set(f.columns) for f in frames]))
    X = np.zeros((sum(f.shape[0] for f in frames), len(genes)), dtype=np.float32)
    lib_of_cell, cell_names = [], []
    r0 = 0
    for f, lib in zip(frames, lib_names):
        sub = f.reindex(columns=genes, fill_value=0.0).values.astype(np.float32)
        X[r0:r0 + sub.shape[0]] = sub
        lib_of_cell += [lib] * sub.shape[0]
        cell_names += list(f.index)
        r0 += sub.shape[0]
    print(f"  合并矩阵：{X.shape[0]} 细胞 × {X.shape[1]} 基因")

    # 3) CPM/1e4 + log1p
    lib = X.sum(1, keepdims=True)
    lib[lib == 0] = 1.0
    Xn = np.log1p(X / lib * 1e4)

    # 4) 标记基因判定库身份
    gidx = {g: i for i, g in enumerate(genes)}
    lib_arr = np.array(lib_of_cell)
    libs = np.array(lib_names)
    score = {}
    for fate, ms in MARKERS.items():
        have = [gidx[g] for g in ms if g in gidx]
        if not have:
            score[fate] = np.zeros(len(libs))
            continue
        # 每个库的平均表达（该 fate 标记集）
        vals = []
        for L in libs:
            m = lib_arr == L
            vals.append(float(Xn[m][:, have].mean()))
        score[fate] = np.array(vals)
    fate_df = pd.DataFrame(score, index=libs)
    fate_df["top"] = fate_df.idxmax(1)
    print("\n  各库标记基因平均表达（判定身份）：")
    print(fate_df.round(3).to_string())

    np.savez_compressed(
        os.path.join(OUT, "preprocessed_GSE112004.npz"),
        X=Xn, genes=np.array(genes, dtype=object),
        lib=np.array(lib_of_cell, dtype=object),
        cell=np.array(cell_names, dtype=object),
        lib_fate=np.array(fate_df["top"].reindex(libs).values, dtype=object),
    )
    fate_df.round(4).to_csv(os.path.join(OUT, "GSE112004_library_fate.csv"))
    print("  已保存 preprocessed_GSE112004.npz")
    return Xn, genes, lib_arr, fate_df


# ----------------------------------------------------------------------
# B. GSE133344
# ----------------------------------------------------------------------
def parse_guides(ident_csv, panel_genes):
    """挑选：单基因扰动（另一 guide 为 NegCtrl）+ 对照（NegCtrl）。"""
    df = pd.read_csv(ident_csv)
    df = df[df["good_coverage"].astype(str).str.lower().isin(["true", "1"])]
    up = {g.upper(): g for g in panel_genes}

    def split_guide(g):
        left = str(g).split("__")[0]
        parts = left.split("_")
        return parts

    single, ctrl, multi = {}, [], 0
    for g in df["guide_identity"].unique():
        parts = split_guide(g)
        real = [p for p in parts if not p.startswith("NegCtrl")]
        if len(real) == 0:
            ctrl.append(g)
        elif len(real) == 1 and len(parts) == 2:
            single[real[0]] = g
        else:
            multi += 1
    print(f"  guide 解析：单基因扰动 {len(single)} 个｜对照 {len(ctrl)} 个"
          f"｜多基因扰动 {multi} 个（本次不用）")
    cand = {tf: g for tf, g in single.items() if tf in up}
    print(f"  其中 TF 落在实验1面板：{len(cand)} 个 → {sorted(cand)[:15]}")
    return df, cand, ctrl


def stream_mtx_subset(mtx_gz, keep_genes, keep_cells, shape_hint, tag=""):
    """流式读取 MatrixMarket（基因×细胞，coordinate），
    只保留 keep_genes / keep_cells 指定的行列，返回 cells×genes 稀疏矩阵。"""
    gset = set(keep_genes)
    cset = set(keep_cells)
    rows, cols, vals = [], [], []
    t0 = time.time()
    with gzip.open(mtx_gz, "rb") as f:
        # 跳过头部
        for _ in range(3):
            f.readline()
        n_line = 0
        for line in f:
            n_line += 1
            p = line.split()
            if len(p) < 3:
                continue
            gi = int(p[0]); ci = int(p[1])
            if gi in gset and ci in cset:
                rows.append(gi); cols.append(ci); vals.append(float(p[2]))
            if n_line % 20_000_000 == 0:
                print(f"    [{tag}] 已扫描 {n_line/1e6:.0f}M 行，"
                      f"保留 {len(vals)} 条，{time.time()-t0:.0f}s")
    print(f"  [{tag}] 扫描完成 {n_line/1e6:.0f}M 行，保留 {len(vals)} 条非零，"
          f"耗时 {time.time()-t0:.0f}s")
    ng, nc = shape_hint
    M = sparse.coo_matrix((vals, (rows, cols)), shape=(ng, nc)).tocsr()
    return M


def preprocess_gse133344(panel_genes):
    print("\n===== B) GSE133344（人 K562 CRISPRa）=====")
    d = os.path.join(DATA, "GSE133344")
    ident_fp = os.path.join(d, "GSE133344_filtered_cell_identities.csv.gz")
    genes_fp = os.path.join(d, "GSE133344_filtered_genes.tsv.gz")
    mtx_fp = os.path.join(d, "GSE133344_filtered_matrix.mtx.gz")

    # 基因表：Ensembl + symbol
    g = pd.read_csv(genes_fp, sep="\t", header=None, names=["ens", "sym"])
    syms = g["sym"].astype(str).tolist()
    print(f"  基因数 {len(syms)}")

    df, cand, ctrl = parse_guides(ident_fp, panel_genes)
    # 细胞选择：候选扰动 + 对照（每个扰动最多 600 细胞，控制内存）
    chosen_guides = list(cand.values()) + ctrl
    sub = df[df["guide_identity"].isin(chosen_guides)].copy()
    # 每个 guide 最多 600 细胞（控制内存）；不用 groupby.apply（pandas 3 会丢分组列）
    parts = [x.head(600) for _, x in sub.groupby("guide_identity", sort=False)]
    sub = pd.concat(parts, ignore_index=True)
    barcodes = sub["cell_barcode"].astype(str).tolist()
    # mtx 列索引 = barcodes 行号 + 1
    barcode_all = pd.read_csv(os.path.join(d, "GSE133344_filtered_barcodes.tsv.gz"),
                              header=None)[0].astype(str).tolist()
    bidx = {b: i + 1 for i, b in enumerate(barcode_all)}
    keep_cells = sorted({bidx[b] for b in barcodes if b in bidx})
    print(f"  选中细胞 {len(keep_cells)}（{len(sub['guide_identity'].unique())} 个 guide）")

    # 面板基因在 K562 基因表中的索引（大写符号匹配）
    up = {s.upper(): i + 1 for i, s in enumerate(syms)}
    keep_g = sorted({up[s.upper()] for s in panel_genes if s.upper() in up})
    keep_gsym = [syms[i - 1] for i in keep_g]
    print(f"  实验1面板在 K562 中可测：{len(keep_g)}/{len(panel_genes)} 个基因")

    M = stream_mtx_subset(mtx_fp, set(keep_g), set(keep_cells),
                          shape_hint=(len(syms), len(barcode_all)),
                          tag="GSE133344")
    M = M[keep_g, :][:, keep_cells].T.toarray()  # cells × panel genes

    # CPM + log1p
    lib = M.sum(1, keepdims=True); lib[lib == 0] = 1.0
    Xn = np.log1p(M / lib * 1e4)

    # 细胞 → 扰动标签
    bsel = [barcode_all[c - 1] for c in keep_cells]
    lab = sub.set_index("cell_barcode").reindex(bsel)["guide_identity"].astype(str)
    pert = np.array([("-".join(p.split("__")[0].split("_")[:1])
                      if not str(p).startswith("NegCtrl") else "NegCtrl")
                     for p in lab.values], dtype=object)
    np.savez_compressed(
        os.path.join(OUT, "preprocessed_GSE133344.npz"),
        X=Xn.astype(np.float32),
        genes=np.array(keep_gsym, dtype=object),
        pert=np.array(pert, dtype=object),
        guide=np.array(lab.values, dtype=object),
        barcode=np.array(bsel, dtype=object),
    )
    print(f"  已保存 preprocessed_GSE133344.npz（{Xn.shape[0]} 细胞 × {Xn.shape[1]} 基因）")


if __name__ == "__main__":
    X1, genes1, lib1, fate1 = preprocess_gse112004()
    panel = None
    if os.path.exists(PANEL_NPZ):
        d = np.load(PANEL_NPZ, allow_pickle=True)
        panel = [str(g) for g in d["genes"]]
        print(f"\n实验1面板：{len(panel)} 基因（{PANEL_NPZ}）")
    else:
        print("\n[警告] 未找到 results/exp1/exp1_model.npz，"
              "GSE133344 将跳过；请先运行 实验1_真实数据_模型导出.py")
    if panel:
        preprocess_gse133344(panel)
