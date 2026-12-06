# CARROT: Causal Analysis of Reprogramming with Optimal Transport and Transfer

Causal gene regulatory network (GRN) learning from single-cell reprogramming data,
with optimal-transport (OT) virtual-cell augmentation, interventional (do-)
counterfactual validation, and in-vitro-to-in-vivo transfer via CORAL alignment.

Companion code for the manuscript submitted to *Bioinformatics*.
All results are produced from **real public data only** — no synthetic data is used
in any main result.

## Pipeline

```
GSE106340 (in-vitro, training) ──► soft-prior temporal DAG (W)  [Experiment 1]
                                        │
              ┌─────────────────────────┤  same W + training set, no retraining
              ▼                         ▼
   do-interventions              CORAL alignment
   vs CRISPRa Perturb-seq        in-vitro → in-vivo
   (GSE112004, GSE133344)        (GSE144993, GSE288733)
   [Experiment 2]                [Experiment 3]
```

## Repository structure

```
├── 实验1_真实数据_模型导出.py        # Exp 1: train DAG on GSE106340, export model (W + training set)
├── 实验1_时序因果GNN_OT增强_发表级.py # Exp 1: core module (NOTEARS-ALM, OT augmentation, evaluation)
├── 实验1_OT稀疏检验_真实数据.py      # Exp 1: sparse-regime OT augmentation test (30 cells / time point)
├── 实验2_真实数据预处理.py           # Exp 2: preprocess GSE112004 + GSE133344
├── 实验2_真实数据_do干预验证.py      # Exp 2: do-intervention validation (reuses Exp 1 model, no retraining)
├── 实验3_真实数据预处理与运行.py     # Exp 3: preprocess + in-vitro→in-vivo transfer (CORAL vs no_adapt vs naive_std)
├── 绘图_Figure1_方法总览.py           # Figure 1: graphical overview of the CARROT pipeline
├── 绘图_Figure2_Figure3.py           # Figures 2–3
├── 实验3_绘图Figure4.py              # Figure 4
└── results/                          # result tables (CSV) + model (npz) + figures (PNG/PDF)
```

## Data (download before running)

Scripts read data from `./data/` (created next to the scripts). Layout and sources:

| Path | Content | Source |
|---|---|---|
| `data/GSE106340/` | mESC reprogramming time course (h5ad) | GEO **GSE106340** (Schiebinger et al., *Cell* 2019) |
| `data/GSE112004/` | mouse pre-B dual-fate Perturb-seq (raw counts, Ensembl IDs) | GEO **GSE112004** |
| `data/GSE133344/` | K562 CRISPRa Perturb-seq (mtx + barcodes/features) | GEO **GSE133344** (Norman et al., *Science* 2019) |
| `data/GSE144993/` | in-vivo chemical reprogramming → neuron | GEO **GSE144993** |
| `data/GSE288733/` | in-vivo AAV transdifferentiation (10x) | GEO **GSE288733** |
| `data/prior/mouse_trust.txt` | TRRUST v2 mouse regulatory interactions (7,057 edges) | https://www.grnpedia.org/trrust/data/trrust_rawdata.mouse.tsv |

Format note: TRRUST v2 files are 4 columns `TF → target → mode → PMID` (no species column).

## Reproduction order

| Step | Script | Runtime (CPU) | Output |
|---|---|---|---|
| 1 | `实验1_真实数据_模型导出.py` | ~10 min | `results/exp1/` (incl. `exp1_model.npz`) |
| 2 | `实验1_OT稀疏检验_真实数据.py` | ~15 min | sparse-regime OT table |
| 3 | `实验2_真实数据预处理.py` | ~5 min | `results/exp2/preprocessed_*.npz` |
| 4 | `实验2_真实数据_do干预验证.py` | ~8 min | `results/exp2/*.csv` |
| 5 | `实验3_真实数据预处理与运行.py` | ~11 min | `results/exp3_real/exp3_real_results.csv` |
| 6 | `绘图_Figure1_方法总览.py` + `绘图_Figure2_Figure3.py` + `实验3_绘图Figure4.py` | ~1 min | `results/figures/` (Figures 1–4) |

Steps 4 and 5 **reuse the model exported by step 1** (`results/exp1/exp1_model.npz`) —
no retraining on target datasets.

## Environment

Python ≥ 3.11 with:

```
torch, anndata, POT (pot), scikit-learn, scipy, pandas, numpy, matplotlib, mygene
```

CPU-only is sufficient (total ≈ 40 min for all experiments).

## Main results

| Experiment | Key result | Table |
|---|---|---|
| 1 — OT augmentation (sparse regime) | AUROC 0.502→0.516 (+0.014, 3/3 resamples); stability 0.460→0.472 | Table 2 |
| 2 — do-interventions (K562 CRISPRa) | direction 0.552 vs 0.294; ranking AUROC 0.653 vs 0.498/0.558; exact paired Wilcoxon p = 0.00195 (10/10 improved) | Table 3 |
| 3 — in-vitro→in-vivo transfer | naive transfer 0.004/0.072 → CORAL 0.140/0.237 (4/4 seeds); naive_std ≡ no_adapt | Table 4 |

Static network recovery from observational data is near chance for **all** evaluated
methods (ours included) and is reported as such; the value of the learned DAG lies in
interventional and transfer tasks.

## License

MIT
