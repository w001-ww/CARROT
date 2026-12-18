# CARROT

A perturbation-evaluated, context-adaptive gene regulatory network inference framework for cell reprogramming.

Manuscript title (Chinese): CARROT：面向细胞重编程的扰动评价式情境适应基因调控网络推断框架

Companion code and result tables for the final manuscript. All experiments run on real public GEO data on CPU.

Repository: https://github.com/w001-ww/CARROT

## What changed in v2.0

This release matches the final manuscript (46 references, 15 tables, 4 figures).
The v1.0 release corresponded to an earlier draft.

- Added 7 supplementary experiment scripts and 21 new result files.
- Rewrote the reproduction order and the table-to-file index.
- Added `data/GSE288733_sample_conditions.csv` (sample-level AAV/timepoint labels from the GEO SOFT metadata).
- Fixed the repository URL. The old `w001-wu` URL is not valid; the live repository is `w001-ww`.
- Reported negative results explicitly: OT augmentation gain does not replicate under 10 seeds, and preregistered top-k TF sets are not better than random TF sets.

## Pipeline

```
GSE106340 (in-vitro, training) --> soft-prior signed DAG W   [Exp 1]
                                        |
              +-------------------------+  same W, no retraining
              v                         v
   do-interventions              CORAL / conditional CORAL
   vs CRISPRa Perturb-seq        in-vitro --> in-vivo
   (GSE112004, GSE133344)        (GSE144993, GSE288733)
   [Exp 2]                       [Exp 3]
```

## Reproduction order

| Step | Script | Output |
|---|---|---|
| 1 | `实验1_真实数据_模型导出.py` | `results/exp1/exp1_model.npz` (W + training expression) |
| 2 | `实验1_OT稀疏检验_真实数据.py` | sparse-regime OT test (3 resamples) |
| 3 | `实验1_先验DAG分层检验.py` | `prior_dag_stratified.csv` |
| 4 | `实验1_DAGMA基线_二区.py` | `dagma_baseline.csv`, `W_dagma.npy` |
| 5 | `实验1_OT消融补充_二区.py` | `ot_ablation_*.csv`, `ot_density_*.csv`, `ot_holdout_*.csv` |
| 6 | `实验2_真实数据预处理.py` | `preprocessed_*.npz` |
| 7 | `实验2_真实数据_do干预验证.py` | `exp2_real_detail.csv`, `exp2_real_results.csv` |
| 8 | `实验2_扰动扩展验证_二区.py` | `preprocessed_GSE133344_extended.npz`, `perturbation_extension*.csv`, `combo_effect.csv` |
| 9 | `实验3_真实数据预处理与运行.py` | `exp3_real_results.csv`, `exp3_real_weights.npz` |
| 10 | `实验3_条件分层体内验证_二区.py` | `conditional_corals.csv`, `in_vivo_intervention_validation.csv`, `in_vivo_systema.csv` |
| 11 | `实验3_预注册TF验证_二区.py` | `preregistered_tf_validation.csv` |
| 12 | `补充分析_评价与机制_二区.py` | `systema_eval.csv`, `tf_vs_nontf_ci.csv`, `mechanism_analysis.csv` |
| 13 | `绘图_Figure1_方法总览.py`, `绘图_Figure2_Figure3.py`, `实验3_绘图Figure4.py` | `results/figures/` |

Steps 7 to 12 reuse the model exported by step 1. No target dataset is used for training, fine-tuning or hyperparameter selection.
Step 8 streams the 1.13 GB raw GSE133344 matrix and takes about 3 to 4 minutes.
The full supplementary protocol takes roughly 40 minutes on CPU.
`fig_style_nature.py` is required by all plotting scripts.

## Data layout

Scripts read from `./data/`.

| Path | Content | Source |
|---|---|---|
| `data/GSE106340/` | reprogramming time course (h5ad) | GEO GSE106340 |
| `data/GSE112004/` | mouse pre-B dual-fate counts | GEO GSE112004 |
| `data/GSE133344/` | K562 CRISPRa Perturb-seq (mtx, barcodes, features, cell identities) | GEO GSE133344 |
| `data/GSE144993/` | in-vivo chemical reprogramming | GEO GSE144993 |
| `data/GSE288733/` | 18 in-vivo AAV samples (10x) | GEO GSE288733 |
| `data/prior/mouse_trust.txt` | TRRUST v2 mouse edges (7,057) | grnpedia.org/trrust |
| `data/GSE288733_sample_conditions.csv` | sample-level AAV / 7d-50d / replicate labels | GSE288733 GEO SOFT family file |

TRRUST v2 is 4 columns, TF, target, mode, PMID, with no species column.

## Table index (final manuscript)

| Table | Content | Files |
|---|---|---|
| 3 | network recovery, incl. DAGMA baseline | `summary.csv`, `dagma_baseline.csv` |
| 4 | counterfactual consistency, 10 perturbations | `exp2_real_detail.csv`, `exp2_significance.csv` |
| 5 | in-vitro to in-vivo transfer | `exp3_real_results.csv` |
| 6 | OT augmentation ablation, 10 seeds | `ot_ablation_summary.csv`, `ot_ablation_seeds10.csv` |
| 7 | sampling-density scan | `ot_density_summary.csv`, `ot_density_scan.csv` |
| 8 | held-out intermediate timepoint | `ot_holdout_summary.csv`, `ot_holdout_timepoint.csv` |
| 9 | Systema-style recentering (10 perturbations) | `systema_eval.csv` |
| 10 | extended perturbation set, 24 perturbations | `perturbation_extension_summary.csv`, `perturbation_extension.csv` |
| 11 | Systema-style recentering (24 perturbations) | `perturbation_extension_systema.csv` |
| 12 | conditional CORAL vs mixed CORAL | `conditional_corals.csv` |
| 13 | in-vivo intervention validation | `in_vivo_intervention_validation.csv`, `in_vivo_systema.csv` |
| 14 | preregistered top-k TF validation and permutation test | `preregistered_tf_validation.csv` |

## Main results, including negative ones

- Static network recovery is near chance for all evaluated methods, including DAGMA-linear (0.5170), vanilla NOTEARS (0.5219) and CARROT (0.5234).
- The core finding is zero-shot directional do-intervention prediction. On 24 independent perturbations, single and combo AUROC are 0.6634 and 0.6677, with TF and non-TF subgroups both above chance.
- OT augmentation is an auxiliary component. Its +0.014 gain under 3 resamples does not replicate under 10 seeds (+0.0019, p = 0.56); density scan and held-out timepoint tests are also negative.
- Conditional CORAL beats mixed CORAL on all 6 in-vivo conditions.
- In-vivo intervention validation is positive at 7 days (mean AUROC 0.766 to 0.776) and weak at 50 days.
- Preregistered top-k TF validation is negative (7d k=10 p = 0.731). The improvement is network-wide, not hub-TF specific.
- Systema-style recentering shows the reported gains are perturbation-specific rather than driven by systematic expression shifts.

## Environment

Python >= 3.11. See `requirements.txt`. CPU only.

## License

MIT
