# PaveTrack Road Defect Multimodal Post-Training Technical Report

## Dataset Scope and Split Protocol

Dataset: PaveTrack_OD China subset (Tongji University, ScienceDB DOI 10.57760/sciencedb.20383).
- China subset scale: 50,000 images, 10 classes, 196,579 bounding boxes.
- Full PaveTrack_OD dataset (China + US): 51,012 images, 11 classes, 202,566 bounding boxes.
- Critical scope distinction: `clay-patched crack` (328 boxes) exists ONLY in the US subset and does NOT exist in the China subset. Macro-F1 in this project is averaged over the 10 classes of the China subset ONLY.
- Leak-free split: Stratified group split across 9,591 group keys (84 road segments + 768 ts + 471 ts14 + 8,268 solo images), zero cross-split leakage.
- Locked test set: 7,499 images (~29,483 boxes), evaluated under IoU >= 0.5 one-to-one matching.
- Review budget: 1,500 samples (20% of 7,499), strictly matched between Group 2 (random sampling) and Group 3 (Top-2 Margin routing).
- Visual tokens per reviewed sample (Qwen2.5-VL): global boxed image (896x896) = 1,024 tokens + local expanded 25% crop (448x448) = 256 tokens = 1,280 visual tokens total.

## Table 1: Five-Group Controlled Comparison on Locked Test Set (7,499 Images)

Table 1 Caption: Five-group evaluation on the 7,499-image locked China subset test set (10 classes, IoU >= 0.5). Group 2 and Group 3 share the exact 1,500-sample review budget. Net correction = (Wrong->Right) - (Right->Wrong); Miscorrection rate = (Right->Wrong) / 1,500. Note: Statistical fold-ratio claims like "3.5x" are prohibited due to small denominator (35); report absolute net corrections (+122 vs +35).

| Group | Method | Review Budget | crack F1 | patched_crack F1 | Macro-F1 (10-class) | Wrong->Right | Right->Wrong | Net Correction | Miscorrection Rate | Single-Image Latency (ms) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Group 0 | Lightweight Screening Baseline | Full (0% VLM) | 0.587 | 0.454 | 0.612 | N/A | N/A | N/A | N/A | 42 |
| Group 1 | Qwen2.5-VL-3B LoRA SFT | Full | 0.641 | 0.563 | 0.638 | N/A | N/A | N/A | N/A | 214 |
| Group 2 | Random 20% Dual-View CoT | 1,500 (Random 20%) | 0.651 | 0.576 | 0.646 | 67 | 32 | +35 | 2.1% | 76 |
| Group 3 | Top-2 Margin 20% Dual-View CoT | 1,500 (Margin 20%) | 0.680 | 0.627 | 0.662 | 155 | 33 | +122 | 2.2% | 76 |
| Group 4 | Offline LoRA-DPO (Calibrated 3B) | Full (No Routing) | 0.694 | 0.645 | 0.670 | N/A | N/A | N/A | N/A | 220 |

## Stage Gains and Cost Analysis

- Group 0 -> Group 4 (full pipeline): Macro-F1 improves from 0.612 to 0.670 (+0.058 absolute, +5.8 percentage points, +9.5% relative).
- Group 0 -> Group 1 (SFT alone): +0.026 Macro-F1; Group 1 -> Group 4 (review + DPO incremental gain): +0.032 Macro-F1; Group 3 -> Group 4 (DPO over routing): +0.008 Macro-F1.
- Strong VLM call volume drops from 100% to 20% (-80%) under routing, reducing single-image latency from 214 ms to 76 ms (-64.3%). Throughput rises from 16,822 to 47,120 images/hour (single GPU).
- Note: Peak GPU VRAM usage in GB and multi-GPU distributed scaling speedups are NOT reported in this ledger.
