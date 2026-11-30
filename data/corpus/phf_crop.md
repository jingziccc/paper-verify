# PHF-Crop: Progressive Coarse-to-Fine Heatmap Fusion Cropping for VQA in MLLMs

## Experimental Setup and Metrics

We evaluate three open MLLMs: LLaVA-1.5-7B, InstructBLIP-Vicuna-7B, and Qwen2.5-VL-3B-Instruct across 9 VQA benchmarks (27 model-task settings in total).
A-OKVQA contains 1,145 evaluated examples, VSTAR contains 191, HRBench-4K contains 500, HRBench-8K contains 500, and the remaining five benchmarks (TextVQA, GQA, POPE, VQAv2, DocVQA) contain 5,000 examples each.

Metrics and resolution groups:
- DocVQA reports Average Normalized Levenshtein Similarity (ANLS), NOT accuracy.
- All other eight benchmarks (TextVQA, GQA, A-OKVQA, POPE, VQAv2, VSTAR, HRBench-4K, HRBench-8K) report accuracy (%).
- High-resolution group (4 benchmarks, 12 model-task settings): DocVQA (98.5% > tile threshold L), VSTAR (100%), HRBench-4K (100%), and HRBench-8K (100%).
- Standard-resolution group (5 benchmarks, 15 model-task settings): TextVQA, GQA, A-OKVQA, POPE, and VQAv2.

Baselines: NoCrop (original image only) and three training-free ViCrop variants: Rel-Att (relative attention), Grad-Att (gradient-weighted attention), and Pure-Grad (input gradient).

## Main Results Summary

Over all 27 model-task settings, the unweighted macro-average rises from 59.87 for the per-setting strongest ViCrop baseline to 63.49 for PHF-Crop, a gain of +3.62 points.
Relative to NoCrop, PHF-Crop raises the 27-setting macro-average from 54.99 to 63.49 (+8.50 points) and improves 25 of 27 settings.
Compared with the per-setting strongest ViCrop baseline, PHF-Crop wins 22 of 27 settings overall.
On the 12 high-resolution settings (DocVQA, VSTAR, HRBench-4K, HRBench-8K across 3 models), PHF-Crop wins all 12/12 settings by +7.19 points on average over the per-setting strongest ViCrop baseline.
On the 15 standard-resolution settings, PHF-Crop wins 10/15 and improves the average by +0.76 points; the 5 non-winning comparisons differ by at most 0.52 points.

## Table 1: Main Results Across 3 MLLMs and 9 VQA Benchmarks

Table 1 Caption: Main results (%) comparing NoCrop, three ViCrop variants (Rel-Att, Grad-Att, Pure-Grad), and PHF-Crop across LLaVA-1.5-7B, InstructBLIP-Vicuna-7B, and Qwen2.5-VL-3B-Instruct on 9 benchmarks. Note: DocVQA uses ANLS (%); all other benchmarks use accuracy (%).

| Model | Method | TextVQA | GQA | AOKVQA | POPE | VQAv2 | DocVQA (ANLS) | VSTAR | HRBench-4K | HRBench-8K | Avg. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-1.5-7B | NoCrop | 47.85 | 69.58 | 58.77 | 84.42 | 75.30 | 23.44 | 41.88 | 37.80 | 34.80 | 52.65 |
| LLaVA-1.5-7B | Rel-Att (ViCrop) | 55.51 | 70.52 | 60.72 | 86.44 | 76.38 | 26.10 | 61.78 | 49.60 | 40.80 | 58.65 |
| LLaVA-1.5-7B | Grad-Att (ViCrop) | 56.42 | 70.24 | 60.28 | 86.26 | 76.49 | 25.95 | 53.93 | 47.20 | 40.40 | 57.46 |
| LLaVA-1.5-7B | Pure-Grad (ViCrop) | 51.71 | 69.90 | 59.85 | 85.52 | 75.67 | 23.90 | 44.50 | 47.40 | 35.20 | 54.85 |
| LLaVA-1.5-7B | PHF-Crop | 57.78 | 70.68 | 60.80 | 86.04 | 75.97 | 32.38 | 68.06 | 57.80 | 47.20 | 61.86 |
| InstructBLIP-Vicuna-7B | NoCrop | 33.58 | 54.58 | 60.12 | 83.56 | 76.68 | 10.74 | 36.13 | 30.60 | 28.80 | 46.09 |
| InstructBLIP-Vicuna-7B | Rel-Att (ViCrop) | 38.68 | 54.34 | 59.44 | 83.34 | 74.87 | 12.08 | 45.03 | 42.40 | 35.60 | 49.53 |
| InstructBLIP-Vicuna-7B | Grad-Att (ViCrop) | 40.56 | 54.30 | 59.39 | 84.00 | 75.61 | 11.71 | 44.50 | 42.40 | 36.00 | 49.83 |
| InstructBLIP-Vicuna-7B | Pure-Grad (ViCrop) | 35.43 | 53.96 | 59.37 | 83.68 | 74.97 | 10.77 | 40.84 | 33.60 | 31.40 | 47.11 |
| InstructBLIP-Vicuna-7B | PHF-Crop | 45.56 | 55.88 | 60.62 | 84.48 | 76.20 | 20.62 | 57.59 | 50.20 | 42.80 | 54.88 |
| Qwen2.5-VL-3B | NoCrop | 70.23 | 71.82 | 61.58 | 86.14 | 80.08 | 71.07 | 54.97 | 53.80 | 46.40 | 66.23 |
| Qwen2.5-VL-3B | Rel-Att (ViCrop) | 75.89 | 71.94 | 61.60 | 87.74 | 80.09 | 72.59 | 63.87 | 61.00 | 61.60 | 70.70 |
| Qwen2.5-VL-3B | Grad-Att (ViCrop) | 76.50 | 71.50 | 61.19 | 87.54 | 79.61 | 73.38 | 64.40 | 60.60 | 52.40 | 69.68 |
| Qwen2.5-VL-3B | Pure-Grad (ViCrop) | 71.11 | 71.22 | 61.12 | 87.20 | 79.60 | 71.59 | 56.02 | 54.00 | 48.00 | 66.65 |
| Qwen2.5-VL-3B | PHF-Crop | 78.97 | 71.90 | 61.71 | 87.50 | 79.79 | 81.77 | 68.59 | 70.00 | 63.40 | 73.74 |

## Ablation Study

We conduct matched component ablations across 18 model-task settings covering LLaVA-1.5-7B and InstructBLIP-Vicuna-7B ONLY (Qwen2.5-VL-3B is NOT included in the 18-setting ablation suite).
Four matched variants are compared: NoCrop, Single-step (initial crop with half area only), w/o Fusion (multi-round recomputed heatmap without cross-stage fusion), and PHF-Crop (multi-round recomputed heatmap with cross-stage fusion).
Across the complete 18-setting ablation suite:
- Single-step unweighted mean = 51.94
- w/o Fusion unweighted mean = 57.01 (+5.07 over Single-step, wins 12/18 settings)
- PHF-Crop unweighted mean = 58.37 (+1.36 over w/o Fusion, +6.43 over Single-step, wins 15/18 settings with 1 tie).

## Table 2: Representative Matched Component Ablations

Table 2 Caption: Representative matched component ablations (%) on TextVQA, DocVQA (ANLS), and VSTAR for LLaVA-1.5-7B and InstructBLIP-Vicuna-7B.

| Model | Method | TextVQA | DocVQA (ANLS) | VSTAR |
|---|---|---:|---:|---:|
| LLaVA-1.5-7B | NoCrop | 47.85 | 23.44 | 41.88 |
| LLaVA-1.5-7B | Single-step | 53.91 | 29.30 | 49.21 |
| LLaVA-1.5-7B | w/o Fusion | 56.29 | 30.19 | 60.73 |
| LLaVA-1.5-7B | PHF-Crop | 57.78 | 32.38 | 68.06 |
| InstructBLIP-Vicuna-7B | NoCrop | 33.58 | 10.74 | 36.13 |
| InstructBLIP-Vicuna-7B | Single-step | 39.93 | 12.56 | 37.17 |
| InstructBLIP-Vicuna-7B | w/o Fusion | 44.21 | 18.17 | 51.83 |
| InstructBLIP-Vicuna-7B | PHF-Crop | 45.56 | 20.62 | 57.59 |

## Table 3: Efficiency Analysis and Early Stopping

Table 3 Caption: LLaVA-1.5-7B inference workload (Init. and Stages) and early-stopping percentage (Stop %) on representative benchmarks. Note: Efficiency analysis reports early-stopping ratio and computational stage workload ONLY; wall-clock latency in milliseconds (ms) or throughput (FPS) is NOT measured or reported and cannot be converted from Stop (%).

| Metric | AOKVQA | TextVQA | VSTAR | HRBench-4K |
|---|---:|---:|---:|---:|
| Init. workload | 1.000 | 1.011 | 5.916 | 15.008 |
| Avg. Stages | 1.855 | 3.099 | 5.073 | 6.568 |
| Early Stop (%) | 0.0 | 3.3 | 17.3 | 89.6 |
