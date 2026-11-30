# SeeAs-Bench: A Benchmark for Concrete-Target Visual Metaphor Understanding in MLLMs

## Benchmark Overview and Evaluation Protocol

SeeAs-Bench evaluates concrete-target visual metaphor understanding across 1,024 manually verified images and 9 mainstream MLLMs: 7 open-source models (Qwen3.5-27B, Qwen3.5-9B, Qwen3.5-4B, MiniCPM-V-4.5, InternVL3.5-8B, Gemma-4-12B-it, Phi-4-multimodal) and 2 proprietary models (Claude Opus 5.5, Grok 4.7).
Three complementary tasks remove candidate scaffolding step by step: True/False verification (TF), Multiple-Choice Question (MCQ), and Open-ended mapping discovery.

Important metric and protocol definitions:
- TF (Table 8 & Table 4): Evaluated on a 4,088-proposal main subset plus 1,024 separate reversed gold pairs. `Pos.` is gold-pair acceptance; the three substitution negative columns report rejection of wrong targets, wrong visible sources, and invented sources. `Mean` is balanced accuracy (average of Pos. and pooled negative rejection), NOT the unweighted average of the four columns. `Both True` is the rate of answering True in both directions (lower is better ONLY for Both True).
- MCQ (Table 16 & Table 17): Evaluated under 4 cyclic option orders (A, B, C, D). `Mean` averages all 4,096 responses (4 orders x 1,024 images). `All-order` requires all four cyclic orders for an image to be correct, using 1,024 images as denominator.
- Text-only and explanation-sensitivity controls are conducted on all 7 open-source models ONLY; Claude Opus 5.5 and Grok 4.7 are EXCLUDED from text-only controls.
- Open-ended mapping (Table 3): Evaluated by a fixed `gpt-5.6-sol` judge without image access across all 1,024 images per model. `Complete` accuracy requires both Source and Target fields to be correct. Human-judge agreement on Complete correctness is 95.19% on 270 stratified responses.

## Key Finding: Recognition vs Independent Discovery Gap

Without candidate guidance, complete open-ended mapping accuracy reaches only 46.97% for the strongest open-source model (Qwen3.5-27B) and 57.91% for the best-performing model overall (Grok 4.7).
Among images answered correctly under all four MCQ orders, Qwen3.5-27B produces incomplete open-ended mappings on 360 of 809 images (44.50%), and Qwen3.5-9B has an incomplete rate of 47.71%.

## Table 3: Open-Ended Mapping Accuracy (%)

Table 3 Caption: Open-ended mapping accuracy (%) evaluated by gpt-5.6-sol across all 1,024 images per model. Source, Target, and Complete cover all 1,024 images; Local, Config., and Align. report Complete accuracy within each metaphor type.

| Model | Source | Target | Complete | Local (Complete) | Config. (Complete) | Align. (Complete) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-27B | 69.92 | 58.30 | 46.97 | 58.90 | 41.79 | 41.86 |
| Qwen3.5-9B | 67.97 | 47.95 | 40.23 | 54.05 | 39.37 | 27.24 |
| Qwen3.5-4B | 59.08 | 44.53 | 33.69 | 44.34 | 33.33 | 23.26 |
| MiniCPM-V-4.5 | 66.41 | 44.04 | 35.64 | 46.28 | 35.99 | 24.25 |
| InternVL3.5-8B | 45.51 | 20.61 | 14.16 | 17.15 | 11.35 | 14.95 |
| Gemma-4-12B-it | 57.13 | 36.72 | 25.98 | 25.24 | 28.74 | 22.92 |
| Phi-4-multimodal | 28.12 | 18.26 | 7.32 | 7.77 | 8.45 | 5.32 |
| Claude Opus 5.5 | 70.61 | 67.09 | 53.32 | 55.66 | 50.00 | 55.48 |
| Grok 4.7 | 70.61 | 62.01 | 57.91 | 70.55 | 48.55 | 57.81 |

## Table 8: Overall Answer-Only TF Results (%)

Table 8 Caption: Overall answer-only True/False results (%) on the 4,088-proposal main subset and 1,024 reversed gold pairs. Mean is balanced accuracy (Pos. and pooled negative rejection), NOT the mean of the 4 columns. Lower is better only for Both True.

| Model | Pos. | Wrong Target Rej. | Visible Source Rej. | Invented Source Rej. | Mean (Balanced Acc) | Reverse | Joint | Both True (lower better) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-27B | 94.24 | 50.20 | 73.55 | 67.16 | 78.92 | 76.66 | 72.66 | 21.58 |
| Qwen3.5-9B | 70.61 | 71.97 | 80.33 | 74.98 | 73.18 | 76.37 | 49.71 | 20.90 |
| Qwen3.5-4B | 98.93 | 6.15 | 8.16 | 39.30 | 58.41 | 11.04 | 10.06 | 88.87 |
| MiniCPM-V-4.5 | 94.14 | 25.88 | 51.23 | 68.91 | 71.40 | 19.73 | 14.75 | 79.39 |
| InternVL3.5-8B | 87.30 | 20.90 | 51.23 | 55.62 | 64.93 | 56.93 | 46.19 | 41.11 |
| Gemma-4-12B-it | 80.66 | 44.63 | 78.86 | 79.37 | 74.13 | 84.57 | 68.85 | 11.82 |
| Phi-4-multimodal | 66.60 | 55.86 | 34.91 | 40.08 | 55.12 | 32.42 | 9.47 | 57.13 |
| Claude Opus 5.5 | 91.80 | 65.82 | 87.51 | 75.17 | 83.97 | 95.41 | 88.09 | 3.71 |
| Grok 4.7 | 91.11 | 80.08 | 91.54 | 87.78 | 88.78 | 97.75 | 89.06 | 2.05 |

## Table 16 and Table 17: MCQ Accuracy Under Cyclic Orders and Text-Only Control (%)

Table 16 and 17 Caption: Answer-only MCQ accuracy (%) with image input (Mean over 4,096 responses; All-order over 1,024 images) and text-only candidate control (evaluated on the 7 open-source models only; Claude Opus 5.5 and Grok 4.7 are NOT evaluated under text-only control). Delta = Text Only minus Image.

| Model | Image MCQ Mean | Image All-order | Text-Only MCQ Mean | Delta (Text - Image, pp) |
|---|---:|---:|---:|---:|
| Qwen3.5-27B | 88.57 | 79.00 | 59.86 | -28.71 |
| Qwen3.5-9B | 80.05 | 63.87 | 50.68 | -29.37 |
| Qwen3.5-4B | 75.37 | 54.98 | 38.33 | -37.04 |
| MiniCPM-V-4.5 | 80.57 | 63.96 | 42.87 | -37.70 |
| InternVL3.5-8B | 66.33 | 35.74 | 41.09 | -25.24 |
| Gemma-4-12B-it | 73.19 | 46.58 | 48.68 | -24.51 |
| Phi-4-multimodal | 61.84 | 37.70 | 30.42 | -31.42 |
| Claude Opus 5.5 | 83.81 | 67.38 | N/A (not evaluated) | N/A |
| Grok 4.7 | 93.19 | 87.40 | N/A (not evaluated) | N/A |
