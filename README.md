# Uncertainty-Aware Sarcasm Detection

This project studies the effect of dialogue context on sarcasm detection, generalization to unseen speakers and television shows, and confidence-based abstention. This repository provides a reference implementation and experiment utilities.

## Setup

Python 3.10+ recommended. Install dependencies and obtain the annotation JSON from the original [MUStARD repository](https://github.com/soujanyaporia/MUStARD). Do not redistribute its data without checking applicable terms. The script expects a JSON object keyed by sample ID with `utterance`, `context`, `speaker`, `show`, and `sarcasm` fields. Verify the real schema and 690 examples (345 each) before use. If automatic download fails, place the official file at `data/sarcasm_data.json`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
python experiment.py --download --model tfidf --input target --out runs/midterm_target
python experiment.py --model tfidf --input joint --out runs/midterm_context
python plot_results.py runs/midterm_context
```

## Experiments

The TF-IDF baseline follows documented settings: lowercase word unigrams/bigrams, min_df=2, sublinear TF, max 10,000 features, logistic regression C=1, random five-fold stratified CV with seed 42 and a 0.5 decision threshold. Separator text, solver defaults, max iterations and package versions are settings of the current implementation. Vocabulary and classifier are fit on training folds only. Speaker split uses five stratified group folds; show split uses leave-one-show-out. Group fold assignments may differ from those used for the reported experiments.

```bash
pip install -r requirements-transformers.txt
for protocol in random speaker show; do
  for model in tfidf bert roberta; do
    for input in target joint; do
      python experiment.py --model "$model" --input "$input" --protocol "$protocol" --out "runs/${protocol}_${model}_${input}"
    done
  done
done
# Release-style approximation, not exact release model
for seed in 42 43 44; do
  for head in svm logistic; do
    python experiment.py --model minilm --release-features --head "$head" --protocol speaker --seed "$seed" --out "runs/speaker_${head}_${seed}"
  done
done
for head in svm logistic; do
  python experiment.py --model minilm --release-features --head "$head" --protocol show --out "runs/show_${head}"
done
python experiment.py --model minilm --release-features --head svm --protocol speaker --nested --out runs/nested
python experiment.py --model minilm --release-features --head svm --protocol speaker --calibrate --out runs/calibration
python plot_results.py runs/calibration
```

Frozen BERT/RoBERTa/MiniLM use masked mean pooling, 128-token truncation, batch size 32, no encoder fine-tuning. Logistic heads and RBF SVM use feature scaling. The settings below describe the current reference implementation and are not guaranteed to match the reported experiments exactly. This implementation chooses bert-base-uncased, roberta-base, all-MiniLM-L6-v2, C=1, and for release-style experiments concatenates target and joint embeddings with three length features. The original release used auxiliary irony scores; their provenance and implementation are unknown. The default approximation omits them. An optional `--irony-csv` with `id,irony_score` columns can include independently generated, leakage-free scores; never use gold labels or a model trained on held-out data. Seeds 43 and 44 are illustrative choices; only seed 42 is documented. Nested selection tests C in {0.1,1,10} using inner grouped folds where appropriate. Calibration fits binary log-odds temperature on inner out-of-fold probabilities; SVC's built-in probability fitting uses its own internal CV and is not group-aware. This is a limitation of the approximation, and exact original calibration protocol is unknown. The fixed threshold sweep is descriptive, not independent threshold selection. No audio/video, MC dropout or Pepper inference is implemented.

## Outputs

Each run creates `metrics.json` (pooled and per-fold train/held-out metrics, configuration), `predictions.csv` (out-of-fold predictions for error analysis), `selective.csv` (coverage and retained accuracy/error). Plotting produces `fold_f1.png` and `risk_coverage.png`. For non-neural heads there are no epoch curves; fold training and held-out metrics are provided instead. Save newly run outputs separately and review error cases using the original dataset IDs. 

## Final Project Results

### Context ablation

Macro-F1 improvement from adding dialogue history (percentage points):

| Encoder | Held-out speakers | Held-out shows |
|---|---:|---:|
| BERT | +4.43 | +4.41 |
| RoBERTa | +3.83 | +3.61 |

### Generalization

Pooled macro-F1 (%):

| Model | Held-out speakers | Held-out shows |
|---|---:|---:|
| TF-IDF + Logistic Regression | 58.77 | 59.27 |
| MiniLM + SVM | 62.81 | 55.33 |
| MiniLM + Logistic Regression | 61.70 | 60.09 |

### Confidence and calibration

| Metric | Value |
|---|---:|
| Brier score before scaling | 0.2304 |
| Brier score after scaling | 0.2338 |
| Confidence cutoff | 0.65 |
| Coverage | 29.9% (206/690) |
| Retained accuracy | 68.4% |

The MiniLM + SVM speaker-split results were 63.09%, 62.54%, and 62.82% across three seeds; nested selection yielded 61.12%. The midterm target-only and context baselines achieved fold-mean macro-F1 of 0.607 ± 0.047 and 0.621 ± 0.024, respectively.

Source: team midterm report (Section 5.1) and final presentation (Slides 7–8).


## References

- Castro et al. (2019), [Towards Multimodal Sarcasm Detection](https://aclanthology.org/P19-1455/).
- Jang and Frassinelli (2024), [Generalizable Sarcasm Detection](https://aclanthology.org/2024.naacl-long.238/).
- Guo et al. (2017), On Calibration of Modern Neural Networks.

## Running tests

Use `smoke_test.py` for synthetic sanity checks. For benchmark validation, run the experiments on the official MUStARD annotations and compare the generated metrics with the reported results. 
