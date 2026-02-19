# IMDB Sense2Vec Pipeline (`classify_sensevec.py`)

This document explains the complete sentiment pipeline implemented in `classify_sensevec.py` as if presenting it in an ML class.

---

## 1) Problem Statement

Given movie reviews from IMDB, predict sentiment:

- `0` = negative
- `1` = positive

The script compares two feature families:

1. **Word2Vec document vectors** (baseline)
2. **Sense-aware vectors** built by clustering token occurrences (Sense2Vec-style)

Both are evaluated with the same classifier so that any improvement can be attributed to features, not model choice.

---

## 2) High-Level Pipeline

1. Load IMDB train/test reviews
2. Tokenize and remove stopwords
3. Train Word2Vec on all tokens
4. Build TF-IDF-weighted document vectors (baseline)
5. Cluster token occurrences into senses (DBSCAN)
6. Rebuild tokens with sense IDs and retrain Word2Vec
7. Build sense-aware TF-IDF document vectors
8. Train Logistic Regression classifiers
9. Report quantitative + qualitative results
10. Optionally log to Weights & Biases (W&B)

---

## 3) Data Flow and Splits

- Reviews are read from:
  - `dataset/aclImdb/train/{neg,pos}`
  - `dataset/aclImdb/test/{neg,pos}`
- Optional subset controls:
  - `--max-train`
  - `--max-test`
- Randomness is controlled via `--seed`

Important note: embedding/sense construction is done over combined text (`train + test`) for feature learning consistency in this experimental setup.

---

## 4) Feature Engineering Details

### 4.1 Baseline (Word2Vec + TF-IDF)

For each document, the script computes a weighted average of token embeddings:

\[
\mathbf{d} = \frac{\sum_{w \in V_d} \text{tfidf}(w,d)\,\mathbf{e}_w}{\sum_{w \in V_d} \text{tfidf}(w,d) + \epsilon}
\]

where:

- \(\mathbf{e}_w\): Word2Vec embedding of token \(w\)
- \(V_d\): vocabulary terms appearing in document \(d\)

### 4.2 Sense-Aware Features

- For each token type, contextual vectors from its occurrences are clustered with DBSCAN.
- Each occurrence receives a sense suffix (example: `interest#2`).
- New sense-tokenized corpus is used to train a second Word2Vec model.
- TF-IDF-weighted averaging is repeated using sense embeddings.

Intuition: one surface word can map to multiple meanings, and clustering context can separate those meanings.

---

## 5) Classifier and Evaluation

Classifier:

- `StandardScaler`
- `LogisticRegression(solver='liblinear', max_iter=1000)`

Metrics reported in logs:

- Accuracy (`LR_Word2Vec`, `LR_Sense2Vec`)
- Precision, Recall, F1
- Confusion matrix (`TN, FP, FN, TP`)
- Delta in percentage points (`sense - baseline`)

Qualitative analysis:

- `--show-examples N` prints random test examples with:
  - true label + class name
  - baseline prediction/probability/correctness
  - sense prediction/probability/correctness
  - per-example winner (`word`, `sense`, or `tie`)

---

## 6) Logging and Experiment Tracking

### Console + File Logs

Use:

```bash
python code_imdb/classify_sensevec.py \
  --dataset-root code_imdb/dataset \
  --log-file code_imdb/run_subset.log \
  --verbose
```

### Weights & Biases (W&B)

Use:

```bash
python code_imdb/classify_sensevec.py \
  --dataset-root code_imdb/dataset \
  --wandb --wandb-env ../wandb.env \
  --wandb-project cbow-sensevec \
  --wandb-run-name subset-seed21
```

Expected env file format (`../wandb.env`):

```env
WANDB_API_KEY=your_key_here
WANDB_MODE=online
```

Generated local W&B files are stored under `wandb/run-*/`.

---

## 7) Key CLI Arguments

- `--dataset-root`: path containing IMDB data
- `--no-download`: disable auto-download if data missing
- `--max-train`, `--max-test`: subset caps
- `--seed`: reproducibility for subsampling
- `--fast-tokenize`: regex tokenizer (faster)
- `--io-workers`: parallel file reading
- `--show-examples`, `--example-seed`: qualitative sampling
- `--log-file`: write run logs to disk
- `--wandb`, `--wandb-env`, `--wandb-project`, `--wandb-run-name`

---

## 8) Typical Demo Run (Small Subset)

```bash
python code_imdb/classify_sensevec.py \
  --dataset-root code_imdb/dataset \
  --max-train 1000 --max-test 500 \
  --fast-tokenize --io-workers 8 \
  --show-examples 2 --seed 21 --example-seed 21 \
  --log-file code_imdb/run_subset.log \
  --wandb --wandb-env ../wandb.env --wandb-project cbow-sensevec
```

This run gives:

- quantitative score comparison
- final summary delta
- interpretable qualitative examples
- local log file + synced W&B metrics

---

## 9) Practical Notes / Limitations

- Sense clustering quality depends on DBSCAN hyperparameters (`eps`, `min_samples`).
- Very small subsets may produce unstable sense clusters.
- Building embeddings from combined data is an experimental choice; strict train-only feature building can be added for leakage-sensitive studies.
- Apple Silicon BLAS may emit benign `matmul` warnings in some stacks; script suppresses that specific false-positive warning.

---

## 10) Suggested Next Experiments

1. Sweep `sense_eps` and `sense_min_samples`
2. Compare CBOW vs Skip-gram (`sg=0/1`)
3. Add macro-F1 and class-wise metrics to W&B dashboard
4. Evaluate strict train-only embedding training protocol
5. Add confidence calibration plots for qualitative reliability
