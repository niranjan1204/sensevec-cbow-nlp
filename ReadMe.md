## CBowSenseVec

Sense-aware continuous bag-of-words experiments for word sense disambiguation (WSD) and sentiment classification.

### Overview

This repository contains two pipelines:

1. **IMDB sentiment classification** using CBOW + sense-aware clustering.
2. **Wikipedia WSD toy pipeline** that extracts sentences, filters target words, and clusters senses.

The original implementation has been refactored to Python 3 with clearer data flow, safer clustering, and CLI usage.

### Project Structure

- [code_imdb/classify_sensevec.py](code_imdb/classify_sensevec.py) — IMDB sentiment classifier with Sense2Vec-style clustering.
- [code_imdb/README.md](code_imdb/README.md) — Full walkthrough of the IMDB pipeline (ML class presentation style).
- [code_wiki/wiki_pipeline.py](code_wiki/wiki_pipeline.py) — Extract, preprocess, and cluster WSD senses (subcommands).

### Requirements

- Python 3.9+
- NLTK
- Gensim
- scikit-learn
- NumPy
- (Optional) Weights & Biases (`wandb`) for experiment tracking

### Installation

Create a virtual environment and install dependencies:

```
python -m venv .venv
source .venv/bin/activate
pip install numpy scikit-learn gensim nltk
pip install wandb  # optional
```

Download NLTK resources:

```
python - <<'PY'
import nltk
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
PY
```

### IMDB Pipeline

**Expected data layout** (IMDB review dataset):

```
dataset/
	train/
		neg/
		pos/
	test/
		neg/
		pos/
```

**Run**:

```
python code_imdb/classify_sensevec.py --dataset-root ./dataset --verbose
```

**Log to file + Weights & Biases**:

```
python code_imdb/classify_sensevec.py --dataset-root ./dataset --log-file imdb.log --wandb --wandb-project cbow-sensevec --verbose
```

**Use a W&B env file outside the repo**:

```
python code_imdb/classify_sensevec.py --dataset-root ./dataset --wandb --wandb-env /absolute/path/to/wandb.env --verbose
```

**Automatic data download**:

If `--dataset-root` does not contain IMDB data, the script downloads and extracts the dataset automatically. Disable this with `--no-download`.

**Quantitative metrics**:

- `LR_Word2Vec` — Logistic regression over CBOW-style document vectors
- `LR_Sense2Vec` — Logistic regression over sense-aware document vectors

**Qualitative evaluation (recommended)**:

```
python code_imdb/classify_sensevec.py --dataset-root ./dataset --show-examples 8 --example-seed 13 --verbose
```

This logs side-by-side predictions (word vs sense) for a handful of test reviews to highlight qualitative differences.

**Runtime optimization**:

- `--max-train` / `--max-test`: cap dataset size during experiments.
- `--sense-max-occurrences`: cap per-token clustering cost.
- `--sense-approx-assign`: approximate assignment when capping occurrences.
- `--seed`: fixed subsampling for repeatability.
- `--io-workers`: parallelize review file loading.
- `--fast-tokenize`: use regex tokenization instead of NLTK.

### Wikipedia WSD Pipeline

**1) Extract sentences from the Wikipedia abstracts XML**:

```
python code_wiki/wiki_pipeline.py extract --input enwiki-latest-abstract.xml.gz --output wiki-sentences.txt --verbose
```

**2) Filter and lemmatize sentences**:

```
python code_wiki/wiki_pipeline.py preprocess --input wiki-sentences.txt --output wsd_sentences.txt --targets hard line interest --verbose
```

**3) Cluster senses and inspect neighbors**:

```
python code_wiki/wiki_pipeline.py cluster --data wsd_sentences.txt --targets-list hard line interest --verbose
```

**Or run the full pipeline**:

```
python code_wiki/wiki_pipeline.py full --xml enwiki-latest-abstract.xml.gz --targets-list hard line interest --verbose
```

**Log to file + Weights & Biases**:

```
python code_wiki/wiki_pipeline.py full --xml enwiki-latest-abstract.xml.gz --targets-list hard line interest --log-file wiki.log --wandb --wandb-project cbow-sensevec --verbose
```

**Use a W&B env file outside the repo**:

```
python code_wiki/wiki_pipeline.py full --xml enwiki-latest-abstract.xml.gz --targets-list hard line interest --wandb --wandb-env /absolute/path/to/wandb.env --verbose

```

**Automatic data download**:

If the abstracts dump is missing, the script downloads the latest gzip. Disable with `--no-download`.

**Runtime optimization**:

- `--max-sentences`: limit extract/preprocess/cluster to a fixed number of sentences.
- Word2Vec uses all CPU cores by default to speed training.

### Stability Notes

- Logistic regression uses standardized features to reduce overflow warnings on large vectors.
```

### Notes

- Sense clustering is unsupervised and can be sensitive to `eps` and `min_samples`.
- The IMDB pipeline builds embeddings and sense clusters from all documents, then trains the classifier on the labeled split.
- Large corpora may require significant memory; start with smaller subsets if needed.

### Dataset Availability

- IMDB and Wikipedia data are downloaded at runtime and ignored via .gitignore.
- Generated artifacts such as logs or intermediate .txt files are not tracked.

### License

This project is provided for research and experimentation purposes.
