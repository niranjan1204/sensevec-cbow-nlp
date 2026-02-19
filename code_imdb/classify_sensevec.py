from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import warnings
from concurrent.futures import ThreadPoolExecutor
import tarfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from gensim.models import Word2Vec
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

# Suppress known Apple-Silicon / BLAS false-positive matmul warnings
warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

try:
        import wandb
except Exception:  # pragma: no cover - optional dependency
        wandb = None

LOGGER = logging.getLogger(__name__)

IMDB_DATA_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"


@dataclass(frozen=True)
class IMDBConfig:
        """Configuration for the IMDB Sense2Vec pipeline."""

        dataset_root: Path = Path("./dataset")
        max_train: int | None = None
        max_test: int | None = None
        max_features: int = 5000
        vector_size: int = 50
        min_count: int = 100
        min_df: int = 5
        sense_eps: float = 0.5
        sense_min_samples: int = 40
        sense_max_occurrences: int | None = None
        sense_approx_assign: bool = False
        seed: int = 13
        io_workers: int = 4
        fast_tokenize: bool = False


def configure_logging(verbose: bool, log_file: Path | None) -> None:
        """Configure structured logging."""

        handlers: list[logging.Handler] = [logging.StreamHandler()]
        if log_file:
                handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

        logging.basicConfig(
                level=logging.DEBUG if verbose else logging.INFO,
                format="%(levelname)s: %(message)s",
                handlers=handlers,
        )


def init_wandb(
        enabled: bool,
        project: str,
        entity: str | None,
        run_name: str | None,
        config: IMDBConfig,
) -> object | None:
        """Initialize Weights & Biases tracking when available."""

        if not enabled:
                return None
        if wandb is None:
                LOGGER.warning("Weights & Biases not installed. Run `pip install wandb` to enable tracking.")
                return None
        return wandb.init(project=project, entity=entity, name=run_name, config=asdict(config))


def load_env_file(path: Path | None) -> None:
        """Load environment variables from a simple KEY=VALUE file."""

        if path is None or not path.exists():
                return
        for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                        continue
                if "=" not in line:
                        continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                        os.environ[key] = value


def download_file(url: str, destination: Path) -> None:
        """Download a URL to the provided destination path."""

        destination.parent.mkdir(parents=True, exist_ok=True)
        LOGGER.info("Downloading %s -> %s", url, destination)
        with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
                shutil.copyfileobj(response, handle)


def ensure_imdb_dataset(dataset_root: Path, allow_download: bool) -> Path:
        """Ensure the IMDB dataset exists locally, downloading if needed."""

        if (dataset_root / "train").exists() and (dataset_root / "test").exists():
                return dataset_root

        nested = dataset_root / "aclImdb"
        if (nested / "train").exists() and (nested / "test").exists():
                return nested

        if not allow_download:
                raise FileNotFoundError(
                        f"IMDB dataset not found at {dataset_root}. "
                        "Enable downloads or point --dataset-root to aclImdb."
                )

        dataset_root.mkdir(parents=True, exist_ok=True)
        archive_path = dataset_root / "aclImdb_v1.tar.gz"
        if not archive_path.exists():
                download_file(IMDB_DATA_URL, archive_path)
        LOGGER.info("Extracting %s", archive_path)
        with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=dataset_root)

        if (nested / "train").exists() and (nested / "test").exists():
                return nested

        raise FileNotFoundError("IMDB dataset extraction did not produce aclImdb/train and aclImdb/test.")


# =========================
# Data loading & cleaning
# =========================
def normalize_text(text: str) -> str:
        """Clean raw review text to an ASCII-ish, lowercase representation."""

        text = re.sub(r"<br /><br />", " ", text)
        text = re.sub(r"[^a-zA-Z]+", " ", text)
        return text.strip().lower()


def load_reviews(path: Path, label: int, io_workers: int) -> Tuple[List[str], List[int]]:
        """Load review texts from a directory and return texts with labels."""

        file_paths = [p for p in sorted(path.iterdir()) if p.is_file()]

        def _read(fp: Path) -> str:
                return normalize_text(fp.read_text(encoding="utf-8", errors="ignore"))

        if io_workers > 1:
                with ThreadPoolExecutor(max_workers=io_workers) as executor:
                        reviews = list(executor.map(_read, file_paths))
        else:
                reviews = [_read(fp) for fp in file_paths]
        labels = [label] * len(reviews)
        return reviews, labels


def tokenize_and_filter(
        texts: Sequence[str],
        stop_words: set[str],
        fast_tokenize: bool,
) -> List[List[str]]:
        """Tokenize and remove stopwords and 1-char tokens."""

        tokens: List[List[str]] = []
        for text in texts:
                if fast_tokenize:
                        words = re.findall(r"[a-zA-Z]+", text)
                else:
                        words = word_tokenize(text)
                words = [w for w in words if w not in stop_words and len(w) > 1]
                tokens.append(words)
        return tokens


def subsample_split(
        texts: Sequence[str],
        labels: Sequence[int],
        max_items: int | None,
        rng: np.random.Generator,
) -> Tuple[List[str], List[int]]:
        """Randomly subsample a split to cap runtime."""

        if max_items is None or max_items >= len(texts):
                return list(texts), list(labels)
        indices = rng.choice(len(texts), size=max_items, replace=False)
        return [texts[i] for i in indices], [labels[i] for i in indices]


# =========================
# Representation learning
# =========================
def build_word2vec(tokens: Sequence[Sequence[str]], min_count: int, vector_size: int) -> Word2Vec:
        """Train a Word2Vec model over tokenized documents."""

        LOGGER.info("Training Word2Vec (min_count=%s, vector_size=%s)", min_count, vector_size)
        return Word2Vec(
                sentences=tokens,
                min_count=min_count,
                vector_size=vector_size,
                workers=os.cpu_count() or 1,
        )


def build_tfidf_vectors(
        tokens: Sequence[Sequence[str]],
        w2v_model: Word2Vec,
        max_features: int,
        min_df: int,
) -> np.ndarray:
        """Create dense document vectors by TF-IDF weighted Word2Vec sums."""

        documents = [" ".join(doc) for doc in tokens]
        vectorizer = TfidfVectorizer(stop_words="english", min_df=min_df, max_features=max_features)
        tfidf = vectorizer.fit_transform(documents)
        vocab = vectorizer.get_feature_names_out()

        word_vectors = np.zeros((len(vocab), w2v_model.vector_size), dtype=np.float32)
        for idx, term in enumerate(vocab):
                if term in w2v_model.wv:
                        word_vectors[idx] = w2v_model.wv[term]

        doc_vectors = tfidf.dot(word_vectors)
        if hasattr(doc_vectors, "toarray"):
                doc_vectors = doc_vectors.toarray()
        doc_vectors = np.asarray(doc_vectors, dtype=np.float64)
        return np.nan_to_num(doc_vectors, nan=0.0, posinf=0.0, neginf=0.0)


def assign_senses(
        tokens: Sequence[Sequence[str]],
        doc_vectors: np.ndarray,
        eps: float,
        min_samples: int,
        max_occurrences: int | None,
        approx_assign: bool,
        rng: np.random.Generator,
) -> List[List[str]]:
        """Cluster contextualized token occurrences and append a sense suffix."""

        occurrences: dict[str, List[np.ndarray]] = {}
        for doc_idx, doc in enumerate(tokens):
                for token in doc:
                        occurrences.setdefault(token, []).append(doc_vectors[doc_idx])

        labels_map: dict[str, np.ndarray | None] = {}
        for token, vecs in occurrences.items():
                if len(vecs) < min_samples:
                        labels_map[token] = None
                        continue
                arr = np.array(vecs, dtype=np.float32)
                if max_occurrences is not None and len(vecs) > max_occurrences:
                        if not approx_assign:
                                labels_map[token] = None
                                continue
                        sample_idx = rng.choice(len(vecs), size=max_occurrences, replace=False)
                        sample = arr[sample_idx]
                        sample /= (np.linalg.norm(sample, axis=1, keepdims=True) + 1e-5)
                        model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=-1)
                        sample_labels = model.fit_predict(sample)
                        unique_labels = [label for label in np.unique(sample_labels) if label >= 0]
                        if not unique_labels:
                                labels_map[token] = None
                                continue
                        centroids = []
                        for label in unique_labels:
                                centroid = sample[sample_labels == label].mean(axis=0)
                                centroid /= (np.linalg.norm(centroid) + 1e-8)
                                centroids.append(centroid)
                        centroids_arr = np.vstack(centroids)
                        arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-5)
                        sims = arr @ centroids_arr.T
                        nearest = np.argmax(sims, axis=1)
                        labels_map[token] = np.array([unique_labels[idx] for idx in nearest], dtype=np.int64)
                else:
                        arr /= (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-5)
                        model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean", n_jobs=-1)
                        labels_map[token] = model.fit_predict(arr)
        counters = {token: 0 for token in occurrences}
        sense_tokens: List[List[str]] = []
        for doc in tokens:
                doc_out: List[str] = []
                for token in doc:
                        labels = labels_map.get(token)
                        if labels is None:
                                doc_out.append(token)
                        else:
                                idx = counters[token]
                                counters[token] += 1
                                doc_out.append(f"{token}_{labels[idx]}")
                sense_tokens.append(doc_out)
        return sense_tokens


# =========================
# Training & evaluation
# =========================
def train_classifier(
        train_vectors: np.ndarray,
        test_vectors: np.ndarray,
        train_labels: Sequence[int],
        test_labels: Sequence[int],
) -> tuple[LogisticRegression, float, StandardScaler]:
        """Train a logistic regression classifier and return model and accuracy."""

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train_vectors)
        test_scaled = scaler.transform(test_vectors)

        model = LogisticRegression(max_iter=1000, solver="liblinear", C=1.0)
        model.fit(train_scaled, train_labels)
        return model, float(model.score(test_scaled, test_labels)), scaler


def evaluate_classifier(
        name: str,
        model: LogisticRegression,
        scaler: StandardScaler,
        test_vectors: np.ndarray,
        test_labels: Sequence[int],
) -> dict[str, float]:
        """Compute and log evaluation metrics for a trained classifier."""

        scaled = scaler.transform(test_vectors)
        preds = model.predict(scaled)
        acc = float(accuracy_score(test_labels, preds))
        precision, recall, f1, _ = precision_recall_fscore_support(
                test_labels,
                preds,
                average="binary",
                zero_division=0,
        )
        cm = confusion_matrix(test_labels, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        LOGGER.info("%s | acc=%.4f | precision=%.4f | recall=%.4f | f1=%.4f", name, acc, precision, recall, f1)
        LOGGER.info("%s confusion_matrix | [[TN=%d, FP=%d], [FN=%d, TP=%d]]", name, tn, fp, fn, tp)

        return {
                "acc": acc,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "tn": float(tn),
                "fp": float(fp),
                "fn": float(fn),
                "tp": float(tp),
        }


def log_qualitative_examples(
        test_texts: Sequence[str],
        test_labels: Sequence[int],
        word_model: LogisticRegression,
        sense_model: LogisticRegression,
        word_scaler: StandardScaler,
        sense_scaler: StandardScaler,
        word_vectors: np.ndarray,
        sense_vectors: np.ndarray,
        sample_count: int,
        seed: int,
) -> None:
        """Log qualitative predictions for a handful of test examples."""

        if sample_count <= 0:
            return

        rng = np.random.default_rng(seed)
        word_scaled = word_scaler.transform(word_vectors)
        sense_scaled = sense_scaler.transform(sense_vectors)
        max_count = min(sample_count, len(test_texts))
        indices = rng.choice(len(test_texts), size=max_count, replace=False)
        LOGGER.info("Qualitative examples (label mapping: 0=negative, 1=positive):")
        for rank, idx in enumerate(indices, start=1):
                text = test_texts[idx]
                snippet = text[:240] + ("..." if len(text) > 240 else "")
                word_prob = float(word_model.predict_proba(word_scaled[idx].reshape(1, -1))[0][1])
                sense_prob = float(sense_model.predict_proba(sense_scaled[idx].reshape(1, -1))[0][1])
                word_pred = int(word_prob >= 0.5)
                sense_pred = int(sense_prob >= 0.5)
                true_label = int(test_labels[idx])
                word_status = "correct" if word_pred == true_label else "wrong"
                sense_status = "correct" if sense_pred == true_label else "wrong"
                if sense_pred == true_label and word_pred != true_label:
                        winner = "sense"
                elif word_pred == true_label and sense_pred != true_label:
                        winner = "word"
                else:
                        winner = "tie"
                LOGGER.info(
                        "Example %s | true=%s(%s) | word=%s(%s,p=%.3f,%s) | sense=%s(%s,p=%.3f,%s) | winner=%s\n%s",
                        rank,
                        true_label,
                        "pos" if true_label == 1 else "neg",
                        word_pred,
                        "pos" if word_pred == 1 else "neg",
                        word_prob,
                        word_status,
                        sense_pred,
                        "pos" if sense_pred == 1 else "neg",
                        sense_prob,
                        sense_status,
                        winner,
                        snippet,
                )


def run_pipeline(
        config: IMDBConfig,
        verbose: bool,
        log_file: Path | None,
        wandb_env: Path | None,
        allow_download: bool,
        show_examples: int,
        example_seed: int,
        wandb_enabled: bool,
        wandb_project: str,
        wandb_entity: str | None,
        wandb_run_name: str | None,
) -> None:
        """Run the IMDB Sense2Vec pipeline end-to-end."""

        configure_logging(verbose, log_file)
        load_env_file(wandb_env)
        dataset_root = ensure_imdb_dataset(config.dataset_root, allow_download)
        LOGGER.info("Loading IMDB dataset from %s", dataset_root)

        wandb_run = init_wandb(
                wandb_enabled,
                wandb_project,
                wandb_entity,
                wandb_run_name,
                config,
        )

        stop_words = set(stopwords.words("english"))

        train_neg, train_neg_y = load_reviews(dataset_root / "train" / "neg", 0, config.io_workers)
        train_pos, train_pos_y = load_reviews(dataset_root / "train" / "pos", 1, config.io_workers)
        test_neg, test_neg_y = load_reviews(dataset_root / "test" / "neg", 0, config.io_workers)
        test_pos, test_pos_y = load_reviews(dataset_root / "test" / "pos", 1, config.io_workers)

        rng = np.random.default_rng(config.seed)

        train_texts = train_neg + train_pos
        test_texts = test_neg + test_pos
        train_labels = np.array(train_neg_y + train_pos_y, dtype=np.int64)
        test_labels = np.array(test_neg_y + test_pos_y, dtype=np.int64)

        train_texts, train_label_list = subsample_split(train_texts, train_labels, config.max_train, rng)
        test_texts, test_label_list = subsample_split(test_texts, test_labels, config.max_test, rng)
        train_labels = np.array(train_label_list, dtype=np.int64)
        test_labels = np.array(test_label_list, dtype=np.int64)

        all_texts = train_texts + test_texts
        LOGGER.info("Tokenizing %s documents", len(all_texts))
        all_tokens = tokenize_and_filter(all_texts, stop_words, config.fast_tokenize)

        LOGGER.info("Creating base document vectors")
        w2v_model = build_word2vec(all_tokens, min_count=config.min_count, vector_size=config.vector_size)
        word_vectors = build_tfidf_vectors(
                all_tokens,
                w2v_model,
                max_features=config.max_features,
                min_df=config.min_df,
        )

        LOGGER.info("Clustering senses")
        sense_tokens = assign_senses(
                all_tokens,
                word_vectors,
                eps=config.sense_eps,
                min_samples=config.sense_min_samples,
                max_occurrences=config.sense_max_occurrences,
                approx_assign=config.sense_approx_assign,
                rng=rng,
        )

        LOGGER.info("Creating sense-aware vectors")
        sense_w2v = build_word2vec(
                sense_tokens,
                min_count=max(2, config.min_count // 10),
                vector_size=config.vector_size,
        )
        sense_vectors = build_tfidf_vectors(
                sense_tokens,
                sense_w2v,
                max_features=config.max_features,
                min_df=config.min_df,
        )

        split_idx = len(train_texts)
        word_train, word_test = word_vectors[:split_idx], word_vectors[split_idx:]
        sense_train, sense_test = sense_vectors[:split_idx], sense_vectors[split_idx:]

        LOGGER.info("Training classifiers")
        word_model, word_score, word_scaler = train_classifier(
                word_train,
                word_test,
                train_labels,
                test_labels,
        )
        sense_model, sense_score, sense_scaler = train_classifier(
                sense_train,
                sense_test,
                train_labels,
                test_labels,
        )

        LOGGER.info("LR_Word2Vec = %.4f", word_score)
        LOGGER.info("LR_Sense2Vec = %.4f", sense_score)

        word_metrics = evaluate_classifier("Word2Vec LR", word_model, word_scaler, word_test, test_labels)
        sense_metrics = evaluate_classifier("Sense2Vec LR", sense_model, sense_scaler, sense_test, test_labels)
        delta_pp = 100.0 * (sense_metrics["acc"] - word_metrics["acc"])
        LOGGER.info("Final summary | baseline=%.4f | sense=%.4f | delta=%.2f pp", word_metrics["acc"], sense_metrics["acc"], delta_pp)

        log_qualitative_examples(
                test_texts,
                test_labels,
                word_model,
                sense_model,
                word_scaler,
                sense_scaler,
                word_test,
                sense_test,
                sample_count=show_examples,
                seed=example_seed,
        )

        if wandb_run is not None:
                wandb_run.log(
                        {
                                "lr_word2vec": word_score,
                                "lr_sense2vec": sense_score,
                                "word_precision": word_metrics["precision"],
                                "word_recall": word_metrics["recall"],
                                "word_f1": word_metrics["f1"],
                                "sense_precision": sense_metrics["precision"],
                                "sense_recall": sense_metrics["recall"],
                                "sense_f1": sense_metrics["f1"],
                                "delta_accuracy_pp": delta_pp,
                                "train_size": len(train_texts),
                                "test_size": len(test_texts),
                                "qualitative_examples": show_examples,
                        }
                )
                wandb_run.finish()


def build_arg_parser() -> argparse.ArgumentParser:
        """CLI for the IMDB pipeline."""

        parser = argparse.ArgumentParser(description="IMDB sentiment classification with Sense2Vec clustering.")
        parser.add_argument(
                "--dataset-root",
                type=Path,
                default=Path("./dataset"),
                help="Path to the IMDB dataset root (contains train/ and test/).",
        )
        parser.add_argument("--max-features", type=int, default=5000)
        parser.add_argument("--vector-size", type=int, default=50)
        parser.add_argument("--min-count", type=int, default=100)
        parser.add_argument("--min-df", type=int, default=5)
        parser.add_argument("--sense-eps", type=float, default=0.5)
        parser.add_argument("--sense-min-samples", type=int, default=40)
        parser.add_argument("--max-train", type=int, default=None, help="Cap number of training docs.")
        parser.add_argument("--max-test", type=int, default=None, help="Cap number of test docs.")
        parser.add_argument(
                "--sense-max-occurrences",
                type=int,
                default=None,
                help="Cap occurrences per token during sense clustering.",
        )
        parser.add_argument(
                "--sense-approx-assign",
                action="store_true",
                help="Approximate sense assignment when capping occurrences.",
        )
        parser.add_argument("--seed", type=int, default=13, help="Random seed for subsampling/clustering.")
        parser.add_argument(
                "--io-workers",
                type=int,
                default=4,
                help="Worker threads for file IO.",
        )
        parser.add_argument(
                "--fast-tokenize",
                action="store_true",
                help="Use a regex tokenizer instead of NLTK for speed.",
        )
        parser.add_argument("--log-file", type=Path, default=None)
        _script_dir = Path(__file__).resolve().parent
        parser.add_argument(
                "--wandb-env",
                type=Path,
                default=_script_dir.parent.parent / "wandb.env",
                help="Optional .env-style file with WANDB_* settings.",
        )
        parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases tracking.")
        parser.add_argument("--wandb-project", type=str, default="cbow-sensevec")
        parser.add_argument("--wandb-entity", type=str, default=None)
        parser.add_argument("--wandb-run-name", type=str, default=None)
        parser.add_argument(
                "--show-examples",
                type=int,
                default=0,
                help="Log qualitative predictions for N test samples.",
        )
        parser.add_argument(
                "--example-seed",
                type=int,
                default=13,
                help="Random seed for qualitative sample selection.",
        )
        parser.add_argument(
                "--no-download",
                action="store_true",
                help="Disable automatic dataset downloads.",
        )
        parser.add_argument("--verbose", action="store_true")
        return parser


def main() -> None:
        args = build_arg_parser().parse_args()
        config = IMDBConfig(
                dataset_root=args.dataset_root,
                max_train=args.max_train,
                max_test=args.max_test,
                max_features=args.max_features,
                vector_size=args.vector_size,
                min_count=args.min_count,
                min_df=args.min_df,
                sense_eps=args.sense_eps,
                sense_min_samples=args.sense_min_samples,
                sense_max_occurrences=args.sense_max_occurrences,
                sense_approx_assign=args.sense_approx_assign,
                seed=args.seed,
                io_workers=args.io_workers,
                fast_tokenize=args.fast_tokenize,
        )
        run_pipeline(
                config,
                verbose=args.verbose,
                log_file=args.log_file,
                wandb_env=args.wandb_env,
                allow_download=not args.no_download,
                show_examples=args.show_examples,
                example_seed=args.example_seed,
                wandb_enabled=args.wandb,
                wandb_project=args.wandb_project,
                wandb_entity=args.wandb_entity,
                wandb_run_name=args.wandb_run_name,
        )


if __name__ == "__main__":
        main()
