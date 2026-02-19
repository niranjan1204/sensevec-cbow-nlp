from __future__ import annotations

"""Wikipedia WSD pipeline.

This script consolidates the extraction, preprocessing, and sense clustering
steps into a single entry point with subcommands.
"""

import argparse
import gzip
import logging
import os
import re
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
from gensim.models import Word2Vec
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.cluster import DBSCAN

try:
    import wandb
except Exception:  # pragma: no cover - optional dependency
    wandb = None

LOGGER = logging.getLogger(__name__)

WIKI_ABSTRACTS_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-abstract.xml.gz"


@dataclass(frozen=True)
class ExtractConfig:
    """Configuration for extracting sentences from Wikipedia abstracts."""

    input_path: Path = Path("enwiki-latest-abstract.xml.gz")
    output_path: Path = Path("wiki-sentences.txt")
    min_chars: int = 100
    max_sentences: int | None = None


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for filtering sentences for WSD training."""

    input_path: Path = Path("wiki-sentences.txt")
    output_path: Path = Path("wsd_sentences.txt")
    targets: tuple[str, ...] = ("hard", "line", "interest")
    min_len: int = 20
    max_len: int = 500
    max_sentences: int | None = None


@dataclass(frozen=True)
class ClusterConfig:
    """Configuration for sense clustering."""

    data_path: Path = Path("wsd_sentences.txt")
    targets_path: Path = Path("words-test.txt")
    targets: tuple[str, ...] = ("hard", "line", "interest")
    max_sentences: int | None = None
    min_count: int = 10
    vector_size: int = 50
    eps: float = 0.001
    min_samples: int = 50


# =========================
# Utilities
# =========================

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
    config: dict,
) -> "wandb.sdk.wandb_run.Run | None":
    """Initialize Weights & Biases tracking when available."""

    if not enabled:
        return None
    if wandb is None:
        LOGGER.warning("Weights & Biases not installed. Run `pip install wandb` to enable tracking.")
        return None
    return wandb.init(project=project, entity=entity, name=run_name, config=config)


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


def ensure_wiki_dump(path: Path, allow_download: bool) -> None:
    """Ensure the Wikipedia abstracts dump exists locally, downloading if needed."""

    if path.exists():
        return

    if not allow_download:
        raise FileNotFoundError(
            f"Wikipedia dump not found at {path}. Enable downloads or provide an existing file."
        )

    if path.suffix == ".gz":
        download_file(WIKI_ABSTRACTS_URL, path)
        return

    gz_path = path.with_suffix(path.suffix + ".gz")
    download_file(WIKI_ABSTRACTS_URL, gz_path)
    LOGGER.info("Decompressing %s -> %s", gz_path, path)
    with gzip.open(gz_path, "rb") as source, path.open("wb") as target:
        shutil.copyfileobj(source, target)


# =========================
# Extract
# =========================

def extract_sentences(config: ExtractConfig) -> int:
    """Extract plain text sentences from a Wikipedia abstracts XML file."""

    total = 0
    config.output_path.write_text("", encoding="utf-8")
    if config.input_path.suffix == ".gz":
        input_handle = gzip.open(config.input_path, "rt", encoding="utf-8", errors="ignore")
    else:
        input_handle = config.input_path.open("r", encoding="utf-8", errors="ignore")
    with input_handle as infile, config.output_path.open("a", encoding="utf-8") as outfile:
        for line in infile:
            sent_list = re.findall(r"<abstract>([^|].*)</abstract>", line, re.S)
            if not sent_list:
                continue
            for sent in sent_list:
                sent = re.sub(r"[^a-zA-Z ]", "", sent)
                sent = re.sub(r"[ ]+", " ", sent)
                if len(sent) > config.min_chars:
                    outfile.write(sent.strip() + "\n")
                    total += 1
                    if config.max_sentences is not None and total >= config.max_sentences:
                        return total
    return total


# =========================
# Preprocess
# =========================

def tokenize_lines(lines: Iterable[str]) -> List[List[str]]:
    """Tokenize lines into word tokens."""

    return [word_tokenize(line) for line in lines]


def filter_sentences(
    tokenized: List[List[str]],
    targets: set[str],
    min_len: int,
    max_len: int,
) -> List[List[str]]:
    """Filter sentences to those containing target words and length constraints."""

    lemma = WordNetLemmatizer()
    output: List[List[str]] = []
    for sentence in tokenized:
        if not (min_len < len(sentence) < max_len):
            continue
        normalized: List[str] = []
        has_target = False
        for token in sentence:
            lemma_token = lemma.lemmatize(token.lower())
            if len(lemma_token) > 3:
                normalized.append(lemma_token)
            if lemma_token in targets:
                has_target = True
        if has_target and normalized:
            output.append(normalized)
    return output


def write_sentences(path: Path, sentences: Iterable[Iterable[str]]) -> int:
    """Write tokenized sentences to disk."""

    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for sentence in sentences:
            handle.write(" ".join(sentence))
            handle.write("\n")
            count += 1
    return count


def preprocess_sentences(config: PreprocessConfig) -> int:
    """Load raw sentences and filter/lemmatize for WSD training."""

    raw_text = config.input_path.read_text(encoding="utf-8", errors="ignore").lower()
    lines = [line for line in raw_text.split("\n") if line.strip()]
    tokenized = tokenize_lines(lines)
    filtered = filter_sentences(tokenized, set(config.targets), config.min_len, config.max_len)
    if config.max_sentences is not None and len(filtered) > config.max_sentences:
        filtered = filtered[: config.max_sentences]
    return write_sentences(config.output_path, filtered)


# =========================
# Cluster
# =========================

def preprocess_wsd(text: str) -> List[List[str]]:
    """Tokenize WSD sentences file into word lists."""

    lines = [line for line in text.split("\n") if line.strip()]
    tokenized = [word_tokenize(line) for line in lines]
    LOGGER.info("Dataset Size: %s", len(tokenized))
    return tokenized


def build_context_vectors(
    tokenized: Sequence[Sequence[str]],
    min_count: int,
    vector_size: int,
) -> tuple[list[list[np.ndarray]], list[list[str]], set[str]]:
    """Build context vectors and filtered tokens."""

    model = Word2Vec(
        tokenized,
        min_count=min_count,
        vector_size=vector_size,
        workers=os.cpu_count() or 1,
    )
    vocab = set(model.wv.index_to_key)
    LOGGER.info("Vocabulary Size: %s", len(vocab))

    filtered_tokens: List[List[str]] = []
    for sentence in tokenized:
        filtered_tokens.append([token for token in sentence if token in vocab and len(token) > 2])

    local = np.zeros((len(filtered_tokens), vector_size), dtype=np.float32)
    for i, sentence in enumerate(filtered_tokens):
        for token in sentence:
            local[i] += model.wv[token]
        local[i] /= len(sentence) + 1

    context_vectors: List[List[np.ndarray]] = []
    for i, sentence in enumerate(filtered_tokens):
        context_vectors.append([model.wv[token] + local[i] for token in sentence])
    return context_vectors, filtered_tokens, vocab


def cluster_senses(
    context_vecs: Sequence[Sequence[np.ndarray]],
    tokens: List[List[str]],
    target_vocab: Sequence[str],
    eps: float,
    min_samples: int,
) -> List[List[str]]:
    """Cluster occurrences per target word and append a sense suffix."""

    for word in target_vocab:
        batch: List[np.ndarray] = []
        for i, sentence in enumerate(tokens):
            for j, token in enumerate(sentence):
                if token == word:
                    batch.append(context_vecs[i][j])

        if len(batch) < min_samples:
            LOGGER.debug("Skipping %s (only %s contexts)", word, len(batch))
            continue

        model = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = model.fit_predict(batch)

        idx = 0
        for i, sentence in enumerate(tokens):
            for j, token in enumerate(sentence):
                if token == word:
                    tokens[i][j] = f"{token}_{labels[idx]}"
                    idx += 1
    return tokens


def load_targets(path: Path, fallback: Sequence[str], vocab: set[str]) -> List[str]:
    """Load target words from a file or fall back to a list, filtered by vocab."""

    if path.exists():
        raw = [line.strip() for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    else:
        raw = list(fallback)
    return [target for target in raw if target in vocab]


def cluster_pipeline(config: ClusterConfig) -> dict:
    """Run sense clustering and return metrics for each target sense."""

    data = config.data_path.read_text(encoding="utf-8", errors="ignore")
    if config.max_sentences is not None:
        data = "\n".join(data.splitlines()[: config.max_sentences])
    tokenized = preprocess_wsd(data)
    context, words, vocab = build_context_vectors(tokenized, min_count=config.min_count, vector_size=config.vector_size)
    targets = load_targets(config.targets_path, config.targets, vocab)
    LOGGER.info("Clustering %s target words", len(targets))
    clustered = cluster_senses(context, words, targets, eps=config.eps, min_samples=config.min_samples)

    LOGGER.info("Training final Word2Vec model")
    model = Word2Vec(
        clustered,
        min_count=max(2, config.min_count // 2),
        vector_size=config.vector_size,
        workers=os.cpu_count() or 1,
    )

    sense_count = 0
    for word in targets:
        sense_id = 0
        while True:
            sense_key = f"{word}_{sense_id}"
            if sense_key not in model.wv:
                break
            similar = model.wv.most_similar_cosmul(sense_key)
            LOGGER.info("%s -> %s", sense_key, similar)
            sense_id += 1
            sense_count += 1

    return {
        "target_count": len(targets),
        "sense_count": sense_count,
        "vocab_size": len(vocab),
    }


# =========================
# CLI
# =========================

def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser with subcommands."""

    parser = argparse.ArgumentParser(description="Wikipedia WSD pipeline")
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument(
        "--wandb-env",
        type=Path,
        default=Path("wandb.env"),
        help="Optional .env-style file with WANDB_* settings.",
    )
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases tracking.")
    parser.add_argument("--wandb-project", type=str, default="cbow-sensevec")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Disable automatic dump downloads.",
    )
    parser.add_argument("--verbose", action="store_true")

    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_parser = subparsers.add_parser("extract", help="Extract sentences from Wikipedia abstracts XML")
    extract_parser.add_argument("--input", type=Path, default=ExtractConfig.input_path)
    extract_parser.add_argument("--output", type=Path, default=ExtractConfig.output_path)
    extract_parser.add_argument("--min-chars", type=int, default=ExtractConfig.min_chars)
    extract_parser.add_argument("--max-sentences", type=int, default=ExtractConfig.max_sentences)

    preprocess_parser = subparsers.add_parser("preprocess", help="Filter and lemmatize sentences")
    preprocess_parser.add_argument("--input", type=Path, default=PreprocessConfig.input_path)
    preprocess_parser.add_argument("--output", type=Path, default=PreprocessConfig.output_path)
    preprocess_parser.add_argument("--targets", nargs="+", default=list(PreprocessConfig.targets))
    preprocess_parser.add_argument("--min-len", type=int, default=PreprocessConfig.min_len)
    preprocess_parser.add_argument("--max-len", type=int, default=PreprocessConfig.max_len)
    preprocess_parser.add_argument("--max-sentences", type=int, default=PreprocessConfig.max_sentences)

    cluster_parser = subparsers.add_parser("cluster", help="Cluster word senses")
    cluster_parser.add_argument("--data", type=Path, default=ClusterConfig.data_path)
    cluster_parser.add_argument("--targets", type=Path, default=ClusterConfig.targets_path)
    cluster_parser.add_argument(
        "--targets-list",
        nargs="+",
        default=None,
        help="Optional list of target words to cluster (overrides --targets).",
    )
    cluster_parser.add_argument("--max-sentences", type=int, default=ClusterConfig.max_sentences)
    cluster_parser.add_argument("--min-count", type=int, default=ClusterConfig.min_count)
    cluster_parser.add_argument("--vector-size", type=int, default=ClusterConfig.vector_size)
    cluster_parser.add_argument("--eps", type=float, default=ClusterConfig.eps)
    cluster_parser.add_argument("--min-samples", type=int, default=ClusterConfig.min_samples)

    full_parser = subparsers.add_parser("full", help="Run extract -> preprocess -> cluster")
    full_parser.add_argument("--xml", type=Path, default=ExtractConfig.input_path)
    full_parser.add_argument("--sentences", type=Path, default=ExtractConfig.output_path)
    full_parser.add_argument("--wsd-output", type=Path, default=PreprocessConfig.output_path)
    full_parser.add_argument("--targets", nargs="+", default=list(PreprocessConfig.targets))
    full_parser.add_argument("--min-chars", type=int, default=ExtractConfig.min_chars)
    full_parser.add_argument("--max-sentences", type=int, default=ExtractConfig.max_sentences)
    full_parser.add_argument("--min-len", type=int, default=PreprocessConfig.min_len)
    full_parser.add_argument("--max-len", type=int, default=PreprocessConfig.max_len)
    full_parser.add_argument("--min-count", type=int, default=ClusterConfig.min_count)
    full_parser.add_argument("--vector-size", type=int, default=ClusterConfig.vector_size)
    full_parser.add_argument("--eps", type=float, default=ClusterConfig.eps)
    full_parser.add_argument("--min-samples", type=int, default=ClusterConfig.min_samples)
    full_parser.add_argument("--words-test", type=Path, default=ClusterConfig.targets_path)
    full_parser.add_argument(
        "--targets-list",
        nargs="+",
        default=None,
        help="Optional list of target words to cluster (overrides --words-test).",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(args.verbose, args.log_file)
    load_env_file(args.wandb_env)

    wandb_run = init_wandb(
        args.wandb,
        args.wandb_project,
        args.wandb_entity,
        args.wandb_run_name,
        {"command": args.command},
    )

    if args.command == "extract":
        config = ExtractConfig(
            input_path=args.input,
            output_path=args.output,
            min_chars=args.min_chars,
            max_sentences=args.max_sentences,
        )
        ensure_wiki_dump(config.input_path, allow_download=not args.no_download)
        count = extract_sentences(config)
        LOGGER.info("Wrote %s sentences to %s", count, config.output_path)
        if wandb_run is not None:
            wandb_run.log({"extract_count": count})
            wandb_run.finish()
        return

    if args.command == "preprocess":
        config = PreprocessConfig(
            input_path=args.input,
            output_path=args.output,
            targets=tuple(args.targets),
            min_len=args.min_len,
            max_len=args.max_len,
            max_sentences=args.max_sentences,
        )
        count = preprocess_sentences(config)
        LOGGER.info("Wrote %s filtered sentences to %s", count, config.output_path)
        if wandb_run is not None:
            wandb_run.log({"preprocess_count": count, "target_count": len(args.targets)})
            wandb_run.finish()
        return

    if args.command == "cluster":
        targets_list = tuple(args.targets_list) if args.targets_list else ClusterConfig.targets
        config = ClusterConfig(
            data_path=args.data,
            targets_path=args.targets,
            targets=targets_list,
            max_sentences=args.max_sentences,
            min_count=args.min_count,
            vector_size=args.vector_size,
            eps=args.eps,
            min_samples=args.min_samples,
        )
        metrics = cluster_pipeline(config)
        if wandb_run is not None:
            wandb_run.log(metrics)
            wandb_run.finish()
        return

    if args.command == "full":
        targets_list = tuple(args.targets_list) if args.targets_list else tuple(args.targets)
        extract_config = ExtractConfig(
            input_path=args.xml,
            output_path=args.sentences,
            min_chars=args.min_chars,
            max_sentences=args.max_sentences,
        )
        ensure_wiki_dump(extract_config.input_path, allow_download=not args.no_download)
        preprocess_config = PreprocessConfig(
            input_path=args.sentences,
            output_path=args.wsd_output,
            targets=targets_list,
            min_len=args.min_len,
            max_len=args.max_len,
            max_sentences=args.max_sentences,
        )
        cluster_config = ClusterConfig(
            data_path=args.wsd_output,
            targets_path=args.words_test,
            targets=targets_list,
            max_sentences=args.max_sentences,
            min_count=args.min_count,
            vector_size=args.vector_size,
            eps=args.eps,
            min_samples=args.min_samples,
        )
        extract_count = extract_sentences(extract_config)
        LOGGER.info("Wrote %s sentences to %s", extract_count, extract_config.output_path)
        pre_count = preprocess_sentences(preprocess_config)
        LOGGER.info("Wrote %s filtered sentences to %s", pre_count, preprocess_config.output_path)
        metrics = cluster_pipeline(cluster_config)
        if wandb_run is not None:
            wandb_run.log(
                {
                    "extract_count": extract_count,
                    "preprocess_count": pre_count,
                    **metrics,
                }
            )
            wandb_run.finish()
        return


if __name__ == "__main__":
    main()
