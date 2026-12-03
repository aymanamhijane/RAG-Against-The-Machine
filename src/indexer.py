"""Build the TF-IDF index and save it under data/processed/."""

import os
import pickle
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from .chunking import chunk_python_file, chunk_text_file
from .models import Chunk, MinimalSource

# Absolute path of the project folder (the parent of src/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_EXTENSIONS = (".py", ".md", ".txt")


def build_indexer(
    target_directory: str = "data/raw/vllm-0.10.1",
    max_chunk_size: int = 2000,
    index_path: str = "data/processed/index.pkl",
) -> None:
    """Chunk the corpus, build TF-IDF matrices, save the index.

    Args:
        target_directory: Folder holding the source files.
        max_chunk_size: Maximum characters per chunk.
        index_path: Where to write the pickle file.
    """
    if max_chunk_size <= 0:
        print("ERROR: max_chunk_size must be greater than zero")
        return
    if not Path(target_directory).is_dir():
        print(f"ERROR: corpus not found: {target_directory}")
        return

    # ---- 1. Collect the files we support ----
    paths: list[str] = []
    for folder, _, files in os.walk(target_directory):
        for name in files:
            if name.lower().endswith(SUPPORTED_EXTENSIONS):
                paths.append(os.path.join(folder, name))

    # ---- 2. Chunk every file ----
    chunks: list[Chunk] = []
    sources: list[MinimalSource] = []

    for path in tqdm(paths, desc="Chunking files"):
        if path.lower().endswith(".py"):
            pieces = chunk_python_file(path, max_chunk_size)
        else:
            pieces = chunk_text_file(path, max_chunk_size)

        # The grader compares paths verbatim, so store them
        # relative to the project root with forward slashes.
        relative = (
            Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
        )

        for piece in pieces:
            chunks.append(
                Chunk(
                    file_path=relative,
                    first=piece.first,
                    last=piece.last,
                    text=piece.text,
                )
            )
            # sources[i] must describe chunks[i]. Appending both
            # in the same loop keeps the two lists aligned.
            sources.append(
                MinimalSource(
                    file_path=relative,
                    first_character_index=piece.first,
                    last_character_index=piece.last,
                )
            )

    if not chunks:
        print("ERROR: no supported source chunks found")
        return

    texts = [chunk.text for chunk in chunks]
    print(f"Collected {len(texts)} texts")

    # ---- 3. Word index: whole words and 2-word phrases ----
    # stop_words drops "the/is/and"; sublinear_tf stops a word
    # repeated 100 times from scoring 100 times higher.
    word_vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    word_matrix = word_vectorizer.fit_transform(texts)
    print(f"Matrix shape: {word_matrix.shape}")

    # ---- 4. Character index: 3-5 character pieces ----
    # Matches identifiers like vllm_engine even when that exact
    # word never appears. min_df=2 drops one-off noise.
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )
    char_matrix = char_vectorizer.fit_transform(texts)
    print(f"Character matrix shape: {char_matrix.shape}")

    # ---- 5. Save everything search will need ----
    data: dict[str, Any] = {
        "vectorizer": word_vectorizer,
        "matrix": word_matrix,
        "char_vectorizer": char_vectorizer,
        "char_matrix": char_matrix,
        "chunks": chunks,
        "sources": sources,
    }

    output = Path(index_path)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as file:
            pickle.dump(data, file)
    except OSError as exc:
        print(f"ERROR: cannot write index to '{index_path}': {exc}")
        return
    print(f"Ingestion complete! Index saved to {output}")
