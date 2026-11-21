import os
import pickle
from pathlib import Path

from .models import Chunk, MinimalSource
from .chunking import chunk_python_file, chunk_markdown_file
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_paths(root: str, files: list[str]) -> list[str]:
    """Return supported source files below a directory."""

    paths: list = []
    for file in files:
        file_path = os.path.join(root, file)
        _, ext = os.path.splitext(file_path)
        if ext.lower() in (".py", ".md", ".txt"):
            paths.append(file_path)
    return paths


def build_indexer(
    target_directory: str = "data/raw/vllm-0.10.1",
    max_chunk_size: int = 2000,
    index_path: str = "data/processed/index.pkl",
) -> None:
    """Build and persist a TF-IDF index for the target corpus."""
    if max_chunk_size <= 0:
        print("ERROR: max_chunk_size must be greater than zero")
        return
    if not Path(target_directory).is_dir():
        print(f"ERROR: corpus directory not found: {target_directory}")
        return

    # Step 1: You have books → All files in vllm-0.10.1/
    all_paths: list[str] = []
    for root, dirs, files in os.walk(target_directory):
        paths = create_paths(root, files)
        if paths:
            all_paths.extend(paths)

    # Step 2: Read and Chunk Files
    all_chunks: list[Chunk] = []
    minimal_sources: list[MinimalSource] = []
    for f_path in tqdm(all_paths, desc="Chunking files"):
        _, ext = os.path.splitext(f_path)
        if ext.lower() == ".py":
            chunks = chunk_python_file(f_path, max_chunk_size)
        else:
            chunks = chunk_markdown_file(f_path, max_chunk_size)
        relative_path = Path(f_path).resolve().relative_to(
            PROJECT_ROOT
        ).as_posix()
        normalized_chunks = [
            Chunk(
                file_path=relative_path,
                first=chunk.first,
                last=chunk.last,
                text=chunk.text,
            )
            for chunk in chunks
        ]
        for chunk in normalized_chunks:
            minimal_source = MinimalSource(
                file_path=chunk.file_path,
                first_character_index=chunk.first,
                last_character_index=chunk.last
            )
            minimal_sources.append(minimal_source)
        all_chunks.extend(normalized_chunks)

    # Step 3: Building and Saving TF-IDF Index

    # 1. Extract text from each chunk
    texts = []
    for chunk in all_chunks:
        texts.append(chunk.text)
    print(f"Collected {len(texts)} texts")

    # 2. Create the Vectorizer
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    if not texts:
        print("ERROR: no supported source chunks found")
        return
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f"Matrix shape: {tfidf_matrix.shape}")
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )
    char_matrix = char_vectorizer.fit_transform(texts)
    print(f"Character matrix shape: {char_matrix.shape}")

    # 3. Write the dictionary into index.pkl
    output_path = Path(index_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "vectorizer": vectorizer,
        "matrix": tfidf_matrix,
        "char_vectorizer": char_vectorizer,
        "char_matrix": char_matrix,
        "chunks": all_chunks,
        "sources": minimal_sources,
    }
    with output_path.open("wb") as f:
        pickle.dump(data, f)
    print(f"Ingestion complete! Index saved to {output_path}")
