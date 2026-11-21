import json
import pickle
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from tqdm import tqdm

from .models import (
    MinimalAnswer,
    MinimalSource,
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .helpers import load_dataset
from .generation import (
    DEFAULT_MODEL,
    AnswerGenerator,
    load_context,
)


def find_sources(query: str, k: int, index_path: str) -> list[MinimalSource]:
    """Return the top-k sources for a query."""

    # 1. load the pickle (keep your try/except)
    try:
        with open(index_path, "rb") as f:
            data = pickle.load(f)
    except FileNotFoundError:
        print("ERROR: index not found. Run the 'index' command first")
        return []
    except (pickle.UnpicklingError, ValueError, EOFError):
        print("ERROR: index file is corrupted. Run the 'index' command again")
        return []

    # 2. compute scores
    vectorizer = data["vectorizer"]
    matrix = data["matrix"]
    query_vec = vectorizer.transform([query])
    word_scores = matrix.dot(query_vec.T).toarray().flatten()
    char_vectorizer = data.get("char_vectorizer")
    char_matrix = data.get("char_matrix")
    if char_vectorizer is not None and char_matrix is not None:
        char_query = char_vectorizer.transform([query])
        char_scores = char_matrix.dot(char_query.T).toarray().flatten()
        if word_scores.max() > 0 and char_scores.max() > 0:
            char_scores *= word_scores.max() / char_scores.max()
        scores = 0.75 * word_scores + 0.25 * char_scores
    else:
        scores = word_scores
    if scores.max() == 0:
        print("WARNING: no results matched your query")
        return []

    # 3. pick top_indexes
    top_indexes = np.argsort(scores)[::-1][:k]
    sources = data["sources"]
    return [sources[i] for i in top_indexes]


def search(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/index.pkl",
) -> None:
    """Print the top-k sources for a query."""

    if k <= 0:
        print("ERROR: k must be greater than zero")
        return

    if not query.strip():
        print("ERROR: query must not be empty")
        return

    results = find_sources(query, k, index_path)
    for s in results:
        print(
            f"{s.file_path} "
            f"[{s.first_character_index}:{s.last_character_index}]"
        )


def search_dataset(
    dataset_path: str,
    save_directory: str,
    k: int,
    index_path: str = "data/processed/index.pkl",
) -> None:

    if k <= 0:
        print("ERROR: k must be greater than zero")
        return

    dataset: RagDataset | None = load_dataset(dataset_path)

    if dataset is None:
        return

    results: list[MinimalSearchResults] = []
    for question in tqdm(dataset.rag_questions, desc="Searching questions"):
        sources = find_sources(question.question, k, index_path)
        node = MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=sources,
        )
        results.append(node)
    student_results = StudentSearchResults(
        search_results=results,
        k=k,
    )

    output_directory = Path(save_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / Path(dataset_path).name
    output_path.write_text(
        student_results.model_dump_json(indent=2),
        encoding="utf-8",
    )
    print(f"Saved results to {output_path}")


def _sources_overlap(
    expected: MinimalSource,
    retrieved: MinimalSource,
) -> bool:
    """Return whether two source spans meet the overlap threshold."""
    if expected.file_path != retrieved.file_path:
        return False
    intersection = max(
        0,
        min(expected.last_character_index, retrieved.last_character_index)
        - max(expected.first_character_index, retrieved.first_character_index),
    )
    union = max(
        expected.last_character_index,
        retrieved.last_character_index,
    ) - min(
        expected.first_character_index,
        retrieved.first_character_index,
    )
    return union > 0 and intersection / union >= 0.05


def _recall_at_k(
    student_results: StudentSearchResults,
    expected_by_id: dict[str, list[MinimalSource]],
    k: int,
) -> float:
    """Calculate mean source recall for the first k retrieved results."""
    recalls: list[float] = []
    for result in student_results.search_results:
        expected_sources = expected_by_id.get(result.question_id, [])
        if not expected_sources:
            continue
        retrieved_sources = result.retrieved_sources[:k]
        found = sum(
            any(
                _sources_overlap(expected, retrieved)
                for retrieved in retrieved_sources
            )
            for expected in expected_sources
        )
        recalls.append(found / len(expected_sources))
    return sum(recalls) / len(recalls) if recalls else 0.0


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
    k: int = 5,
) -> None:
    """Report recall at several cutoffs against an answered dataset."""
    if k <= 0:
        print("ERROR: k must be greater than zero")
        return
    try:
        student_results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(encoding="utf-8")
        )
    except (
        FileNotFoundError,
        OSError,
        json.JSONDecodeError,
        ValidationError,
    ) as exc:
        print(f"ERROR: invalid student search results: {exc}")
        return

    dataset = load_dataset(dataset_path)
    if dataset is None:
        print(f"ERROR: unable to load answered dataset: {dataset_path}")
        return
    expected_by_id = {
        question.question_id: question.sources
        for question in dataset.rag_questions
        if hasattr(question, "sources")
    }
    if not expected_by_id:
        print("ERROR: dataset contains no answered questions")
        return

    cutoffs = sorted(set((1, 3, 5, k)))
    for cutoff in cutoffs:
        score = _recall_at_k(student_results, expected_by_id, cutoff)
        print(f"Recall@{cutoff}: {score:.3f}")


def answer(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/index.pkl",
    model_name: str = DEFAULT_MODEL,
) -> None:
    """Answer one query using the retrieved source context."""
    if not query.strip():
        print("ERROR: query must not be empty")
        return
    if k <= 0:
        print("ERROR: k must be greater than zero")
        return
    sources = find_sources(query, k, index_path)
    if not sources:
        print("ERROR: no sources found for query")
        return
    try:
        context = load_context(index_path, sources)
        generator = AnswerGenerator(model_name)
        result = MinimalAnswer(
            question_id="single-query",
            question=query,
            retrieved_sources=sources,
            answer=generator.answer(query, context),
        )
        print(
            StudentSearchResultsAndAnswer(
                search_results=[result],
                k=k,
            ).model_dump_json(indent=2)
        )
    except (OSError, KeyError, RuntimeError) as exc:
        print(f"ERROR: answer generation failed: {exc}")


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
    index_path: str = "data/processed/index.pkl",
    model_name: str = DEFAULT_MODEL,
) -> None:
    """Generate answers for a saved dataset search result."""
    try:
        student_results = StudentSearchResults.model_validate_json(
            Path(student_search_results_path).read_text(encoding="utf-8")
        )
        generator = AnswerGenerator(model_name)
        answers: list[MinimalAnswer] = []
        for result in tqdm(
            student_results.search_results,
            desc="Generating answers",
        ):
            context = load_context(
                index_path,
                result.retrieved_sources,
            )
            answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=generator.answer(result.question, context),
                )
            )
    except (
        FileNotFoundError,
        OSError,
        json.JSONDecodeError,
        ValidationError,
        KeyError,
        RuntimeError,
    ) as exc:
        print(f"ERROR: answer dataset failed: {exc}")
        return

    output_directory = Path(save_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    output_path = output_directory / Path(student_search_results_path).name
    output_path.write_text(
        StudentSearchResultsAndAnswer(
            search_results=answers,
            k=student_results.k,
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    print(f"Saved answers to {output_path}")
