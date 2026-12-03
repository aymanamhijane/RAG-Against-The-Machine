"""Retrieval, batch commands, and local recall evaluation."""

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError
from tqdm import tqdm

from .generation import (
    DEFAULT_MODEL,
    AnswerGenerator,
    build_context,
)
from .models import (
    AnsweredQuestion,
    RagDataset,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


def load_dataset(path: str) -> RagDataset | None:
    """Read a dataset JSON file and validate its shape.

    Args:
        path: Path to the JSON file.

    Returns:
        The dataset, or None if it could not be read.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = json.load(file)
        return RagDataset.model_validate(raw)
    except FileNotFoundError:
        print(f"ERROR: dataset not found: {path}")
        return None
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"ERROR: invalid dataset '{path}': {exc}")
        return None


def load_index(index_path: str) -> dict[str, Any] | None:
    """Read index.pkl from disk.

    Args:
        index_path: Path to the saved index.

    Returns:
        The index dictionary, or None on failure.
    """
    try:
        with open(index_path, "rb") as file:
            data: dict[str, Any] = pickle.load(file)
        return data
    except FileNotFoundError:
        print("ERROR: index not found. Run 'index' first")
        return None
    except (OSError, pickle.UnpicklingError, ValueError, EOFError):
        print("ERROR: index unreadable. Run 'index' again")
        return None


def find_sources(
    query: str,
    k: int,
    index_data: dict[str, Any],
) -> list[MinimalSource]:
    """Score every chunk against the query and return the best k.

    Args:
        query: The question.
        k: How many sources to return.
        index_data: The loaded index.

    Returns:
        Up to k source locations, best first.
    """
    # 1. Question -> a row of numbers, using the frozen columns.
    vectorizer = index_data["vectorizer"]
    query_vector = vectorizer.transform([query])

    # 2. Multiply matching columns and add: one score per chunk.
    matrix = index_data["matrix"]
    word_scores = matrix.dot(query_vector.T).toarray().flatten()

    # 3. The character index gets a 25% say.
    char_vectorizer = index_data.get("char_vectorizer")
    char_matrix = index_data.get("char_matrix")
    if char_vectorizer is not None and char_matrix is not None:
        char_query = char_vectorizer.transform([query])
        char_scores = (
            char_matrix.dot(char_query.T).toarray().flatten()
        )
        # The two score families use different scales. Rescale
        # the character scores so their best equals the word
        # best; otherwise 0.75/0.25 would be meaningless.
        if word_scores.max() > 0 and char_scores.max() > 0:
            char_scores *= word_scores.max() / char_scores.max()
        scores = 0.75 * word_scores + 0.25 * char_scores
    else:
        scores = word_scores

    # Nothing matched at all.
    if scores.max() == 0:
        return []

    # 4. Sort. argsort returns POSITIONS, not scores.
    top = np.argsort(scores)[::-1][:k]

    # 5. Positions -> file locations.
    sources: list[MinimalSource] = index_data["sources"]
    return [sources[i] for i in top]


def save_json(
    payload: StudentSearchResults | StudentSearchResultsAndAnswer,
    save_directory: str,
    source_path: str,
) -> None:
    """Write a results file, keeping the input file name.

    Args:
        payload: The validated results model.
        save_directory: Folder to write into.
        source_path: Input path, used only for its file name.
    """
    folder = Path(save_directory)
    path = folder / Path(source_path).name
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(
            payload.model_dump_json(indent=2), encoding="utf-8"
        )
    except OSError as exc:
        print(f"ERROR: cannot write '{path}': {exc}")
        return
    print(f"Saved results to {path}")


def search(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/index.pkl",
) -> None:
    """Print the top-k sources for a single query.

    Args:
        query: The question.
        k: How many sources to show.
        index_path: Path to the index.
    """
    if not query.strip():
        print("ERROR: query must not be empty")
        return
    if k <= 0:
        print("ERROR: k must be greater than zero")
        return

    index_data = load_index(index_path)
    if index_data is None:
        return

    results = find_sources(query, k, index_data)
    if not results:
        print("WARNING: no results matched your query")
        return

    for source in results:
        print(
            f"{source.file_path} "
            f"[{source.first_character_index}:"
            f"{source.last_character_index}]"
        )


def search_dataset(
    dataset_path: str,
    save_directory: str,
    k: int,
    index_path: str = "data/processed/index.pkl",
) -> None:
    """Search every question in a dataset and save the JSON.

    Args:
        dataset_path: Path to the questions JSON.
        save_directory: Folder for the results.
        k: Sources per question.
        index_path: Path to the index.
    """
    if k <= 0:
        print("ERROR: k must be greater than zero")
        return

    dataset = load_dataset(dataset_path)
    if dataset is None:
        return

    # Load the index ONCE, not once per question.
    index_data = load_index(index_path)
    if index_data is None:
        return

    results: list[MinimalSearchResults] = []
    for question in tqdm(
        dataset.rag_questions, desc="Searching questions"
    ):
        found = find_sources(question.question, k, index_data)
        results.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=found,
            )
        )

    save_json(
        StudentSearchResults(search_results=results, k=k),
        save_directory,
        dataset_path,
    )


def sources_match(
    expected: MinimalSource,
    retrieved: MinimalSource,
) -> bool:
    """Check if a retrieved span counts as finding the source.

    Same file, and overlap (IoU) of at least 0.05 — the same
    rule the moulinette uses.

    Args:
        expected: The correct source.
        retrieved: One of our results.

    Returns:
        True if it counts as found.
    """
    # A different file never counts.
    if expected.file_path != retrieved.file_path:
        return False

    # The part both ranges share.
    start = max(
        expected.first_character_index,
        retrieved.first_character_index,
    )
    end = min(
        expected.last_character_index,
        retrieved.last_character_index,
    )
    shared = max(0, end - start)

    # The full stretch the two ranges cover together.
    first = min(
        expected.first_character_index,
        retrieved.first_character_index,
    )
    last = max(
        expected.last_character_index,
        retrieved.last_character_index,
    )
    total = last - first

    if total <= 0:
        return False
    return shared / total >= 0.05


def recall_at_k(
    results: StudentSearchResults,
    expected_by_id: dict[str, list[MinimalSource]],
    k: int,
) -> float:
    """Average share of correct sources found in the top-k.

    Args:
        results: Our search results.
        expected_by_id: Correct sources keyed by question id.
        k: How many of our results to consider.

    Returns:
        Mean recall between 0.0 and 1.0.
    """
    scores: list[float] = []

    for result in results.search_results:
        expected = expected_by_id.get(result.question_id, [])
        if not expected:
            continue

        top = result.retrieved_sources[:k]
        found = 0
        for source in expected:
            for candidate in top:
                if sources_match(source, candidate):
                    found += 1
                    break  # count each correct source once
        scores.append(found / len(expected))

    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def evaluate(
    student_search_results_path: str,
    dataset_path: str,
    k: int = 5,
) -> None:
    """Print recall at several cutoffs, for your own testing.

    Args:
        student_search_results_path: Our results JSON.
        dataset_path: The ground-truth answered dataset.
        k: Largest cutoff to report.
    """
    if k <= 0:
        print("ERROR: k must be greater than zero")
        return

    try:
        text = Path(student_search_results_path).read_text(
            encoding="utf-8"
        )
        results = StudentSearchResults.model_validate_json(text)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"ERROR: invalid search results: {exc}")
        return

    dataset = load_dataset(dataset_path)
    if dataset is None:
        return

    # Only answered questions carry correct sources.
    expected_by_id: dict[str, list[MinimalSource]] = {}
    for question in dataset.rag_questions:
        if isinstance(question, AnsweredQuestion):
            expected_by_id[question.question_id] = question.sources

    if not expected_by_id:
        print("ERROR: dataset has no answered questions")
        return

    # A set removes duplicates when k is already 1, 3 or 5.
    for cutoff in sorted({1, 3, 5, k}):
        score = recall_at_k(results, expected_by_id, cutoff)
        print(f"Recall@{cutoff}: {score:.3f}")


def answer(
    query: str,
    k: int = 5,
    index_path: str = "data/processed/index.pkl",
    model_name: str = DEFAULT_MODEL,
) -> None:
    """Answer one query and print the JSON.

    Args:
        query: The question.
        k: How many sources to use.
        index_path: Path to the index.
        model_name: Hugging Face model identifier.
    """
    if not query.strip():
        print("ERROR: query must not be empty")
        return
    if k <= 0:
        print("ERROR: k must be greater than zero")
        return

    index_data = load_index(index_path)
    if index_data is None:
        return

    sources = find_sources(query, k, index_data)
    if not sources:
        print("ERROR: no sources found for query")
        return

    try:
        context = build_context(sources, index_data)
        generator = AnswerGenerator(model_name)
        result = MinimalAnswer(
            question_id="single-query",
            question=query,
            retrieved_sources=sources,
            answer=generator.answer(query, context),
        )
    except (OSError, KeyError, RuntimeError) as exc:
        print(f"ERROR: answer generation failed: {exc}")
        return

    print(
        StudentSearchResultsAndAnswer(
            search_results=[result], k=k
        ).model_dump_json(indent=2)
    )


def answer_dataset(
    student_search_results_path: str,
    save_directory: str,
    index_path: str = "data/processed/index.pkl",
    model_name: str = DEFAULT_MODEL,
) -> None:
    """Generate answers for a saved search-results file.

    Args:
        student_search_results_path: Our search results JSON.
        save_directory: Folder for the answers.
        index_path: Path to the index.
        model_name: Hugging Face model identifier.
    """
    try:
        text = Path(student_search_results_path).read_text(
            encoding="utf-8"
        )
        results = StudentSearchResults.model_validate_json(text)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        print(f"ERROR: invalid search results: {exc}")
        return

    index_data = load_index(index_path)
    if index_data is None:
        return

    answers: list[MinimalAnswer] = []
    try:
        # Load the model once, outside the loop.
        generator = AnswerGenerator(model_name)
        for result in tqdm(
            results.search_results, desc="Generating answers"
        ):
            context = build_context(
                result.retrieved_sources, index_data
            )
            answers.append(
                MinimalAnswer(
                    question_id=result.question_id,
                    question=result.question,
                    retrieved_sources=result.retrieved_sources,
                    answer=generator.answer(
                        result.question, context
                    ),
                )
            )
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        print(f"ERROR: answer generation failed: {exc}")
        return

    save_json(
        StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k
        ),
        save_directory,
        student_search_results_path,
    )
