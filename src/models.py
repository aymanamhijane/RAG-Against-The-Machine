"""Data shapes shared by every stage of the pipeline."""

import uuid
from dataclasses import dataclass

from pydantic import BaseModel, Field


@dataclass(frozen=True)
class Chunk:
    """One piece of a file, plus where it sits in that file.

    frozen=True means it cannot be edited after creation, so a
    bug can never silently change a chunk's text or offsets.
    """

    file_path: str
    first: int
    last: int
    text: str


class MinimalSource(BaseModel):
    """A location in the corpus: a file plus a character range."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question with no answer yet."""

    # A unique id is generated for every new question.
    question_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())
    )
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question plus its correct sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset file: answered or unanswered questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """One question and the sources we retrieved for it."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Search results plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """The JSON file written by search_dataset."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """The JSON file written by answer_dataset."""

    search_results: list[MinimalAnswer]
    k: int
