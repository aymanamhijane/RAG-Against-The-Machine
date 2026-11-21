*This project has been created as part of the 42 curriculum by ayamhija.*

# RAG Against the Machine

## Description

This project implements a Retrieval-Augmented Generation (RAG) pipeline for
answering questions about the vLLM codebase. It indexes Python, Markdown, and
text files, retrieves relevant source ranges with lexical TF-IDF ranking, and
uses Qwen/Qwen3-0.6B to generate grounded answers.

## Architecture

The pipeline has four stages:

1. Indexing reads the corpus and creates source-aware chunks.
2. Retrieval ranks chunks with word and character TF-IDF.
3. Augmentation loads the retrieved chunk text as model context.
4. Generation asks Qwen to answer using only that context.

The index is persisted under `data/processed/` and search results use the
required Pydantic models.

## Instructions

Install dependencies with:

```bash
uv sync
```

Build the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

Search one question:

```bash
uv run python -m src search \
  --query "How do I configure the OpenAI server?" \
  --k 5
```

Search a dataset:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 5 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Evaluate retrieval:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 5
```

Generate one answer:

```bash
uv run python -m src answer \
  --query "What method generates embeddings?" \
  --k 5
```

Generate answers for a saved search result:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## Chunking strategy

Python files are parsed with the `ast` module. Top-level classes, functions,
and async functions are kept as semantic units and split further when they
exceed `max_chunk_size`. Files without definitions and files with syntax errors
use fixed-size chunks.

Markdown and text files are divided at headings when a section is sufficiently
large. Oversized sections are split into chunks. Character offsets are retained
so every result identifies its original source range, and no chunk exceeds the
configured maximum.

## Retrieval method

Retrieval combines two TF-IDF indexes:

- word unigrams and bigrams, with English stop words and sublinear term
  frequency;
- character n-grams, which improve matching of code identifiers.

The final score is `0.75 * word_score + 0.25 * character_score`. Results are
ranked in descending order and the top `k` source locations are returned.

## Performance analysis

With the provided corpus and `max_chunk_size=2000`, indexing completed in
approximately 14 seconds. Searching 100-question docs and code datasets took
approximately 42 seconds each on the development machine.

Measured public-dataset recall:

- Docs recall@5: 0.870
- Code recall@5: 0.545

These exceed the mandatory targets of 0.800 for docs and 0.500 for code.

## Design decisions

- Pydantic models validate all data exchanged between pipeline stages.
- Repository-relative POSIX paths are stored because evaluation compares paths
  verbatim.
- The default chunk limit is 2000 characters to satisfy the evaluator context
  limit.
- The answer model is loaded lazily so indexing and retrieval do not require
  model initialization.
- Search results are persisted before answer generation, allowing retrieval to
  be evaluated independently.

## Challenges faced

The main challenges were preserving exact character offsets, preventing
absolute paths from entering output, and matching code identifiers that may not
share the same wording as a question. AST chunking, offset translation,
repository-relative paths, word bigrams, and character n-grams address these
problems.

## Resources and AI usage

Resources:

- vLLM documentation and source code
- Python `ast` documentation
- scikit-learn TF-IDF documentation
- Pydantic documentation
- Hugging Face Transformers documentation
- Qwen/Qwen3-0.6B model documentation

AI was used for explaining RAG concepts, reviewing implementation choices,
suggesting edge cases, and helping interpret retrieval metrics. The generated
code and changes were reviewed, tested, and understood during development.

## Make targets

```bash
make install
make run
make debug
make lint
make clean
```
