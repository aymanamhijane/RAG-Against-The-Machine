*This project has been created as part of the 42 curriculum by ayamhija.*

# RAG Against the Machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the
**vLLM 0.10.1** codebase.

A language model only knows what it was trained on. Instead of retraining it, this
system lets it look up the right evidence at answer time. It runs in four stages:

1. **Indexing** — read the corpus, split it into chunks, build a searchable index.
2. **Retrieval** — score every chunk against a question, return the top-k locations.
3. **Augmentation** — load the text of those chunks into the model's context.
4. **Generation** — a local `Qwen/Qwen3-0.6B` model writes an answer from that context.

Retrieval is **lexical (TF-IDF)**, not neural, so search runs in milliseconds on a
CPU-only machine. Answers are grounded in real file locations that can be verified.

The system is driven by a Python Fire CLI and validated with Pydantic models.

---

## Instructions

### Requirements

- Python **3.10+**
- **[uv](https://docs.astral.sh/uv/)** — the only package manager used
- Roughly **8 GB** of free disk space (PyTorch stack + model weights)
- A CPU is sufficient; no GPU is required or used

### Installation

```bash
uv sync
```

This installs everything from `uv.lock`, including `torch` and `transformers`.
The first run downloads several gigabytes; subsequent runs are instant.

### Expected data layout

The corpus, datasets and weights are **not** committed to this repository. Place
them as follows before running:

```
data/
├── raw/vllm-0.10.1/          # the provided vLLM source tree
├── processed/                # created by `index`
├── datasets/
│   ├── UnansweredQuestions/  # dataset_docs_public.json, dataset_code_public.json
│   └── AnsweredQuestions/    # same names, with ground-truth sources
└── output/                   # created by search_dataset / answer_dataset
    ├── search_results/<DatasetScope>/
    └── search_results_and_answer/<DatasetScope>/
```

Rename the provided grader to `moulinette` and make it executable:

```bash
chmod +x moulinette
```

### Linting

```bash
make lint
```

Runs `flake8 .` and `mypy .` with the flags required by the subject. Both pass with
zero errors. Exclusions for the corpus and virtual environment live in `.flake8`
and `mypy.ini`, so the commands themselves match the subject verbatim.

---

## Example usage

### 1. Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

```
Chunking files: 100%|███████████████████| 1969/1969 [00:04<00:00, 421.04it/s]
Collected 15738 texts
Matrix shape: (15738, 491450)
Character matrix shape: (15738, 323530)
Ingestion complete! Index saved to data/processed/index.pkl
```

### 2. Search a single question

```bash
uv run python -m src search "PagedAttention block manager" --k 5
```

```
data/raw/vllm-0.10.1/tests/core/block/test_block_manager.py [4556:6556]
data/raw/vllm-0.10.1/tests/core/block/e2e/test_correctness.py [9539:11539]
data/raw/vllm-0.10.1/vllm/attention/backends/rocm_flash_attn.py [1249:1995]
...
```

### 3. Search a whole dataset

Always scope `--save_directory` by dataset: the public datasets share file names.

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 4. Score with the official grader

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

### 5. Check recall with the built-in evaluator

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10
```

### 6. Answer one question

```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 5
```

### 7. Answer a whole dataset

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

> Generation runs on CPU and takes roughly **20 seconds per question**. Expect
> around 35 minutes for a 100-question dataset.

Every input and output path is a CLI argument. Nothing is hard-coded.

---

## System architecture

```
data/raw/vllm-0.10.1/
        │
        │  chunking.py    two strategies: Python (AST) / Markdown-text
        ▼
    Chunk objects       file_path, first, last, text
        │
        │  indexer.py     TF-IDF: word matrix + character matrix
        ▼
data/processed/index.pkl
        │
        │  search.py      score every chunk, rank, take top-k
        ▼
  list[MinimalSource]   file_path + character range
        │
        │  generation.py  build context, ask Qwen3-0.6B
        ▼
   answer JSON          StudentSearchResultsAndAnswer
```

| Module | Responsibility |
|---|---|
| `src/__main__.py` | Fire CLI. Maps command names to functions. |
| `src/models.py` | Pydantic models and the frozen `Chunk` dataclass. |
| `src/chunking.py` | Splits files into chunks of at most `max_chunk_size`. |
| `src/indexer.py` | Builds both TF-IDF matrices and persists the index. |
| `src/search.py` | Index loading, scoring, dataset batching, recall evaluation. |
| `src/generation.py` | Context assembly and the Qwen model wrapper. |

**Data contracts.** Every stage exchanges Pydantic models, so a malformed dataset
or result file is rejected with a clear message rather than a crash. `Chunk` is a
`@dataclass(frozen=True)`: once created, its text and offsets cannot be mutated.

**Index contents.** A single pickle holds the two fitted vectorizers, the two
sparse matrices, the full chunk text, and the parallel list of source locations.
Row `i` of each matrix corresponds to `sources[i]`; both lists are appended in the
same loop to guarantee alignment.

---

## Chunking strategy

The subject requires two distinct strategies, because code and prose do not break
apart the same way.

### Python files — AST boundaries

Cutting a `.py` file every N characters would slice functions in half, leaving
fragments the model cannot interpret. Instead the file is parsed with Python's
built-in `ast` module, and cuts are made at the boundaries of top-level
`FunctionDef`, `AsyncFunctionDef` and `ClassDef` nodes.

`ast` reports **line numbers**, but the grader compares **character indexes**. A
prefix-sum table converts one to the other:

```python
line_start = [0]
for line in content.splitlines(keepends=True):
    line_start.append(line_start[-1] + len(line))
```

If a file fails to parse (`SyntaxError`), it falls back to fixed-size splitting.
If it parses but contains no definitions — a plain script — the whole file is
split by size.

### Markdown and text files — heading boundaries

`.md` and `.txt` share one strategy. The file is scanned line by line and a new
section begins at each `#` heading, provided the current section already holds at
least 100 characters. That threshold prevents runs of consecutive headings from
producing tiny, useless chunks.

Plain `.txt` has no headings, so the scanner never fires and the whole file
becomes a single section, which is then split by size. This is the correct
behaviour: unstructured text has no boundaries to respect.

### Size limit and offset translation

Any section longer than `max_chunk_size` (default **2000**) is split further.
Because that second split counts from zero within the section, a helper adds the
section's starting offset back:

```python
first = piece.first + offset
last  = piece.last + offset
```

Without this translation, chunks would point at the wrong region of the file and
recall would collapse. **No chunk ever exceeds `max_chunk_size`** — verified
against the produced output (maximum observed span: exactly 2000).

### No overlap

Consecutive chunks do not overlap. This was a deliberate trade-off, discussed
under *Design decisions*.

---

## Retrieval method

### TF-IDF

Each chunk becomes a row of numbers; each column is a term. The weight is
**term frequency × inverse document frequency**:

- **TF** — how often the term appears in this chunk. With `sublinear_tf=True` the
  count is dampened to `1 + log(tf)`, so a word repeated 100 times does not score
  100 times higher.
- **IDF** — how rare the term is across the corpus. `the`, `is`, `and` carry almost
  no weight; `PagedAttention` carries a lot.

### Two indexes

Questions and code rarely use the same words. A question may paraphrase an idea,
or quote an identifier verbatim. One index cannot serve both well, so two are
built over the same chunks:

| Index | Analyser | N-grams | Purpose |
|---|---|---|---|
| Word | word, English stopwords | 1–2 | prose and phrases (`memory pool`) |
| Character | `char_wb` | 3–5 | identifiers and substrings (`vll`, `llm`) |

The character index matches `vllm_engine` even when the code writes `vllm` and
`engine` separately — the word index would score that zero. `min_df=2` discards
character patterns appearing in only one chunk, which are mostly noise.

Resulting shapes on the full corpus: **15 738 × 491 450** (word) and
**15 738 × 323 530** (character), both sparse.

### Scoring and ranking

```python
query_vector = vectorizer.transform([query])       # same frozen columns
word_scores  = matrix.dot(query_vector.T)          # multiply, then add
```

The dot product multiplies matching columns and sums them, so a chunk scores for
the terms it *shares* with the question. The query uses `transform`, never
`fit_transform`: the column order was fixed at index time and must not change.

The two score families live on different scales, so the character scores are
rescaled to the word scores' maximum before blending:

```python
char_scores *= word_scores.max() / char_scores.max()
scores = 0.75 * word_scores + 0.25 * char_scores
```

Words lead; character evidence has a smaller say. Finally:

```python
top = np.argsort(scores)[::-1][:k]
return [sources[i] for i in top]
```

`argsort` returns **positions**, not scores — which is what allows a lookup into
the source list.

### Recall measurement

The built-in `evaluate` command reproduces the grader's rule: a correct source
counts as found when a retrieved span is in the **same file** and reaches an
**IoU of at least 0.05**.

```
IoU = shared characters / total span covered
```

Its output matches the moulinette exactly on both datasets.

---

## Performance analysis

All figures measured on a CPU-only campus machine with `--max_chunk_size 2000`
and `--k 10`.

### Recall

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| docs | 100 | 0.500 | 0.790 | **0.870** | 0.910 |
| code | 99 | 0.263 | 0.424 | **0.545** | 0.606 |

| Threshold | Required | Achieved | Margin |
|---|---|---|---|
| docs recall@5 | ≥ 0.80 | 0.870 | +0.070 |
| code recall@5 | ≥ 0.50 | 0.545 | +0.045 |

### Speed

| Operation | Limit | Measured |
|---|---|---|
| Indexing the full corpus | ≤ 5 min | **~4 s** |
| Retrieval, 100 docs questions | — | ~3 s |
| Retrieval, 99 code questions | — | ~4 s |
| Retrieval, 200 questions | ≤ 90 s | **~7 s** |
| Answer generation, 100 questions | no limit | ~36 min |

Retrieval is roughly **13× faster** than the throughput budget. Two choices make
this possible: sparse matrix arithmetic instead of text scanning, and loading the
index **once per command** rather than once per question.

### Why code scores lower than docs

The 32-point gap between docs and code recall is the most interesting result.

Documentation is written in the same vocabulary as the questions: a question
about "configuring the OpenAI server" shares real words with a page titled
*OpenAI Compatible Server*. Code does not. A question asks *"how does the block
manager evict blocks"* while the source says `def _evict_locked_blocks(self)`.
Lexical overlap is genuinely weaker, and the character index only partly closes
that gap.

The code margin (+0.045) is also thinner than the docs margin. This is the
system's most fragile number, and the honest limitation of a purely lexical
approach. Semantic embeddings — bonus 1 — is the natural next step.

### Effect of chunk size

All reported scores use the default **2000 characters**, the maximum the grader
accepts. Smaller chunks are legal and can be measured with:

```bash
uv run python -m src index --max_chunk_size 1000
uv run python -m src search_dataset --dataset_path <dataset> --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
./moulinette evaluate_student_search_results <results> <ground_truth> \
  --k 10 --max_context_length 2000
```

The trade-off is precision against coverage: smaller chunks localise evidence
more sharply, but a reference span may straddle two chunks, and more chunks means
a larger index.

### Answer quality

Answers are grounded in the retrieved text and generally on point, for example:

> **Q:** What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?
> **A:** The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is
> `/v1/load_lora_adapter`.

The mandatory `Qwen/Qwen3-0.6B` model has real reasoning limits. Some answers are
terse to the point of being unhelpful — one question about an evaluation command
returned only `lm_eval`. Where retrieval lands on the right file, the model
usually extracts the right fact; where retrieval is weak, the answer inherits that
weakness. This is consistent with the subject's note that grading prioritises
retrieval quality and grounding over final phrasing.

---

## Design decisions

**TF-IDF rather than BM25.** Both are permitted. TF-IDF is available in
scikit-learn as a sparse, battle-tested implementation, which keeps the code small
and the indexing step well inside the time budget. BM25's saturation tuning would
add parameters without a clear gain at this corpus size.

**Two indexes instead of one.** The subject warns that questions and code share
few words. A word index alone misses identifier fragments; a character index alone
is noisy on prose. Blending them covers both cases, and the character index is the
main reason code recall clears its threshold at all.

**75/25 weighting.** Words are the stronger signal, so they lead. The character
index acts as a tie-breaker and a safety net for identifiers. Rescaling before
blending is essential — without it the two families are on unrelated scales and
the weights would be meaningless.

**No chunk overlap.** Overlap increases the chunk count, the index size and the
search cost, and it complicates offset arithmetic. Because the AST and heading
splitters already cut at natural boundaries, the risk of severing a critical
identifier is low. Measured recall without overlap comfortably exceeds both
thresholds, so simplicity and maintainability were preferred.

**Pickle for persistence.** The fitted vectorizers and sparse matrices are Python
objects. `pickle` stores them directly, so search restores a ready-to-query index
with no recomputation. This is what turns a 4-second build into millisecond
queries.

**Load the index once per command.** The first implementation re-read the pickle
for every question. Hoisting the load out of the loop removed the dominant cost
in batch search.

**Relative paths, always.** The grader compares `file_path` verbatim. Absolute
paths would embed the author's home directory and never match, so every path is
stored relative to the project root with forward slashes.

**Lazy `torch` import.** `torch` and `transformers` are imported inside
`AnswerGenerator.__init__`, not at module scope. `index`, `search` and `evaluate`
therefore never pay that import cost — or require the deep-learning stack at all.

**Deterministic decoding.** `do_sample=False` makes answers reproducible, which
matters when a reviewer re-runs the same command. `enable_thinking=False` suppresses
Qwen3's chain-of-thought preamble so the output is the answer itself.

**Rank-ordered context.** Retrieved chunks are placed in the prompt best-first, so
the strongest evidence appears earliest and survives the 4096-token truncation.

**Scope.** No bonus features are implemented. The effort went into a correct,
robust mandatory pipeline that stays explainable.

---

## Challenges faced

**Character offsets versus line numbers.** `ast` gives line numbers; the grader
wants character ranges. The first instinct — count characters per line on the fly
— is both slow and easy to get wrong. A prefix-sum table solved it. The subtler bug
was that splitting an already-extracted section restarts counting at zero, so
offsets must be shifted back to whole-file coordinates. This was verified
directly: for every chunk, `file_content[first:last]` reproduces `chunk.text`
exactly, with zero mismatches across the corpus.

**Verbatim path matching.** Absolute paths silently produce a recall of zero — the
output looks valid, but no file ever matches. Normalising every path relative to
the project root fixed it, and a validation script now asserts that every emitted
path starts with `data/raw/`.

**Linters crawling the corpus.** The subject mandates `flake8 .` and `mypy .`.
Pointed at the repository root, mypy walked into `data/raw/vllm-0.10.1/` and aborted
on duplicate `utils` modules; flake8 would have linted 2 000 files of someone
else's code. The fix was configuration, not command changes: exclusions in
`.flake8` and `mypy.ini` keep the Makefile commands word-for-word identical to the
subject while skipping the corpus.

**A mypy error that was not a bug.** `self._model.to("cpu")` was rejected because
transformers decorates `.to()` with `functools.wraps`, and mypy loses track of
`self` through the decorator. `typing.cast(Any, ...)` on the loaded model resolves
it. This is a genuine type-checker limitation, not a runtime problem — worth
understanding rather than silencing with a blanket ignore.

**Never crashing on bad input.** The CLI is probed with empty queries, whitespace
queries, nonsense strings, `k=0`, negative `k`, missing files, malformed JSON, an
existing directory passed as an output path, and unwritable paths. Every case
prints a clear `ERROR:` or `WARNING:` and exits cleanly. File writes are wrapped in
`try/except OSError`, which covers permission errors, is-a-directory errors and a
full disk in one clause.

**CPU generation cost.** Roughly 20 seconds per answer, so 100 questions take about
36 minutes. There is no time limit on generation in the subject, but it makes live
demonstration impractical; the single-query `answer` command is the sensible demo.

**Model limits.** A 0.6B model sometimes answers with a bare identifier instead of
a sentence. Improving the prompt helped less than improving retrieval, which
reinforced the project's central lesson: in RAG, finding the right evidence
matters more than the phrasing that follows.

---

## Resources

### References

- [TF-IDF — scikit-learn `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Text feature extraction — scikit-learn user guide](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [Python `ast` module](https://docs.python.org/3/library/ast.html)
- [Pydantic documentation](https://docs.pydantic.dev/latest/)
- [Python Fire](https://github.com/google/python-fire)
- [tqdm](https://tqdm.github.io/)
- [Qwen/Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Hugging Face Transformers — generation](https://huggingface.co/docs/transformers/main/en/llm_tutorial)
- [uv documentation](https://docs.astral.sh/uv/)
- [Recall and precision in information retrieval](https://en.wikipedia.org/wiki/Precision_and_recall)
- [vLLM documentation](https://docs.vllm.ai/) — the indexed corpus

### How AI was used

AI assistance (Claude) was used as a development tool, in line with the subject's
AI instructions. Specifically:

| Task | What AI did |
|---|---|
| Initial implementation | Produced a first working version of all modules. |
| Refactoring | Rewrote that version into simpler, commented code: nested comprehensions became explicit loops, duplicated save logic was consolidated, the index load was hoisted out of per-question loops. |
| Debugging | Diagnosed the `transformers`/mypy `cast` issue and the linter-crawling-the-corpus problem. |
| Test planning | Drafted the pre-submission checklist of commands and edge cases. |
| Documentation | Helped structure and draft this README. |

The review process mattered more than the generation. Every module was walked
through line by line, and the retrieval algorithm was traced by hand on a small
worked example — chunks as rows, the question as a row, the dot product as
"multiply and add", `argsort` returning positions rather than scores — until each
step could be explained without reference to the code.

Two decisions came out of that review rather than out of the AI: **removing chunk
overlap**, because the added complexity was not justified by the measured recall,
and **keeping the retrieval maths unchanged** during refactoring, since it already
met both thresholds and altering it would have risked a passing result for no
benefit.

All numbers in this README were produced by running the commands above, and the
recall figures were cross-checked against the provided `moulinette`. The built-in
`evaluate` command reproduces them exactly, which is the strongest available
evidence that the metric is understood rather than copied.

---

## Make targets

| Target | Action |
|---|---|
| `make install` | `uv sync` |
| `make run` | `uv run python -m src $(ARGS)` |
| `make debug` | Run the CLI under `pdb` |
| `make lint` | `flake8 .` and `mypy .` with the required flags |
| `make clean` | Remove caches and generated output |