*This project has been created as part of the 42 curriculum by ayamhija.*

# RAG Against the Machine

## Description

This is a question-answering system for the vLLM 0.10.1 codebase. You ask it
something like *"how does the block manager evict blocks?"* and it finds the
relevant pieces of source code, then writes an answer based on what it found.

The problem it solves is that a language model only knows what it was trained on.
vLLM 0.10.1 wasn't in Qwen's training data, so asking Qwen directly gets you
plausible nonsense. Instead of retraining anything, I let the model look things up
first. That's Retrieval-Augmented Generation, and it has four steps:

1. **Index** — read the corpus, cut it into chunks, build something searchable.
2. **Retrieve** — score every chunk against the question, keep the best k.
3. **Augment** — pull the text of those chunks into the model's prompt.
4. **Generate** — Qwen3-0.6B reads the prompt and answers.

Retrieval uses TF-IDF, not embeddings, so search runs in milliseconds on a CPU.
Generation uses a local model, so nothing leaves the machine.

The interesting part isn't the generation. It's finding the right two or three
snippets out of fifteen thousand.

## Instructions

You need Python 3.10+, [uv](https://docs.astral.sh/uv/), and more disk space than
your campus home directory probably has. See the disk section below before you
start — I lost an afternoon to it.

```bash
uv sync
```

Then put the data where the code expects it. None of this is in the repo:

```
data/
├── raw/vllm-0.10.1/          # the vLLM source tree from the attachments
├── processed/                # index.pkl goes here, created by `index`
├── datasets/
│   ├── UnansweredQuestions/  # dataset_docs_public.json, dataset_code_public.json
│   └── AnsweredQuestions/    # same filenames, with the correct sources
└── output/                   # created by search_dataset / answer_dataset
```

Rename the grader to `moulinette` and `chmod +x` it.

To check the code:

```bash
make lint
```

That runs `flake8 .` and `mypy .` with the flags from the subject. Both pass. The
exclusions live in `.flake8` and `mypy.ini` rather than in the Makefile, so the
commands stay exactly as the subject writes them.

### Disk space (read this first)

The default Linux `torch` wheel drags in the whole NVIDIA CUDA stack — about 3 GB
of libraries this project never runs, because generation is pinned to CPU. On a
campus machine that alone blows the home quota.

Two things fix it. First, `pyproject.toml` pins torch to the PyTorch CPU index, so
`uv sync` pulls ~1 GB instead of ~6 GB. Second, move the caches off your home
directory:

```bash
./setup_caches.sh
source ~/.zshrc
```

That script symlinks `~/.cache/uv` and `~/.cache/huggingface` into `/goinfre`.
It's safe to re-run and it moves existing cache contents rather than deleting them.
`/goinfre` is machine-local, so run it again whenever you switch machines. The
Qwen weights are 1.5 GB and will download once per machine.

If you skip this, the model download dies at 90-odd percent with a confusing error
about `pytorch_model.bin`. The real cause is a disk-space warning printed just
above it.

## Example usage

Build the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

```
Chunking:   100%|██████████| 1969/1969 [00:05<00:00, 357.88file/s]
Tokenizing: 100%|██████████| 15737/15737 [00:16<00:00, 930.99chunk/s]
Ingestion complete! Indexed 15737 chunks under data/processed/
```

Ask one question:

```bash
uv run python -m src search "PagedAttention block manager" --k 5
```

```
data/raw/vllm-0.10.1/tests/core/block/test_block_manager.py [4556:6556]
data/raw/vllm-0.10.1/tests/core/block/e2e/test_correctness.py [9539:11539]
data/raw/vllm-0.10.1/vllm/attention/backends/rocm_flash_attn.py [1249:1995]
...
```

Run a whole dataset. Scope the output directory by dataset — the public datasets
share filenames, so dumping everything in one folder overwrites your earlier runs:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Score it with the official grader:

```bash
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

Or with my own implementation of the same metric:

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10
```

Generate answers:

```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 5

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

The single-question command takes about 20 seconds. The batch takes about 36
minutes for 100 questions, so don't start it five minutes before your defense.

Every path is a CLI argument. Nothing is hard-coded.

## System architecture

Seven files in `src/`, each with one job:

- `__main__.py` — the Fire CLI. A dictionary maps command names to functions.
- `models.py` — the Pydantic models, plus a frozen `Chunk` dataclass.
- `chunking.py` — cuts files into pieces of at most `max_chunk_size`.
- `indexer.py` — builds the two TF-IDF matrices and saves them.
- `search.py` — loads the index, scores, ranks, batches datasets, computes recall.
- `generation.py` — assembles the prompt and talks to Qwen.
- `__init__.py` — empty, needed for `python -m src`.

The data flows one way:

```
data/raw/vllm-0.10.1/
      │  chunking.py
      ▼
  Chunk objects          (file_path, first, last, text)
      │  indexer.py
      ▼
data/processed/index.pkl
      │  search.py
      ▼
 list[MinimalSource]     (file_path + character range)
      │  generation.py
      ▼
   answer JSON
```

Every stage hands the next one a Pydantic model, so a malformed dataset gets
rejected with a readable message instead of exploding three functions later.
`Chunk` is a frozen dataclass — once built, nothing can quietly edit its text or
offsets.

The index is one pickle containing both fitted vectorizers, both sparse matrices,
the full chunk text, and a parallel list of source locations. Row `i` of each
matrix belongs to `sources[i]`. Both lists are appended inside the same loop, which
is the only reason that stays true.

## Chunking strategy

The subject asks for two strategies, and the reason is obvious once you try one.
Cutting a Python file every 2000 characters gives you fragments like:

```python
def calculate_total(
    items
```

...and the rest in the next chunk. Useless to the model.

**Python files** get parsed with the built-in `ast` module. I walk the top-level
nodes and cut at the boundaries of `FunctionDef`, `AsyncFunctionDef` and
`ClassDef`. If a file won't parse, it falls back to fixed-size cutting. If it parses
but has no definitions at all — a plain script — the whole file gets split by size.

The annoying bit is that `ast` gives you line numbers and the grader wants
character indexes. So I build a prefix-sum table:

```python
line_start = [0]
for line in content.splitlines(keepends=True):
    line_start.append(line_start[-1] + len(line))
```

`line_start[n]` is now the character offset of line `n+1`.

**Markdown and text files** share one strategy, as the subject specifies. I scan
line by line and start a new section at each `#` heading, but only once the current
section has at least 100 characters. Without that threshold, a run of consecutive
headings produces a pile of tiny chunks. Plain `.txt` has no headings, so the scan
never fires and the whole file becomes one section that gets split by size — which
is the right answer for text with no structure.

Anything still over `max_chunk_size` gets split again. That second split counts
from zero within the section, so a helper adds the section's starting offset back:

```python
first = piece.first + offset
last  = piece.last + offset
```

Miss this and every chunk points at the wrong part of the file. I checked it
directly: for all 15737 chunks, `file_content[first:last]` reproduces `chunk.text`
exactly. Zero mismatches.

**No overlap.** Consecutive chunks don't share text. That was a choice, not an
oversight — see Design decisions.

## Retrieval method

TF-IDF turns each chunk into a row of numbers. Each column is a term. The weight
is term frequency times inverse document frequency:

- **TF** rewards a term appearing often in *this* chunk. With `sublinear_tf=True`
  the count becomes `1 + log(tf)`, so saying "memory" 100 times doesn't score 100
  times higher than saying it once.
- **IDF** punishes terms that appear everywhere. "the" is worth nothing.
  "PagedAttention" is worth a lot.

The subject warns that questions and code rarely share words, and that turned out
to be the whole problem. So I built two indexes over the same chunks:

| Index | Analyser | N-grams | What it catches |
|---|---|---|---|
| Word | word, English stopwords | 1–2 | prose and phrases like `memory pool` |
| Character | `char_wb` | 3–5 | identifier fragments like `vll`, `llm` |

The character index is the one that earns the code score. If a question asks about
`vllm_engine` and the code writes `vllm` and `engine` separately, the word index
scores zero. The character index still matches. `min_df=2` throws away patterns
that appear in only one chunk, which are mostly noise.

Scoring is a dot product:

```python
query_vector = vectorizer.transform([query])
word_scores  = matrix.dot(query_vector.T)
```

Multiply matching columns, add them up. A chunk scores for the terms it *shares*
with the question. Note `transform`, not `fit_transform` — the column order was
frozen at index time and must not shift, or the question's row stops lining up with
the chunks' rows.

The two score families are on unrelated scales, so I rescale the character scores
to the word scores' maximum before mixing:

```python
char_scores *= word_scores.max() / char_scores.max()
scores = 0.75 * word_scores + 0.25 * char_scores
```

Words lead, characters get a smaller say. Then:

```python
top = np.argsort(scores)[::-1][:k]
return [sources[i] for i in top]
```

`argsort` returns *positions*, not scores. That's what lets me look up the file
paths afterwards.

My `evaluate` command reproduces the grader's rule: a correct source counts as
found if a retrieved span is in the same file and reaches an IoU of 0.05, where
IoU is shared characters divided by the total span covered. Its numbers match the
moulinette's.

## Performance analysis

Measured on a CPU-only campus machine, `--max_chunk_size 2000`, `--k 10`.

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| docs | 100 | 0.500 | 0.780 | **0.870** | 0.910 |
| code | 99 | 0.263 | 0.424 | **0.545** | 0.606 |

Both thresholds are met: docs needs 0.80, code needs 0.50.

| Operation | Limit | Measured |
|---|---|---|
| Indexing the corpus | 5 min | ~21 s |
| Retrieval, 100 questions | — | ~6 s |
| Retrieval, 200 questions | 90 s | ~12 s |
| Answer generation, 100 questions | none | ~36 min |

Timings vary a lot between campus machines — the same index build took 4 seconds
on one and 21 on another. Both are far inside the budget, so I stopped worrying
about it.

**Why code scores 32 points lower than docs.** This is the part I find most
interesting. Documentation is written in the same vocabulary as the questions.
A question about "configuring the OpenAI server" shares real words with a page
titled *OpenAI Compatible Server*. Code doesn't. The question says *"how does the
block manager evict blocks"* and the source says `def _evict_locked_blocks(self)`.
There's genuinely less lexical overlap, and the character index only partly closes
the gap.

The code margin is also thinner: +0.045 versus +0.070 for docs. That's the fragile
number in this project, and it's the honest limit of a purely lexical approach.
Semantic embeddings would be the real fix.

**Chunk size.** Everything above uses 2000, the maximum the grader accepts.
Smaller chunks are legal; to measure the effect:

```bash
uv run python -m src index --max_chunk_size 1000
# then re-run search_dataset and the moulinette
```

The trade-off is precision against coverage. Smaller chunks localise evidence more
sharply, but a reference span can straddle two chunks, and you end up with more
chunks to search.

**Answer quality.** Answers are grounded in what was retrieved and usually on
point:

> **Q:** What HTTP endpoint is used to dynamically load a LoRA adapter in vLLM?
> **A:** The HTTP endpoint used to dynamically load a LoRA adapter in vLLM is
> `/v1/load_lora_adapter`.

But Qwen3-0.6B is small and it shows. One question about an evaluation command got
the answer `lm_eval` and nothing else. When retrieval lands on the right file the
model usually extracts the right fact; when retrieval is weak, the answer inherits
that weakness. Which is the point of the exercise, really.

## Design decisions

**TF-IDF instead of BM25.** Both are allowed. scikit-learn's TF-IDF is sparse,
fast and already written, which kept my code small and the index build well inside
the time limit. BM25's saturation tuning adds knobs I'd have had to justify without
a clear win at this corpus size.

**Two indexes rather than one.** A word index alone misses identifier fragments.
A character index alone is noisy on prose. Blending them covers both, and the
character half is the main reason code recall clears its bar at all.

**75/25.** Words are the stronger signal so they lead; characters act as a
tie-breaker and a safety net. Rescaling before blending matters more than the exact
weights — without it the two families aren't comparable and the numbers are
meaningless.

**No chunk overlap.** I dropped it deliberately. Overlap means more chunks, a
bigger index, slower search, and messier offset arithmetic. Since the AST and
heading splitters already cut at natural boundaries, the risk of severing an
identifier is low. Recall without overlap comfortably clears both thresholds, so I
took the simpler code. If a reviewer disagrees, that's a fair argument — but it's a
trade-off I measured rather than a default I accepted.

**Pickle for the index.** The fitted vectorizers and sparse matrices are Python
objects. Pickle stores them as-is, so search restores a ready-to-query index with
no recomputation. That's what turns a 21-second build into millisecond queries.

**Load the index once per command.** My first version re-read the pickle for every
question. Hoisting that out of the loop was the single biggest speedup in batch
search.

**Relative paths, always.** The grader compares `file_path` verbatim. Absolute
paths would embed my home directory and never match anything.

**Import torch lazily.** `torch` and `transformers` are imported inside
`AnswerGenerator.__init__`, not at module scope. So `index`, `search` and
`evaluate` never pay that import cost, and don't need the deep-learning stack
installed at all.

**CPU-only torch.** Covered above. It's a real engineering decision, not a
workaround: the code calls `.to("cpu")` anyway, so the CUDA libraries were dead
weight.

**Deterministic decoding.** `do_sample=False` makes answers reproducible, which
matters when someone re-runs your command. `enable_thinking=False` stops Qwen3
emitting a long chain of thought before the actual answer.

**Rank-ordered context.** Chunks go into the prompt best-first, so the strongest
evidence survives the 4096-token truncation.

**No bonuses.** I looked at all five and decided the mandatory part being solid and
explainable was worth more to me than an extra feature I'd struggle to defend.
Caching is the one I'd add next — it's a dictionary and it can't change recall.

## Challenges faced

**Line numbers versus character offsets.** `ast` reports lines, the grader wants
characters. The prefix-sum table fixed the conversion. The subtler bug was that
splitting an already-extracted section restarts counting at zero, so offsets have
to be shifted back to whole-file coordinates. I verified this by asserting that
every chunk's text matches `file_content[first:last]` on disk. It does, for all
15737.

**Verbatim path matching.** Absolute paths give you a recall of zero while your
output still looks perfectly valid. That's a nasty failure mode — nothing errors,
you just score nothing. Normalising every path relative to the project root fixed
it.

**Linters eating the corpus.** The subject mandates `flake8 .` and `mypy .`.
Pointed at the repo root, mypy walked into `data/raw/vllm-0.10.1/`, found two files
both named `utils.py`, and refused to continue. flake8 would have linted two
thousand files of someone else's code. The fix was configuration rather than
changing the commands: exclusions in `.flake8` and `mypy.ini`, so the Makefile still
matches the subject word for word.

**A mypy error that wasn't a bug.** `self._model.to("cpu")` got rejected because
transformers decorates `.to()` with `functools.wraps`, and mypy loses track of
`self` through the decorator — it decided the first argument should be a
`PreTrainedModel`, not a string. `typing.cast(Any, ...)` on the loaded model sorts
it out. Worth understanding rather than silencing with a blanket ignore.

**Disk space, twice.** First `uv sync` died extracting `nvidia-cublas` with "No
space left on device". Then, after moving the uv cache, the Qwen download died at
91% because the Hugging Face cache was still in my home directory. Both came down
to the same thing: several gigabytes of data and a small quota. CPU-only torch plus
`setup_caches.sh` fixed it properly. `/goinfre` being machine-local also means
re-running the script every time I moved to a different lab machine, which caught
me out more than once.

**Never crashing on bad input.** The CLI gets probed with empty queries, whitespace
queries, nonsense strings, `k=0`, negative `k`, missing files, malformed JSON, an
existing directory passed as an output path, and unwritable paths. All of them
print a clear message and exit cleanly. File writes are wrapped in
`try/except OSError`, which covers permission errors, is-a-directory and a full
disk in one clause.

**CPU generation is slow.** About 20 seconds per answer. There's no time limit on
generation in the subject, but it makes a live demo of `answer_dataset` impractical.
I demo the single-question command instead.

## Resources

### References

- [scikit-learn `TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [scikit-learn text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [Python `ast` module](https://docs.python.org/3/library/ast.html)
- [Pydantic](https://docs.pydantic.dev/latest/)
- [Python Fire](https://github.com/google/python-fire)
- [tqdm](https://tqdm.github.io/)
- [Qwen/Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers generation guide](https://huggingface.co/docs/transformers/main/en/llm_tutorial)
- [uv](https://docs.astral.sh/uv/)
- [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall)
- [vLLM docs](https://docs.vllm.ai/) — the corpus being indexed

### How AI was used

AI (Claude) was used as a development tool, following the subject's AI chapter.
Concretely:

- **First implementation.** An AI agent produced the initial working version of
  every module.
- **Refactoring.** I had it rewrite that version into something I could read:
  nested comprehensions became explicit loops, duplicated save logic collapsed into
  one helper, the index load moved out of the per-question loop.
- **Debugging.** It diagnosed the transformers/mypy `cast` problem and the
  linters-crawling-the-corpus problem.
- **Explaining.** Most of the work was going through the code line by line —
  what a dataclass is, why Pydantic validates, what the dot product actually
  computes, why `argsort` returns positions. I traced the search on a tiny
  two-chunk example until I could predict the output myself.
- **Test planning.** It drafted the pre-submission checklist of commands and edge
  cases.
- **This README.** It helped structure and draft the text.

The decisions that changed the code were mine. I removed chunk overlap because the
complexity wasn't buying measurable recall. I removed `lint-strict` because it only
reported missing third-party stubs. I merged `helpers.py` into `search.py` because
a separate file for one function wasn't earning its place. And I kept the retrieval
maths untouched through the whole refactor, because it already passed and I wasn't
going to risk that for elegance.

Every number here came from running the commands in this README. The recall figures
were checked against the provided `moulinette`, and my own `evaluate` reproduces
them — which is the part I'd point to if asked whether I understand the metric.

## Make targets

| Target | What it does |
|---|---|
| `make install` | `uv sync` |
| `make run` | `uv run python -m src $(ARGS)` |
| `make debug` | runs the CLI under `pdb` |
| `make lint` | `flake8 .` and `mypy .` with the required flags |
| `make clean` | removes caches and generated output |
