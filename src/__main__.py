"""Command-line entry point.

Run as: uv run python -m src <command> [options]
"""

import sys

import fire

from .indexer import build_indexer
from .search import (
    answer,
    answer_dataset,
    evaluate,
    search,
    search_dataset,
)

# Runs only when executed directly, not when imported.
if __name__ == "__main__":
    try:
        # The dictionary is a menu:
        #   key   = the word you type
        #   value = the function object (no parentheses!)
        # Fire reads the command line, finds the key, and calls
        # that function with the remaining flags as arguments.
        fire.Fire(
            {
                "index": build_indexer,
                "search": search,
                "search_dataset": search_dataset,
                "evaluate": evaluate,
                "answer": answer,
                "answer_dataset": answer_dataset,
            }
        )
    except ValueError as exc:
        # Never show a raw traceback; exit(1) signals failure.
        print(f"ERROR: {exc}")
        sys.exit(1)
