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


if __name__ == "__main__":
    try:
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
        print(f"ERROR: {exc}")
        sys.exit(1)
