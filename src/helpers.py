import json

from .models import RagDataset
from pydantic import ValidationError


def load_dataset(path: str) -> RagDataset | None:
    """
    Load a dataset from a JSON file.

    Args:
        path (str): The path to the JSON file.

    Returns:
        The validated dataset, or None when loading fails.
    """

    try:
        with open(path, "r", encoding="utf-8") as file:
            raw_data = json.load(file)
        dataset = RagDataset.model_validate(raw_data)
        return dataset
    except FileNotFoundError:
        print(f"ERROR: dataset not found: {path}")
        return None
    except (json.JSONDecodeError, ValidationError, OSError) as exc:
        print(f"ERROR: invalid dataset '{path}': {exc}")
        return None
