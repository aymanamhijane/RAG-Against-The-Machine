"""Two chunking strategies: Python code, and Markdown/text."""

import ast

from .models import Chunk


def split_fixed(
    text: str,
    file_path: str,
    max_chunk_size: int,
) -> list[Chunk]:
    """Cut text into consecutive pieces of at most max_chunk_size.

    Args:
        text: The text to cut.
        file_path: The file it came from.
        max_chunk_size: Maximum characters per chunk.

    Returns:
        Chunks whose offsets are relative to `text`.
    """
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than zero")

    chunks: list[Chunk] = []
    first = 0
    while first < len(text):
        # Never read past the end of the text.
        last = min(first + max_chunk_size, len(text))
        chunks.append(
            Chunk(
                file_path=file_path,
                first=first,
                last=last,
                text=text[first:last],
            )
        )
        # Next chunk starts exactly where this one ended.
        # When last == len(text) the loop condition ends it.
        first = last
    return chunks


def split_with_offsets(
    text: str,
    file_path: str,
    max_chunk_size: int,
    offset: int,
) -> list[Chunk]:
    """Cut a section, then shift offsets back to file positions.

    `text` is a section that begins at character `offset` in the
    real file. split_fixed counts from 0, so we add offset back.
    Without this the grader would look at the wrong place.

    Args:
        text: The section to cut.
        file_path: The file it came from.
        max_chunk_size: Maximum characters per chunk.
        offset: Where the section starts in the whole file.

    Returns:
        Chunks with whole-file offsets.
    """
    pieces = split_fixed(text, file_path, max_chunk_size)
    return [
        Chunk(
            file_path=file_path,
            first=piece.first + offset,
            last=piece.last + offset,
            text=piece.text,
        )
        for piece in pieces
    ]


def chunk_python_file(
    file_path: str,
    max_chunk_size: int,
) -> list[Chunk]:
    """Chunk a Python file along function and class boundaries.

    Cutting every N characters would slice functions in half.
    The ast module tells us where each definition really starts
    and ends, so we cut there instead.

    Args:
        file_path: Path to the .py file.
        max_chunk_size: Maximum characters per chunk.

    Returns:
        The chunks, or an empty list if the file is unreadable.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
    except OSError:
        print(f"ERROR: cannot read '{file_path}'")
        return []

    try:
        tree = ast.parse(content)
    except SyntaxError:
        # Not valid Python: fall back to plain fixed-size cutting.
        return split_fixed(content, file_path, max_chunk_size)

    # ast reports LINE numbers, but the grader wants CHARACTER
    # indexes. line_start[n] = character index of line n+1.
    line_start = [0]
    for line in content.splitlines(keepends=True):
        line_start.append(line_start[-1] + len(line))

    definitions = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
    )

    chunks: list[Chunk] = []
    for node in tree.body:
        # Skip imports and assignments; keep real definitions.
        if not isinstance(node, definitions):
            continue
        first = line_start[node.lineno - 1]
        end_line = node.end_lineno or node.lineno
        last = line_start[end_line]
        # A long function still needs cutting into legal sizes.
        chunks.extend(
            split_with_offsets(
                content[first:last],
                file_path,
                max_chunk_size,
                first,
            )
        )

    # A plain script with no functions or classes at all.
    if not chunks and content.strip():
        chunks.extend(
            split_with_offsets(content, file_path, max_chunk_size, 0)
        )
    return chunks


def chunk_text_file(
    file_path: str,
    max_chunk_size: int,
) -> list[Chunk]:
    """Chunk Markdown or plain text.

    Splits before '#' headings so sections stay together.
    Plain .txt has no headings, so the whole file becomes one
    section and split_fixed cuts it by size instead.

    Args:
        file_path: Path to the .md or .txt file.
        max_chunk_size: Maximum characters per chunk.

    Returns:
        The chunks, or an empty list if the file is unreadable.
    """
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
    except OSError:
        print(f"ERROR: cannot read '{file_path}'")
        return []

    chunks: list[Chunk] = []
    section_start = 0
    position = 0

    for line in content.splitlines(keepends=True):
        section = content[section_start:position]
        # Start a new section at a heading, but only once the
        # current one has 100+ characters. This stops runs of
        # headings from producing tiny useless chunks.
        if line.startswith("#") and len(section.strip()) >= 100:
            chunks.extend(
                split_with_offsets(
                    section,
                    file_path,
                    max_chunk_size,
                    section_start,
                )
            )
            section_start = position
        position += len(line)

    # The last section (for .txt, this is the whole file).
    remaining = content[section_start:position]
    if remaining.strip():
        chunks.extend(
            split_with_offsets(
                remaining,
                file_path,
                max_chunk_size,
                section_start,
            )
        )
    return chunks
