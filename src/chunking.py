import ast

from .models import Chunk


def split_fixed(
    text: str,
    file_path: str,
    max_chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than zero")
    if overlap < 0 or overlap >= max_chunk_size:
        raise ValueError("overlap must be between 0 and max_chunk_size - 1")
    chunks: list[Chunk] = []
    first = 0
    while first < len(text):
        last = min(first + max_chunk_size, len(text))
        chunks.append(
            Chunk(
                file_path=file_path,
                first=first,
                last=last,
                text=text[first:last]
            )
        )
        if last == len(text):
            break
        first = last - overlap
    return chunks


def chunk_python_file(file_path: str, max_chunk_size: int) -> list[Chunk]:
    """Split a Python file into AST-based definition chunks."""

    with open(file_path, mode="r", encoding="utf-8") as f:
        content = f.read()
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return split_fixed(
            text=content,
            file_path=file_path,
            max_chunk_size=max_chunk_size,
            overlap=0,
        )

    lines: list[str] = content.splitlines(keepends=True)
    chunks: list[Chunk] = []
    line_offsets = [0]
    for line in lines:
        line_offsets.append(line_offsets[-1] + len(line))

    definition_types = (
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.FunctionDef,
    )
    for node in tree.body:
        if not isinstance(node, definition_types):
            continue
        first = line_offsets[node.lineno - 1]
        end_lineno = node.end_lineno or node.lineno
        last = line_offsets[end_lineno]
        chunks.extend(_split_with_offsets(
            content[first:last],
            file_path,
            max_chunk_size,
            first,
        ))
    if not chunks and content.strip():
        chunks.extend(_split_with_offsets(
            content,
            file_path,
            max_chunk_size,
            0,
        ))
    return chunks


def chunk_markdown_file(file_path: str, max_chunk_size: int) -> list[Chunk]:
    try:
        with open(file_path, mode="r", encoding="utf-8") as f:
            content = f.read()
    except FileNotFoundError:
        print(f"ERROR: '{file_path}' file doesn't exist")
        return []
    chunks: list[Chunk] = []
    current_start: int = 0
    offset: int = 0
    lines = content.splitlines(keepends=True)

    def add_section(first: int, last: int) -> None:
        """Add a Markdown section, splitting it when necessary."""
        if not content[first:last].strip():
            return
        chunks.extend(
            _split_with_offsets(
                content[first:last],
                file_path,
                max_chunk_size,
                first,
            )
        )

    for line in lines:
        if (
            line.startswith("#")
            and len(content[current_start:offset].strip()) >= 100
        ):
            add_section(current_start, offset)
            current_start = offset
        offset += len(line)

    add_section(current_start, offset)
    return chunks


def _split_with_offsets(
    text: str,
    file_path: str,
    max_chunk_size: int,
    first: int,
) -> list[Chunk]:
    """Split text and translate local offsets to file offsets."""
    local_chunks = split_fixed(
        text=text,
        file_path=file_path,
        max_chunk_size=max_chunk_size,
        overlap=0,
    )
    return [
        Chunk(
            file_path=chunk.file_path,
            first=chunk.first + first,
            last=chunk.last + first,
            text=chunk.text,
        )
        for chunk in local_chunks
    ]
