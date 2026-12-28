from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import io
import json
import keyword
import posixpath
import re
import shlex
import textwrap
import token
import tokenize
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import rendering
else:
    import rendering


HARD_NEWLINE_GLYPH = "⏎"
HARD_NEWLINE_MARKER = f" {HARD_NEWLINE_GLYPH} "


@dataclass(frozen=True)
class CompactObservationInput:
    observation_index: int
    tool_message_index: int
    page_index: int
    page_count: int
    role: str
    tool_call_id: str
    project_root: str
    content: str
    input_index: int | None = None
    sequence_index: int | None = None
    tool_name: str | None = None
    tool_arguments: str | None = None
    visual_whitespace_policy: str = "preserve"

    def __post_init__(self) -> None:
        if self.observation_index < 1 or self.tool_message_index < 1:
            raise ValueError("observation and tool-message indexes must be positive")
        if self.page_index < 1 or self.page_count < self.page_index:
            raise ValueError("page indexes are invalid")
        if self.role != "tool":
            raise ValueError("compact observations require role='tool'")
        if not self.tool_call_id:
            raise ValueError("tool_call_id must be complete and non-empty")
        root = PurePosixPath(self.project_root)
        if not root.is_absolute() or str(root) == "/":
            raise ValueError("project_root must be a non-root absolute POSIX path")
        self.content.encode("utf-8", errors="strict")
        if self.visual_whitespace_policy not in {
            "preserve",
            "compact_visual_whitespace_v2",
        }:
            raise ValueError("unsupported visual whitespace policy")

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CompactObservationInput:
        return cls(**value)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def raw_sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()

    @property
    def stem(self) -> str:
        return f"OA{self.observation_index:04d}_Tool{self.tool_message_index:03d}"

    @property
    def header(self) -> str:
        return (
            f"OA{self.observation_index} · "
            f"Tool Message {self.tool_message_index} · "
            f"page {self.page_index}/{self.page_count} · "
            f"role:{self.role} · "
            f"tool_call_id:{self.tool_call_id} · "
            f"root:{self.project_root} ≡ ~/"
        )


@dataclass(frozen=True)
class SourceSpan:
    start: int
    end: int
    kind: str

    def as_dict(self) -> dict[str, int | str]:
        return asdict(self)


@dataclass(frozen=True)
class PathMapping:
    original: str
    display: str
    source_kind: str
    source_start: int | None = None
    source_end: int | None = None
    observed: str | None = None
    resolution_base: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


Style = Literal[
    "plain",
    "metadata",
    "markup",
    "path",
    "path_badge",
    "keyword",
    "definition",
    "string",
    "number",
    "decorator",
    "operator",
    "builtin",
    "comment",
    "structure",
    "label",
]


@dataclass(frozen=True)
class StyledAtom:
    text: str
    style: Style = "plain"
    generated: bool = False
    generated_kind: str | None = None


@dataclass
class CompactRegion:
    kind: str
    title: str
    atoms: list[StyledAtom] = field(default_factory=list)
    source_start_line: int | None = None
    source_end_line: int | None = None

    @property
    def plain_text(self) -> str:
        return "".join(atom.text for atom in self.atoms)


@dataclass
class CompactDocument:
    observation: CompactObservationInput
    content_prefix: str
    content_suffix: str
    body: str
    wrapper_kind: str
    regions: list[CompactRegion]
    source_file: str | None
    path_mappings: list[PathMapping]
    source_spans: list[SourceSpan]
    complete_python: bool
    generated_open_braces: int
    generated_close_braces: int
    classification: str = "compact_python_v1"
    semantic_encoding: str = "python_token_compact_v1"
    body_prefix: str = ""
    body_suffix: str = ""
    path_records: list[dict[str, Any]] = field(default_factory=list)
    information_preservation: dict[str, Any] = field(default_factory=dict)
    visual_transcript: str = ""


@dataclass(frozen=True)
class CompactRenderResult:
    png_path: str
    manifest: dict[str, Any]
    visual_transcript: str
    debug_fragments: dict[str, str]


@dataclass(frozen=True)
class ParsedObservationWrapper:
    prefix: str
    body: str
    suffix: str
    kind: str
    spans: tuple[SourceSpan, ...]
    truncated: bool


def _consume_tag(text: str, position: int, tag: str) -> tuple[int, str] | None:
    opening = f"<{tag}>"
    closing = f"</{tag}>"
    if not text.startswith(opening, position):
        return None
    end = text.find(closing, position + len(opening))
    if end < 0:
        return None
    end += len(closing)
    return end, text[position:end]


def parse_mini_swe_observation(content: str) -> ParsedObservationWrapper | None:
    position = 0
    if content.startswith("<exception>"):
        consumed = _consume_tag(content, position, "exception")
        if consumed is None:
            return None
        position = consumed[0]
        if content.startswith("\n", position):
            position += 1
    consumed = _consume_tag(content, position, "returncode")
    if consumed is None:
        return None
    position = consumed[0]
    if content.startswith("\n", position):
        position += 1

    if content.startswith("<output>", position):
        opening_end = position + len("<output>")
        closing_start = content.rfind("</output>")
        if closing_start < opening_end or closing_start + len("</output>") != len(
            content
        ):
            return None
        return ParsedObservationWrapper(
            prefix=content[:opening_end],
            body=content[opening_end:closing_start],
            suffix=content[closing_start:],
            kind="output",
            spans=(
                SourceSpan(0, opening_end, "wrapper_prefix"),
                SourceSpan(opening_end, closing_start, "output_body"),
                SourceSpan(closing_start, len(content), "wrapper_suffix"),
            ),
            truncated=False,
        )

    long_tags = ("warning", "output_head", "elided_chars", "output_tail")
    cursor = position
    for tag in long_tags:
        consumed = _consume_tag(content, cursor, tag)
        if consumed is None:
            return None
        cursor = consumed[0]
        if cursor < len(content) and content[cursor] == "\n":
            cursor += 1
    if cursor != len(content):
        return None
    return ParsedObservationWrapper(
        prefix=content,
        body="",
        suffix="",
        kind="truncated_output",
        spans=(SourceSpan(0, len(content), "truncated_wrapper"),),
        truncated=True,
    )


def _command_payload(arguments: str | None) -> str:
    if not arguments:
        return ""
    try:
        value = json.loads(arguments)
    except (TypeError, json.JSONDecodeError):
        return ""
    if not isinstance(value, dict) or not isinstance(value.get("command"), str):
        return ""
    return value["command"]


def _inside_root(path: PurePosixPath, root: PurePosixPath) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def display_project_path(path: str, project_root: str) -> str | None:
    candidate = PurePosixPath(path)
    root = PurePosixPath(project_root)
    if not candidate.is_absolute() or not _inside_root(candidate, root):
        return None
    relative = candidate.relative_to(root)
    return "~/" + relative.as_posix() if relative.parts else "~/"


def source_file_from_tool(
    arguments: str | None, project_root: str
) -> tuple[str | None, list[PathMapping]]:
    command = _command_payload(arguments)
    if not command:
        return None, []
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None, []
    root = PurePosixPath(project_root)
    cwd = root
    if len(tokens) >= 3 and tokens[0] == "cd" and tokens[2] in {"&&", ";"}:
        raw_cwd = PurePosixPath(tokens[1])
        if raw_cwd.is_absolute() and _inside_root(raw_cwd, root):
            cwd = raw_cwd

    source: PurePosixPath | None = None
    readers = {"cat", "sed", "head", "tail"}
    for index, token in enumerate(tokens):
        command_name = PurePosixPath(token).name
        if command_name not in readers:
            continue
        for candidate in tokens[index + 1 :]:
            if candidate in {"|", "||", "&&", ";"}:
                break
            if candidate.startswith("-") or (
                candidate.endswith("p") and "," in candidate
            ):
                continue
            if candidate.endswith(".py"):
                raw = PurePosixPath(candidate)
                source = raw if raw.is_absolute() else cwd / raw
                break
        if source is not None:
            break
    if source is None or not _inside_root(source, root):
        return None, []
    display = display_project_path(source.as_posix(), project_root)
    if display is None:
        return None, []
    return display, [
        PathMapping(
            original=source.as_posix(),
            display=display,
            source_kind="tool_argument",
        )
    ]


_ABSOLUTE_LOCATION = re.compile(
    r"(?P<path>/[^\s\",]+?)(?P<location>:\d+(?::\d+)?)?(?=$|[\s\",])"
)


def rewrite_location_paths(
    text: str, project_root: str, *, source_offset: int = 0
) -> tuple[str, list[PathMapping]]:
    result: list[str] = []
    mappings: list[PathMapping] = []
    absolute = 0
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        file_context = (
            stripped.startswith('File "')
            or stripped.startswith("--- /")
            or stripped.startswith("+++ /")
            or stripped.startswith("/" + PurePosixPath(project_root).name + "/")
        )
        if not file_context:
            result.append(line)
            absolute += len(line)
            continue
        cursor = 0
        rewritten: list[str] = []
        for match in _ABSOLUTE_LOCATION.finditer(line):
            display = display_project_path(match.group("path"), project_root)
            if display is None:
                continue
            location = match.group("location") or ""
            replacement = display + location
            rewritten.append(line[cursor : match.start()])
            rewritten.append(replacement)
            mappings.append(
                PathMapping(
                    original=match.group(0),
                    display=replacement,
                    source_kind="location_record",
                    source_start=source_offset + absolute + match.start(),
                    source_end=source_offset + absolute + match.end(),
                )
            )
            cursor = match.end()
        rewritten.append(line[cursor:])
        result.append("".join(rewritten))
        absolute += len(line)
    return "".join(result), mappings


def _looks_like_non_python(body: str) -> bool:
    stripped = body.lstrip("\r\n")
    if "Traceback (most recent call last):" in body:
        return True
    if re.search(r"(?m)^(diff --git |@@ |--- a/|\+\+\+ b/)", body):
        return True
    if re.search(r"(?im)^=+ (test session starts|failures|errors) =+", body):
        return True
    if re.search(r"(?im)^(FAILED|ERROR)\s+[^\n]+::", body):
        return True
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    return isinstance(parsed, dict | list)


def classify_long_python(
    observation: CompactObservationInput,
    wrapper: ParsedObservationWrapper | None,
) -> tuple[bool, bool]:
    if wrapper is None or wrapper.truncated or wrapper.kind != "output":
        return False, False
    body = wrapper.body
    if _looks_like_non_python(body):
        return False, False
    source_file, _ = source_file_from_tool(
        observation.tool_arguments, observation.project_root
    )
    command_confirms_python = source_file is not None and source_file.endswith(".py")
    complete = False
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        tree = None
    else:
        complete = True
    if command_confirms_python:
        return bool(body.strip()), complete
    if len(body) < 4000 and body.count("\n") + 1 < 80:
        return False, False
    if tree is None:
        return False, False
    has_source_nodes = any(
        isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        for node in tree.body
    )
    return has_source_nodes, complete


BLOCK_WORDS = {
    "class",
    "def",
    "if",
    "elif",
    "else",
    "for",
    "while",
    "try",
    "except",
    "finally",
    "with",
    "match",
    "case",
}
BUILTIN_NAMES = frozenset(dir(builtins))


@dataclass(frozen=True)
class PythonCompaction:
    atoms: list[StyledAtom]
    open_braces: int
    close_braces: int
    tokenize_complete: bool


@dataclass(frozen=True)
class PythonCommentRemoval:
    text: str
    comment_count: int
    comment_characters: int
    comment_lines: int


@dataclass(frozen=True)
class PythonVisualRemoval:
    text: str
    comment_count: int
    comment_characters: int
    comment_lines: int
    docstring_count: int
    docstring_characters: int
    docstring_lines: int
    docstring_ast_complete: bool


def _tokens_best_effort(
    source: str,
) -> tuple[list[tokenize.TokenInfo], bool]:
    items: list[tokenize.TokenInfo] = []
    try:
        for item in tokenize.generate_tokens(io.StringIO(source).readline):
            items.append(item)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return items, False
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for item in items:
        if item.type != token.OP:
            continue
        if item.string in "([{":
            stack.append(item.string)
        elif item.string in pairs and (not stack or stack.pop() != pairs[item.string]):
            return items, False
    if stack:
        return items, False
    return items, True


def strip_python_comments(source: str) -> PythonCommentRemoval:
    tokens, _ = _tokens_best_effort(source)
    comments = [item for item in tokens if item.type == token.COMMENT]
    if not comments:
        return PythonCommentRemoval(source, 0, 0, 0)

    by_row: dict[int, list[tokenize.TokenInfo]] = {}
    for item in comments:
        by_row.setdefault(item.start[0], []).append(item)

    lines = source.splitlines(keepends=True)
    for row, row_comments in by_row.items():
        if row < 1 or row > len(lines):
            continue
        line = lines[row - 1]
        for item in sorted(
            row_comments, key=lambda value: value.start[1], reverse=True
        ):
            start = min(item.start[1], len(line))
            end = min(item.end[1], len(line))
            prefix = line[:start].rstrip(" \t")
            line = prefix + line[end:]
        lines[row - 1] = line

    return PythonCommentRemoval(
        "".join(lines),
        len(comments),
        sum(len(item.string) for item in comments),
        len(by_row),
    )


def _docstring_expressions(tree: ast.AST) -> list[ast.Expr]:
    owners = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    expressions: list[ast.Expr] = []
    for owner in ast.walk(tree):
        if not isinstance(owner, owners):
            continue
        body = getattr(owner, "body", ())
        if not body:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            expressions.append(first)
    return sorted(
        expressions,
        key=lambda item: (item.lineno, item.col_offset),
        reverse=True,
    )


def _character_column(line: str, byte_column: int) -> int:
    encoded = line.encode("utf-8")
    return len(encoded[:byte_column].decode("utf-8", errors="ignore"))


def _remove_docstring_expression(lines: list[str], expression: ast.Expr) -> None:
    start_row = expression.lineno - 1
    end_row = getattr(expression, "end_lineno", expression.lineno) - 1
    if start_row < 0 or end_row >= len(lines):
        return
    start_col = _character_column(lines[start_row], expression.col_offset)
    end_col = _character_column(
        lines[end_row], getattr(expression, "end_col_offset", expression.col_offset)
    )
    prefix = lines[start_row][:start_col]
    suffix = lines[end_row][end_col:]

    stripped_suffix = suffix.lstrip(" \t")
    if stripped_suffix.startswith(";"):
        suffix = stripped_suffix[1:].lstrip(" \t")
        if prefix and not prefix[-1].isspace():
            prefix += " "

    ending = ""
    if suffix.endswith("\r\n"):
        ending = "\r\n"
    elif suffix.endswith(("\n", "\r")):
        ending = suffix[-1]

    replacement = prefix + suffix
    if not replacement.rstrip("\r\n").strip(" \t"):
        replacement = ending
    lines[start_row : end_row + 1] = [replacement]


def strip_python_nonsemantic_text(source: str) -> PythonVisualRemoval:
    comment_removal = strip_python_comments(source)
    try:
        tree = ast.parse(comment_removal.text)
    except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
        return PythonVisualRemoval(
            text=comment_removal.text,
            comment_count=comment_removal.comment_count,
            comment_characters=comment_removal.comment_characters,
            comment_lines=comment_removal.comment_lines,
            docstring_count=0,
            docstring_characters=0,
            docstring_lines=0,
            docstring_ast_complete=False,
        )

    expressions = _docstring_expressions(tree)
    if not expressions:
        return PythonVisualRemoval(
            text=comment_removal.text,
            comment_count=comment_removal.comment_count,
            comment_characters=comment_removal.comment_characters,
            comment_lines=comment_removal.comment_lines,
            docstring_count=0,
            docstring_characters=0,
            docstring_lines=0,
            docstring_ast_complete=True,
        )

    original_lines = comment_removal.text.splitlines(keepends=True)
    removed_characters = 0
    removed_rows: set[int] = set()
    for expression in expressions:
        segment = ast.get_source_segment(comment_removal.text, expression)
        if segment is not None:
            removed_characters += len(segment)
        removed_rows.update(
            range(
                expression.lineno,
                getattr(expression, "end_lineno", expression.lineno) + 1,
            )
        )
        _remove_docstring_expression(original_lines, expression)

    return PythonVisualRemoval(
        text="".join(original_lines),
        comment_count=comment_removal.comment_count,
        comment_characters=comment_removal.comment_characters,
        comment_lines=comment_removal.comment_lines,
        docstring_count=len(expressions),
        docstring_characters=removed_characters,
        docstring_lines=len(removed_rows),
        docstring_ast_complete=True,
    )


def _token_style(
    item: tokenize.TokenInfo,
    *,
    definition_positions: set[tuple[int, int]],
    decorator_rows: set[int],
) -> str:
    if item.type == token.COMMENT:
        return "comment"
    if item.type == token.STRING:
        return "string"
    if item.type == token.NUMBER:
        return "number"
    if item.type == token.OP:
        return "decorator" if item.start[0] in decorator_rows else "operator"
    if item.type != token.NAME:
        return "plain"
    if item.start in definition_positions:
        return "definition"
    if keyword.iskeyword(item.string) or item.string in {"match", "case"}:
        return "keyword"
    if item.start[0] in decorator_rows:
        return "decorator"
    if item.string in BUILTIN_NAMES:
        return "builtin"
    return "plain"


def _style_grid(lines: list[str], tokens: list[tokenize.TokenInfo]) -> list[list[str]]:
    styles = [["plain"] * len(line.rstrip("\r\n")) for line in lines]
    meaningful = [
        item
        for item in tokens
        if item.type
        not in {
            token.ENCODING,
            token.INDENT,
            token.DEDENT,
            token.NEWLINE,
            tokenize.NL,
            token.ENDMARKER,
        }
    ]
    definition_positions: set[tuple[int, int]] = set()
    decorator_rows: set[int] = set()
    expect_definition = False
    for item in meaningful:
        if item.type == token.OP and item.string == "@":
            decorator_rows.add(item.start[0])
        if item.type == token.NAME and item.string in {"class", "def"}:
            expect_definition = True
            continue
        if expect_definition and item.type == token.NAME:
            definition_positions.add(item.start)
            expect_definition = False
        elif item.type not in {token.COMMENT}:
            expect_definition = False

    for item in meaningful:
        style = _token_style(
            item,
            definition_positions=definition_positions,
            decorator_rows=decorator_rows,
        )
        start_row, start_col = item.start
        end_row, end_col = item.end
        for row in range(start_row, end_row + 1):
            if row < 1 or row > len(styles):
                continue
            left = start_col if row == start_row else 0
            right = end_col if row == end_row else len(styles[row - 1])
            left = max(0, min(left, len(styles[row - 1])))
            right = max(left, min(right, len(styles[row - 1])))
            for column in range(left, right):
                styles[row - 1][column] = style
    return styles


def _header_colon(
    statement: list[tokenize.TokenInfo],
) -> tokenize.TokenInfo | None:
    significant = [
        item
        for item in statement
        if item.type not in {tokenize.NL, token.NEWLINE, token.COMMENT}
    ]
    if not significant:
        return None
    names = [item.string for item in significant if item.type == token.NAME]
    first = names[0] if names else ""
    if first == "async" and len(names) > 1:
        first = names[1]
    if first not in BLOCK_WORDS:
        return None
    depth = 0
    colon: tokenize.TokenInfo | None = None
    for item in significant:
        if item.type != token.OP:
            continue
        if item.string in "([{":
            depth += 1
        elif item.string in ")]}":
            depth = max(0, depth - 1)
        elif item.string == ":" and depth == 0:
            colon = item
    return colon


def compact_python_text(source: str, *, complete: bool) -> PythonCompaction:
    source = textwrap.dedent(source)
    source = strip_python_nonsemantic_text(source).text
    lines = source.splitlines(keepends=True)
    if not lines:
        return PythonCompaction([], 0, 0, True)
    tokens, tokenize_complete = _tokens_best_effort(source)
    if not tokenize_complete:
        atoms: list[StyledAtom] = []
        for line in lines:
            raw = line.rstrip("\r\n")
            display = raw.lstrip(" \t")
            if not display:
                continue
            atoms.append(StyledAtom(display, "plain"))
            if len(line) != len(raw):
                atoms.append(
                    StyledAtom(
                        HARD_NEWLINE_MARKER,
                        "structure",
                        generated=True,
                        generated_kind="newline",
                    )
                )
        return PythonCompaction(atoms, 0, 0, False)

    styles = _style_grid(lines, tokens)
    opens_after: dict[tuple[int, int], int] = {}
    closes_before: dict[int, int] = {}
    inline_closes: dict[int, int] = {}
    generated_indent_stack: list[bool] = []
    statement: list[tokenize.TokenInfo] = []
    last_statement: list[tokenize.TokenInfo] = []
    last_colon: tokenize.TokenInfo | None = None
    for item in tokens:
        if item.type == token.INDENT:
            colon = _header_colon(last_statement)
            generated_indent_stack.append(colon is not None)
            if colon is not None:
                opens_after[colon.end] = opens_after.get(colon.end, 0) + 1
            continue
        if item.type == token.DEDENT:
            if not generated_indent_stack.pop():
                continue
            row = item.start[0]
            if complete or bool(item.line):
                closes_before[row] = closes_before.get(row, 0) + 1
            continue
        if item.type == token.NEWLINE:
            colon = _header_colon(statement)
            if colon is not None:
                significant_after = [
                    part
                    for part in statement
                    if part.start >= colon.end
                    and part.type not in {token.COMMENT, tokenize.NL, token.NEWLINE}
                ]
                if significant_after:
                    opens_after[colon.end] = opens_after.get(colon.end, 0) + 1
                    inline_closes[item.start[0]] = (
                        inline_closes.get(item.start[0], 0) + 1
                    )
            last_statement = statement
            last_colon = colon
            statement = []
            continue
        if item.type not in {
            token.ENCODING,
            token.ENDMARKER,
            token.INDENT,
            token.DEDENT,
        }:
            statement.append(item)
    del last_colon

    atoms: list[StyledAtom] = []
    open_count = 0
    close_count = 0

    def append_runs(text: str, row_styles: list[str], offset: int) -> None:
        cursor = 0
        while cursor < len(text):
            absolute = offset + cursor
            count = opens_after.get((row_number, absolute), 0)
            if count:
                atoms.append(
                    StyledAtom(
                        " " + " ".join("{" for _ in range(count)),
                        "structure",
                        generated=True,
                        generated_kind="open_brace",
                    )
                )
            style = row_styles[absolute] if absolute < len(row_styles) else "plain"
            end = cursor + 1
            while end < len(text):
                next_absolute = offset + end
                if opens_after.get((row_number, next_absolute), 0):
                    break
                next_style = (
                    row_styles[next_absolute]
                    if next_absolute < len(row_styles)
                    else "plain"
                )
                if next_style != style:
                    break
                end += 1
            atoms.append(StyledAtom(text[cursor:end], style))
            cursor = end
        count = opens_after.get((row_number, offset + len(text)), 0)
        if count:
            atoms.append(
                StyledAtom(
                    " " + " ".join("{" for _ in range(count)),
                    "structure",
                    generated=True,
                    generated_kind="open_brace",
                )
            )

    for row_number, line in enumerate(lines, start=1):
        raw = line.rstrip("\r\n")
        if not raw.strip(" \t"):
            continue
        leading = len(raw) - len(raw.lstrip(" \t"))
        before = closes_before.get(row_number, 0)
        if before:
            atoms.append(
                StyledAtom(
                    " ".join("}" for _ in range(before)) + " ",
                    "structure",
                    generated=True,
                    generated_kind="close_brace",
                )
            )
            close_count += before
        before_open_count = sum(
            count for (row, _), count in opens_after.items() if row == row_number
        )
        append_runs(raw[leading:], styles[row_number - 1], leading)
        open_count += before_open_count
        inline = inline_closes.get(row_number, 0)
        if inline:
            atoms.append(
                StyledAtom(
                    " " + " ".join("}" for _ in range(inline)),
                    "structure",
                    generated=True,
                    generated_kind="close_brace",
                )
            )
            close_count += inline
        if len(line) != len(raw):
            atoms.append(
                StyledAtom(
                    HARD_NEWLINE_MARKER,
                    "structure",
                    generated=True,
                    generated_kind="newline",
                )
            )

    eof_closes = closes_before.get(len(lines) + 1, 0)
    if eof_closes:
        atoms.append(
            StyledAtom(
                " ".join("}" for _ in range(eof_closes)),
                "structure",
                generated=True,
                generated_kind="close_brace",
            )
        )
        close_count += eof_closes
    return PythonCompaction(atoms, open_count, close_count, True)


def _decorated_start(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", ())
    return min([getattr(node, "lineno", 1), *(item.lineno for item in decorators)])


def build_python_regions(source: str, *, complete: bool) -> list[CompactRegion]:
    lines = source.splitlines(keepends=True)
    try:
        tree = ast.parse(source) if complete else None
    except (SyntaxError, ValueError):
        tree = None
    if tree is None:
        compacted = compact_python_text(source, complete=False)
        return [
            CompactRegion(
                kind="python_fragment",
                title="Python fragment",
                atoms=compacted.atoms,
                source_start_line=1,
                source_end_line=len(lines),
            )
        ]

    regions: list[CompactRegion] = []
    cursor = 1

    def add_region(
        kind: str,
        title: str,
        start: int,
        end: int,
        *,
        opens: int = 0,
        closes: int = 0,
        region_complete: bool = True,
    ) -> None:
        if end < start:
            return
        text = "".join(lines[start - 1 : end])
        compacted = compact_python_text(text, complete=region_complete)
        atoms = list(compacted.atoms)
        if not atoms:
            return
        missing_opens = max(0, opens - compacted.open_braces)
        if missing_opens:
            insertion = len(atoms)
            if atoms and atoms[-1].generated_kind == "newline":
                insertion -= 1
            atoms.insert(
                insertion,
                StyledAtom(
                    " " + " ".join("{" for _ in range(missing_opens)),
                    "structure",
                    generated=True,
                    generated_kind="open_brace",
                ),
            )
        local_closes = (
            max(
                0,
                compacted.open_braces - compacted.close_braces - opens,
            )
            if not region_complete
            else 0
        )
        if local_closes:
            atoms.append(
                StyledAtom(
                    " " + " ".join("}" for _ in range(local_closes)),
                    "structure",
                    generated=True,
                    generated_kind="close_brace",
                )
            )
        if closes:
            atoms.append(
                StyledAtom(
                    " " + " ".join("}" for _ in range(closes)),
                    "structure",
                    generated=True,
                    generated_kind="close_brace",
                )
            )
        regions.append(
            CompactRegion(
                kind=kind,
                title=title,
                atoms=atoms,
                source_start_line=start,
                source_end_line=end,
            )
        )

    structural = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    for node in structural:
        start = _decorated_start(node)
        if cursor < start:
            title = "Prelude" if not regions else "Module"
            add_region("prelude" if not regions else "module", title, cursor, start - 1)
        end = getattr(node, "end_lineno", start)
        if isinstance(node, ast.ClassDef):
            methods = [
                child
                for child in node.body
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
            ]
            if not methods:
                add_region("class", f"class {node.name}", start, end)
            else:
                method_starts = [_decorated_start(method) for method in methods]
                add_region(
                    "class",
                    f"class {node.name}",
                    start,
                    method_starts[0] - 1,
                    opens=1,
                    region_complete=False,
                )
                for index, method in enumerate(methods):
                    method_start = method_starts[index]
                    method_end = (
                        method_starts[index + 1] - 1
                        if index + 1 < len(methods)
                        else end
                    )
                    add_region(
                        "method",
                        f"{node.name}.{method.name}",
                        method_start,
                        method_end,
                        closes=1 if index + 1 == len(methods) else 0,
                    )
        else:
            add_region("function", f"def {node.name}", start, end)
        cursor = end + 1
    if cursor <= len(lines):
        title = "Prelude" if not regions else "Module"
        add_region("prelude" if not regions else "module", title, cursor, len(lines))
    return regions


def brace_counts(regions: list[CompactRegion]) -> tuple[int, int]:
    opens = 0
    closes = 0
    for region in regions:
        for atom in region.atoms:
            if atom.generated_kind == "open_brace":
                opens += atom.text.count("{")
            elif atom.generated_kind == "close_brace":
                closes += atom.text.count("}")
    return opens, closes


@dataclass(frozen=True)
class PathRecordCommand:
    command_kind: str
    cwd: PurePosixPath
    includes_column: bool


@dataclass(frozen=True)
class ParsedPathRecord:
    observed_path: str
    resolved_path: str
    display_path: str
    line: str
    column: str | None
    payload: str
    line_ending: str
    raw_text: str
    record_index: int
    record_line: int
    source_start: int
    source_end: int
    path_source_start: int
    path_source_end: int

    def manifest(self) -> dict[str, object]:
        return {
            "record_index": self.record_index,
            "record_line": self.record_line,
            "observed_path": self.observed_path,
            "resolved_path": self.resolved_path,
            "display_path": self.display_path,
            "line": self.line,
            "column": self.column,
            "source_start": self.source_start,
            "source_end": self.source_end,
            "path_source_start": self.path_source_start,
            "path_source_end": self.path_source_end,
            "payload_sha256": hashlib.sha256(self.payload.encode("utf-8")).hexdigest(),
            "payload_characters": len(self.payload),
            "line_ending": self.line_ending,
        }


def _normalize_path(path: PurePosixPath) -> PurePosixPath:
    return PurePosixPath(posixpath.normpath(path.as_posix()))


def _resolve_inside_root(
    observed: str, *, cwd: PurePosixPath, root: PurePosixPath
) -> PurePosixPath | None:
    candidate = PurePosixPath(observed)
    resolved = candidate if candidate.is_absolute() else cwd / candidate
    resolved = _normalize_path(resolved)
    if not resolved.is_absolute() or not _inside_root(resolved, root):
        return None
    return resolved


def _short_flags(tokens: list[str]) -> set[str]:
    flags: set[str] = set()
    for item in tokens:
        if not item.startswith("-") or item.startswith("--") or item == "-":
            continue
        flags.update(character for character in item[1:] if character.isalpha())
    return flags


def parse_path_record_command(
    arguments: str | None, project_root: str
) -> PathRecordCommand | None:
    command = _command_payload(arguments)
    if not command:
        return None
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None
    if not tokens:
        return None
    root = PurePosixPath(project_root)
    cwd = root
    cursor = 0
    if len(tokens) >= 3 and tokens[0] == "cd" and tokens[2] in {"&&", ";"}:
        resolved_cwd = _resolve_inside_root(tokens[1], cwd=root, root=root)
        if resolved_cwd is None:
            return None
        cwd = resolved_cwd
        cursor = 3

    separators = {"|", "||", "&&", ";"}
    while cursor < len(tokens):
        end = cursor
        while end < len(tokens) and tokens[end] not in separators:
            end += 1
        segment = tokens[cursor:end]
        if segment:
            command_name = PurePosixPath(segment[0]).name
            flags = _short_flags(segment[1:])
            long_flags = {item for item in segment[1:] if item.startswith("--")}
            if command_name in {"grep", "egrep", "fgrep"}:
                has_lines = "n" in flags or "--line-number" in long_flags
                has_filenames = (
                    "H" in flags
                    or "--with-filename" in long_flags
                    or "r" in flags
                    or "R" in flags
                    or "--recursive" in long_flags
                )
                if has_lines and has_filenames:
                    return PathRecordCommand("grep", cwd, False)
            elif command_name in {"rg", "ripgrep"}:
                has_lines = "n" in flags or "--line-number" in long_flags
                if has_lines:
                    return PathRecordCommand("rg", cwd, "--column" in long_flags)
        cursor = end + 1
    return None


def _split_line_ending(text: str) -> tuple[str, str]:
    if text.endswith("\r\n"):
        return text[:-2], "\r\n"
    if text.endswith("\n") or text.endswith("\r"):
        return text[:-1], text[-1]
    return text, ""


def _record_pattern(*, includes_column: bool) -> re.Pattern[str]:
    if includes_column:
        return re.compile(
            r"^(?P<path>[^:\r\n]+):(?P<line>[1-9]\d*):"
            r"(?P<column>[1-9]\d*):(?P<payload>.*)$"
        )
    return re.compile(r"^(?P<path>[^:\r\n]+):(?P<line>[1-9]\d*):(?P<payload>.*)$")


def _python_record_comment_removal(record: ParsedPathRecord) -> PythonCommentRemoval:
    if PurePosixPath(record.resolved_path).suffix.lower() not in {".py", ".pyi"}:
        return PythonCommentRemoval(record.payload, 0, 0, 0)
    return strip_python_comments(record.payload)


def _record_atoms(record: ParsedPathRecord) -> list[StyledAtom]:
    visible_payload = _python_record_comment_removal(record).text
    atoms = [StyledAtom(record.line, "number")]
    if record.column is not None:
        atoms.extend([StyledAtom(":", "operator"), StyledAtom(record.column, "number")])
    atoms.extend([StyledAtom(":", "operator"), StyledAtom(visible_payload, "plain")])
    if record.line_ending:
        atoms.append(
            StyledAtom(
                HARD_NEWLINE_MARKER,
                "structure",
                generated=True,
                generated_kind="newline",
            )
        )
    return atoms


def _reconstruct(prefix: str, records: list[ParsedPathRecord], suffix: str) -> str:
    return prefix + "".join(record.raw_text for record in records) + suffix


def build_path_record_document(
    observation: CompactObservationInput,
    wrapper: ParsedObservationWrapper,
) -> CompactDocument | None:
    if wrapper.truncated or wrapper.kind != "output":
        return None
    if "<returncode>0</returncode>" not in wrapper.prefix:
        return None
    command = parse_path_record_command(
        observation.tool_arguments, observation.project_root
    )
    if command is None:
        return None
    lines = wrapper.body.splitlines(keepends=True)
    if not lines:
        return None
    first = 0
    while first < len(lines) and not _split_line_ending(lines[first])[0].strip():
        first += 1
    last = len(lines)
    while last > first and not _split_line_ending(lines[last - 1])[0].strip():
        last -= 1
    if first == last:
        return None
    body_prefix = "".join(lines[:first])
    body_suffix = "".join(lines[last:])
    pattern = _record_pattern(includes_column=command.includes_column)
    root = PurePosixPath(observation.project_root)
    records: list[ParsedPathRecord] = []
    body_cursor = len(body_prefix)
    for source_line, raw_line in enumerate(lines[first:last], start=first + 1):
        line, ending = _split_line_ending(raw_line)
        if "\x00" in line or "\x1b" in line:
            return None
        match = pattern.fullmatch(line)
        if match is None:
            return None
        observed = match.group("path")
        if observed.startswith("-"):
            return None
        resolved = _resolve_inside_root(observed, cwd=command.cwd, root=root)
        if resolved is None:
            return None
        display = display_project_path(resolved.as_posix(), observation.project_root)
        if display is None:
            return None
        absolute_start = len(wrapper.prefix) + body_cursor
        path_start = absolute_start + match.start("path")
        records.append(
            ParsedPathRecord(
                observed_path=observed,
                resolved_path=resolved.as_posix(),
                display_path=display,
                line=match.group("line"),
                column=(match.group("column") if command.includes_column else None),
                payload=match.group("payload"),
                line_ending=ending,
                raw_text=raw_line,
                record_index=len(records) + 1,
                record_line=source_line,
                source_start=absolute_start,
                source_end=absolute_start + len(raw_line),
                path_source_start=path_start,
                path_source_end=path_start + len(observed),
            )
        )
        body_cursor += len(raw_line)

    reconstructed = _reconstruct(body_prefix, records, body_suffix)
    if reconstructed != wrapper.body:
        return None

    regions: list[CompactRegion] = []
    group_records: list[ParsedPathRecord] = []

    def flush_group() -> None:
        if not group_records:
            return
        atoms: list[StyledAtom] = []
        for item in group_records:
            atoms.extend(_record_atoms(item))
        regions.append(
            CompactRegion(
                kind="path_records",
                title=f"FILE {group_records[0].display_path}",
                atoms=atoms,
                source_start_line=group_records[0].record_line,
                source_end_line=group_records[-1].record_line,
            )
        )

    for record in records:
        if group_records and group_records[-1].resolved_path != record.resolved_path:
            flush_group()
            group_records = []
        group_records.append(record)
    flush_group()

    path_mappings = [
        PathMapping(
            original=record.resolved_path,
            display=record.display_path,
            source_kind=(
                f"{command.command_kind}_absolute_location_record"
                if PurePosixPath(record.observed_path).is_absolute()
                else f"{command.command_kind}_resolved_relative_location_record"
            ),
            source_start=record.path_source_start,
            source_end=record.path_source_end,
            observed=record.observed_path,
            resolution_base=command.cwd.as_posix(),
        )
        for record in records
    ]
    body_hash = hashlib.sha256(wrapper.body.encode("utf-8")).hexdigest()
    python_comment_removals = [
        _python_record_comment_removal(record) for record in records
    ]
    return CompactDocument(
        observation=observation,
        content_prefix=wrapper.prefix,
        content_suffix=wrapper.suffix,
        body=wrapper.body,
        wrapper_kind=wrapper.kind,
        regions=regions,
        source_file=None,
        path_mappings=path_mappings,
        source_spans=list(wrapper.spans),
        complete_python=False,
        generated_open_braces=0,
        generated_close_braces=0,
        classification="compact_path_records_v1",
        semantic_encoding="grouped_location_records_v1",
        body_prefix=body_prefix,
        body_suffix=body_suffix,
        path_records=[record.manifest() for record in records],
        information_preservation={
            "exact_body_reconstruction": True,
            "body_sha256": body_hash,
            "reconstructed_body_sha256": hashlib.sha256(
                reconstructed.encode("utf-8")
            ).hexdigest(),
            "body_characters": len(wrapper.body),
            "reconstructed_characters": len(reconstructed),
            "record_count": len(records),
            "group_count": len(regions),
            "command_kind": command.command_kind,
            "command_cwd": command.cwd.as_posix(),
            "relative_paths_resolved_from_cwd": any(
                not PurePosixPath(record.observed_path).is_absolute()
                for record in records
            ),
            "raw_observation_retained": True,
            "visual_python_comment_policy": "strip_token_comments_v1",
            "visual_python_comments_removed": sum(
                removal.comment_count for removal in python_comment_removals
            ),
            "visual_python_comment_characters_removed": sum(
                removal.comment_characters for removal in python_comment_removals
            ),
            "visual_python_comment_lines_removed": sum(
                removal.comment_lines for removal in python_comment_removals
            ),
            "visual_python_docstring_policy": (
                "preserve_without_complete_ast_context_fail_closed"
            ),
            "visual_python_docstrings_removed": 0,
            "ordinary_triple_quoted_strings_retained": True,
        },
    )


@dataclass(frozen=True)
class StructuredTextKind:
    classification: str
    title: str
    preserve_original: bool = False


_TABLE = re.compile(r"(?m)^\s*\|.*\|\s*$")
_TABLE_RULE = re.compile(r"(?m)^\s*\|?[-+: ]{5,}\|")
_GRID_TABLE = re.compile(r"(?m)^\s*\+(?:[-=]{3,}\+){2,}\s*$")
_PANDAS_FOOTER = re.compile(r"(?m)^\s*\[\d+ rows? x \d+ columns?\]\s*$")
_NUMPY_MATRIX = re.compile(r"(?s)(?:\barray|\bmatrix)\s*\(\s*\[\[")
_MATRIX_VALUE = re.compile(
    r"(?<![\w.])(?:[-+]?\d+(?:\.\d*)?(?:e[-+]?\d+)?|True|False|nan|inf)"
    r"(?![\w.])",
    re.IGNORECASE,
)
_PATH_TOKEN = re.compile(r"(?P<path>(?:~/|/testbed/)[^\s\"'<>|]+?)(?=$|[\s\"'<>|,;)])")
_NUMBER_TOKEN = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.])")
_RETURNCODE = re.compile(r"<returncode>(?P<value>[^<]*)</returncode>")
_VISUAL_PADDING = re.compile(r"[ \t\x00]{32,}")
_MODERATE_VISUAL_PADDING = re.compile(r"[ \t\x00]{8,31}")
_VISUAL_WHITESPACE_POLICY = "compact_visual_whitespace_v2"
_GIT_BLAME_LINE = re.compile(
    r"(?m)^(?P<prefix>\^?[0-9a-fA-F]{7,40}"
    r"(?:\s+[^\s()]+){0,2}\s+\()"
    r"(?P<author>.*?)\s+"
    r"(?P<timestamp>\d{4}-\d{2}-\d{2} [0-2]\d:[0-5]\d:[0-5]\d [+-]\d{4})"
    r"\s+(?P<line_number>\d+)\)(?P<code>.*)$"
)


def compact_git_blame_timestamps(text: str) -> tuple[str, dict[str, object]]:
    input_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    timestamps_omitted = 0
    timestamp_characters_omitted = 0

    def omit_timestamp(match: re.Match[str]) -> str:
        nonlocal timestamps_omitted, timestamp_characters_omitted
        timestamps_omitted += 1
        timestamp_characters_omitted += len(match.group("timestamp"))
        return "{}{} :{}){}".format(
            match.group("prefix"),
            match.group("author").rstrip(),
            match.group("line_number"),
            match.group("code"),
        )

    compacted = _GIT_BLAME_LINE.sub(omit_timestamp, text)
    return compacted, {
        "policy_version": "git-blame-timestamp-visual-omission-v1",
        "visual_copy_only": True,
        "changed": compacted != text,
        "timestamps_omitted": timestamps_omitted,
        "timestamp_characters_omitted": timestamp_characters_omitted,
        "input_sha256": input_sha256,
        "output_sha256": hashlib.sha256(compacted.encode("utf-8")).hexdigest(),
    }


def compact_visual_whitespace(text: str, policy: str) -> tuple[str, dict[str, object]]:
    input_sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if policy == "preserve":
        return text, {
            "policy_version": "preserve",
            "visual_copy_only": True,
            "changed": False,
            "run_count": 0,
            "source_characters_compacted": 0,
            "markers_inserted": 0,
            "moderate_space_runs_compacted": 0,
            "moderate_space_characters_compacted": 0,
            "binary_like_runs_marked": 0,
            "input_sha256": input_sha256,
            "output_sha256": input_sha256,
        }
    if policy != _VISUAL_WHITESPACE_POLICY:
        raise ValueError("unsupported sparse-padding policy")

    run_count = 0
    source_characters = 0
    markers_inserted = 0
    moderate_space_runs = 0
    moderate_space_characters = 0
    binary_like_runs = 0

    def omission_marker(match: re.Match[str]) -> str:
        nonlocal run_count, source_characters, markers_inserted
        value = match.group(0)
        run_count += 1
        source_characters += len(value)
        markers_inserted += 1
        return " [PAD omitted={} spaces={} tabs={} nul={}] ".format(
            len(value), value.count(" "), value.count("\t"), value.count("\x00")
        )

    compacted = _VISUAL_PADDING.sub(omission_marker, text)
    minimum_marker_run = 32

    def compact_moderate(match: re.Match[str]) -> str:
        nonlocal run_count, source_characters, markers_inserted
        nonlocal moderate_space_runs, moderate_space_characters
        nonlocal binary_like_runs
        value = match.group(0)
        run_count += 1
        source_characters += len(value)
        if "\t" in value or "\x00" in value:
            binary_like_runs += 1
            markers_inserted += 1
            return " [PAD omitted={} spaces={} tabs={} nul={}] ".format(
                len(value),
                value.count(" "),
                value.count("\t"),
                value.count("\x00"),
            )
        moderate_space_runs += 1
        moderate_space_characters += len(value)
        return " " * 4

    compacted = _MODERATE_VISUAL_PADDING.sub(compact_moderate, compacted)
    return compacted, {
        "policy_version": policy,
        "visual_copy_only": True,
        "minimum_marker_run_characters": minimum_marker_run,
        "moderate_space_run_minimum": (
            8
        ),
        "moderate_space_run_maximum": (
            31
        ),
        "moderate_space_replacement_characters": (
            4
        ),
        "changed": compacted != text,
        "run_count": run_count,
        "source_characters_compacted": source_characters,
        "markers_inserted": markers_inserted,
        "moderate_space_runs_compacted": moderate_space_runs,
        "moderate_space_characters_compacted": moderate_space_characters,
        "binary_like_runs_marked": binary_like_runs,
        "input_sha256": input_sha256,
        "output_sha256": hashlib.sha256(compacted.encode("utf-8")).hexdigest(),
    }


def is_table_or_matrix(body: str) -> str | None:
    stripped = body.lstrip("\r\n")
    if stripped.startswith("Traceback (most recent call last):"):
        return None
    prefix = stripped[:800]
    table = _TABLE.search(prefix)
    rule = _TABLE_RULE.search(prefix)
    grid = _GRID_TABLE.search(prefix)
    if (table is not None and rule is not None) or grid is not None:
        return "preserve_table_layout"
    if _PANDAS_FOOTER.search(body):
        return "preserve_table_layout"
    numpy_matrix = _NUMPY_MATRIX.search(prefix)
    unsafe_matrix_context = bool(
        ">>>" in prefix
        or "Warning:" in prefix
        or re.search(r"(?m)^(?:/testbed/|\d+:)", prefix)
    )
    special_array_display = stripped.startswith("<xarray.") or (
        stripped.startswith("<class ") and "Parameters:" in prefix
    )
    bracket_rows: list[tuple[int, str]] = []
    offset = 0
    for line in prefix.splitlines(keepends=True):
        candidate = line.strip().rstrip(",")
        if (
            candidate.startswith("[")
            and candidate.endswith("]")
            and len(_MATRIX_VALUE.findall(candidate)) >= 2
            and "{" not in candidate
            and "}" not in candidate
            and ("," not in candidate or candidate.startswith("[["))
        ):
            bracket_rows.append((offset, candidate))
        offset += len(line)
    if (
        numpy_matrix is not None
        and (special_array_display or numpy_matrix.start() < 200)
        and not unsafe_matrix_context
    ) or (
        len(bracket_rows) >= 2
        and bracket_rows[0][0] < 200
        and not unsafe_matrix_context
    ):
        return "preserve_matrix_layout"
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if (
        isinstance(parsed, list)
        and len(parsed) >= 2
        and all(isinstance(row, list) and len(row) >= 2 for row in parsed)
    ):
        return "preserve_matrix_layout"
    return None


def classify_structured_text(
    observation: CompactObservationInput,
    wrapper: ParsedObservationWrapper,
) -> StructuredTextKind:
    if wrapper.truncated:
        return StructuredTextKind("compact_truncated_v2", "Truncated output")
    body = wrapper.body
    preserved = is_table_or_matrix(body)
    if preserved is not None:
        return StructuredTextKind(preserved, "Original table/matrix", True)
    command = _command_payload(observation.tool_arguments)
    stripped = body.lstrip("\r\n")
    if not stripped.strip():
        return StructuredTextKind("compact_empty_v1", "Empty output")
    if (
        "<exception>" in wrapper.prefix
        or "<returncode>0</returncode>" not in wrapper.prefix
    ):
        return StructuredTextKind("compact_error_v1", "Command / environment error")
    if re.search(r"(?m)^(diff --git |@@ |--- a/|\+\+\+ b/)", body):
        return StructuredTextKind("compact_diff_v1", "Diff")
    if "Traceback (most recent call last):" in body:
        return StructuredTextKind("compact_traceback_v1", "Traceback")
    if re.search(
        r"(?im)^=+ (test session starts|failures|errors) =+", body
    ) or re.search(r"(?m)^(FAILED|ERROR)\s+[^\n]+::", body):
        return StructuredTextKind("compact_pytest_v1", "Pytest")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict | list):
        return StructuredTextKind("compact_json_v1", "JSON")
    if re.search(r"(^|[;&|]\s*)(find|ls|tree)(\s|$)", command) or re.search(
        r"(?m)^total \d+\s*$", body
    ):
        return StructuredTextKind("compact_listing_v1", "Files / directories")
    if re.search(
        r"(?m)^(\d{4}-\d\d-\d\d|\[?(DEBUG|INFO|WARNING|ERROR|CRITICAL)\]?)",
        stripped,
    ):
        return StructuredTextKind("compact_log_v1", "Log")
    if len(body) < 4000 and body.count("\n") < 80:
        return StructuredTextKind("compact_shell_v1", "Shell output")
    return StructuredTextKind("compact_text_v1", "Structured text")


def _line_style(line: str, classification: str) -> str:
    if classification == "compact_diff_v1":
        if line.startswith("+") and not line.startswith("+++"):
            return "definition"
        if line.startswith("-") and not line.startswith("---"):
            return "string"
        if line.startswith(("@@", "diff --git", "---", "+++")):
            return "metadata"
    if classification == "compact_log_v1":
        return "comment"
    return "plain"


def _styled_line(line: str, classification: str) -> list[StyledAtom]:
    base_style = _line_style(line, classification)
    matches = [
        (match.start(), match.end(), "path") for match in _PATH_TOKEN.finditer(line)
    ]
    matches.extend(
        (match.start(), match.end(), "number") for match in _NUMBER_TOKEN.finditer(line)
    )
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    atoms: list[StyledAtom] = []
    cursor = 0
    for start, end, style in matches:
        if start < cursor:
            continue
        if start > cursor:
            atoms.append(StyledAtom(line[cursor:start], base_style))
        atoms.append(StyledAtom(line[start:end], style))
        cursor = end
    if cursor < len(line):
        atoms.append(StyledAtom(line[cursor:], base_style))
    return atoms


def _flow_atoms(
    text: str, classification: str, *, preserve_indentation: bool = False
) -> list[StyledAtom]:
    strip_indentation = classification != "compact_diff_v1" and not preserve_indentation
    atoms: list[StyledAtom] = []
    for line in text.splitlines(keepends=True):
        raw = line.rstrip("\r\n")
        display = raw.lstrip(" \t") if strip_indentation else raw
        atoms.extend(_styled_line(display, classification))
        if len(raw) != len(line):
            atoms.append(
                StyledAtom(
                    HARD_NEWLINE_MARKER,
                    "structure",
                    generated=True,
                    generated_kind="newline",
                )
            )
    return atoms


def _tag_value(text: str, tag: str) -> str:
    opening = f"<{tag}>"
    closing = f"</{tag}>"
    start = text.find(opening)
    if start < 0:
        return ""
    start += len(opening)
    end = text.find(closing, start)
    return "" if end < 0 else text[start:end]


def _terminal_fields_manifest(
    fields: dict[str, rendering.TerminalSanitizeResult],
) -> dict[str, object]:
    return {
        "policy_version": "terminal-sanitize-v1",
        "visual_copy_only": True,
        "changed": any(item.manifest["changed"] for item in fields.values()),
        "fields": {name: item.manifest for name, item in sorted(fields.items())},
    }


def _build_truncated_document(
    observation: CompactObservationInput,
    wrapper: ParsedObservationWrapper,
) -> CompactDocument:
    raw_fields = {
        name: _tag_value(wrapper.prefix, name)
        for name in ("warning", "output_head", "elided_chars", "output_tail")
    }
    visual_fields = {
        name: rendering.sanitize_terminal_text(value) for name, value in raw_fields.items()
    }
    blame_compacted_fields: dict[str, str] = {}
    git_blame_timestamp_fields: dict[str, dict[str, object]] = {}
    for name, value in visual_fields.items():
        compacted, manifest = compact_git_blame_timestamps(value.text)
        blame_compacted_fields[name] = compacted
        git_blame_timestamp_fields[name] = manifest
    compacted_fields: dict[str, str] = {}
    sparse_padding_fields: dict[str, dict[str, object]] = {}
    for name, value in blame_compacted_fields.items():
        policy = (
            observation.visual_whitespace_policy
            if name in {"output_head", "output_tail"}
            else "preserve"
        )
        compacted, manifest = compact_visual_whitespace(value, policy)
        compacted_fields[name] = compacted
        sparse_padding_fields[name] = manifest
    raw_hash = hashlib.sha256(observation.content.encode("utf-8")).hexdigest()
    summary: list[StyledAtom] = [
        StyledAtom("warning=", "label", generated=True),
        StyledAtom(compacted_fields["warning"] or "unspecified", "plain"),
        StyledAtom(" · omitted=", "label", generated=True),
        StyledAtom(compacted_fields["elided_chars"] or "unspecified", "number"),
        StyledAtom(" · raw_sha256=", "label", generated=True),
        StyledAtom(raw_hash[:12], "metadata", generated=True),
    ]
    timestamps_omitted = sum(
        int(item["timestamps_omitted"]) for item in git_blame_timestamp_fields.values()
    )
    if timestamps_omitted:
        summary.extend(
            [
                StyledAtom(" · ", "label", generated=True),
                StyledAtom(
                    f"[git-blame timestamps omitted={timestamps_omitted}]",
                    "structure",
                    generated=True,
                    generated_kind="git_blame_timestamp_omission",
                ),
            ]
        )
    regions = [
        CompactRegion(
            kind="truncated_metadata",
            title="Truncated output",
            atoms=summary,
        ),
        CompactRegion(
            kind="truncated_head",
            title="Output head",
            atoms=_flow_atoms(
                compacted_fields["output_head"],
                "compact_truncated_v2",
                preserve_indentation=True,
            ),
        ),
        CompactRegion(
            kind="truncated_tail",
            title="Output tail",
            atoms=_flow_atoms(
                compacted_fields["output_tail"],
                "compact_truncated_v2",
                preserve_indentation=True,
            ),
        ),
    ]
    return CompactDocument(
        observation=observation,
        content_prefix=wrapper.prefix,
        content_suffix=wrapper.suffix,
        body=wrapper.body,
        wrapper_kind=wrapper.kind,
        regions=regions,
        source_file=None,
        path_mappings=[],
        source_spans=list(wrapper.spans),
        complete_python=False,
        generated_open_braces=0,
        generated_close_braces=0,
        classification="compact_truncated_v2",
        semantic_encoding="anchored_head_tail_omitted_hash_v2",
        information_preservation={
            "raw_observation_retained": True,
            "raw_observation_sha256": raw_hash,
            "source_text_deleted": True,
            "truncated_visual_policy": "anchored_head_tail_omitted_hash_v2",
            "missing_content_reconstructed": False,
            "warning_sha256": hashlib.sha256(
                raw_fields["warning"].encode("utf-8")
            ).hexdigest(),
            "head_sha256": hashlib.sha256(
                raw_fields["output_head"].encode("utf-8")
            ).hexdigest(),
            "tail_sha256": hashlib.sha256(
                raw_fields["output_tail"].encode("utf-8")
            ).hexdigest(),
            "omitted_sha256": hashlib.sha256(
                raw_fields["elided_chars"].encode("utf-8")
            ).hexdigest(),
            "terminal_sanitizer": _terminal_fields_manifest(visual_fields),
            "git_blame_timestamp_compaction": {
                "policy_version": "git-blame-timestamp-visual-omission-v1",
                "visual_copy_only": True,
                "changed": any(
                    item["changed"] for item in git_blame_timestamp_fields.values()
                ),
                "timestamps_omitted": timestamps_omitted,
                "timestamp_characters_omitted": sum(
                    int(item["timestamp_characters_omitted"])
                    for item in git_blame_timestamp_fields.values()
                ),
                "fields": git_blame_timestamp_fields,
            },
            "sparse_padding_compaction": {
                "policy_version": observation.visual_whitespace_policy,
                "visual_copy_only": True,
                "minimum_marker_run_characters": (
                    32
                    if observation.visual_whitespace_policy == _VISUAL_WHITESPACE_POLICY
                    else 64
                ),
                "moderate_space_run_minimum": (
                    8
                    if observation.visual_whitespace_policy == _VISUAL_WHITESPACE_POLICY
                    else None
                ),
                "moderate_space_run_maximum": (
                    31
                    if observation.visual_whitespace_policy == _VISUAL_WHITESPACE_POLICY
                    else None
                ),
                "fields": sparse_padding_fields,
                "changed": any(
                    item["changed"] for item in sparse_padding_fields.values()
                ),
                "run_count": sum(
                    int(item["run_count"]) for item in sparse_padding_fields.values()
                ),
                "source_characters_compacted": sum(
                    int(item["source_characters_compacted"])
                    for item in sparse_padding_fields.values()
                ),
                "markers_inserted": sum(
                    int(item["markers_inserted"])
                    for item in sparse_padding_fields.values()
                ),
                "moderate_space_runs_compacted": sum(
                    int(item["moderate_space_runs_compacted"])
                    for item in sparse_padding_fields.values()
                ),
                "moderate_space_characters_compacted": sum(
                    int(item["moderate_space_characters_compacted"])
                    for item in sparse_padding_fields.values()
                ),
                "binary_like_runs_marked": sum(
                    int(item["binary_like_runs_marked"])
                    for item in sparse_padding_fields.values()
                ),
            },
        },
    )


def build_structured_text_document(
    observation: CompactObservationInput,
    wrapper: ParsedObservationWrapper,
) -> CompactDocument | None:
    if wrapper.truncated:
        return _build_truncated_document(observation, wrapper)

    terminal = rendering.sanitize_terminal_text(wrapper.body)
    blame_compacted_body, git_blame_timestamps = compact_git_blame_timestamps(
        terminal.text
    )
    compacted_body, sparse_padding = compact_visual_whitespace(
        blame_compacted_body, observation.visual_whitespace_policy
    )
    visual_wrapper = replace(wrapper, body=compacted_body)
    kind = classify_structured_text(observation, visual_wrapper)
    if (
        kind.preserve_original
        and not sparse_padding["changed"]
        and not git_blame_timestamps["changed"]
    ):
        return None
    strip_indentation = (
        not wrapper.truncated
        and kind.classification != "compact_diff_v1"
        and not kind.preserve_original
    )
    leading_whitespace_removed = 0
    if strip_indentation:
        for line in visual_wrapper.body.splitlines(keepends=True):
            raw = line.rstrip("\r\n")
            leading_whitespace_removed += len(raw) - len(raw.lstrip(" \t"))
    if not visual_wrapper.body.strip():
        returncode = _RETURNCODE.search(wrapper.prefix)
        returncode_value = returncode.group("value") if returncode else "unknown"
        sentinel = "empty-success" if returncode_value == "0" else "empty-nonzero"
        regions = [
            CompactRegion(
                kind="empty_output",
                title="Empty output",
                atoms=[StyledAtom(sentinel, "structure", generated=True)],
                source_start_line=1,
                source_end_line=1,
            )
        ]
    else:
        region_atoms: list[StyledAtom] = []
        if git_blame_timestamps["changed"]:
            region_atoms.extend(
                [
                    StyledAtom(
                        "[git-blame timestamps omitted={}]".format(
                            git_blame_timestamps["timestamps_omitted"]
                        ),
                        "structure",
                        generated=True,
                        generated_kind="git_blame_timestamp_omission",
                    ),
                    StyledAtom(
                        HARD_NEWLINE_MARKER,
                        "structure",
                        generated=True,
                        generated_kind="newline",
                    ),
                ]
            )
        region_atoms.extend(_flow_atoms(visual_wrapper.body, kind.classification))
        regions = [
            CompactRegion(
                kind="structured_text",
                title=kind.title,
                atoms=region_atoms,
                source_start_line=1,
                source_end_line=wrapper.body.count("\n") + 1,
            )
        ]
    body_hash = hashlib.sha256(wrapper.body.encode("utf-8")).hexdigest()
    visual_body_hash = hashlib.sha256(visual_wrapper.body.encode("utf-8")).hexdigest()
    return CompactDocument(
        observation=observation,
        content_prefix=wrapper.prefix,
        content_suffix=wrapper.suffix,
        body=wrapper.body,
        wrapper_kind=wrapper.kind,
        regions=regions,
        source_file=None,
        path_mappings=[],
        source_spans=list(wrapper.spans),
        complete_python=False,
        generated_open_braces=0,
        generated_close_braces=0,
        classification=kind.classification,
        semantic_encoding=(
            "line_leading_whitespace_stripped_hard_newline_flow_v2"
            if strip_indentation
            else "lossless_hard_newline_flow_v1"
        ),
        information_preservation={
            "source_body_sha256": body_hash,
            "visual_body_sha256": visual_body_hash,
            "source_characters": len(observation.content),
            "raw_observation_retained": True,
            "source_text_deleted": (
                leading_whitespace_removed > 0
                or terminal.manifest["changed"]
                or git_blame_timestamps["changed"]
                or sparse_padding["changed"]
            ),
            "hard_newlines_encoded_as": HARD_NEWLINE_GLYPH,
            "soft_wrap_marker": None,
            "line_leading_whitespace_policy": (
                "strip_spaces_and_tabs" if strip_indentation else "preserve"
            ),
            "line_leading_whitespace_removed": leading_whitespace_removed,
            "terminal_sanitizer": terminal.manifest,
            "git_blame_timestamp_compaction": git_blame_timestamps,
            "sparse_padding_compaction": sparse_padding,
        },
    )


WIDTH = 1536
WIDTH_TIERS = (768, 1152, 1536)
FONT_SIZE = 18
LINE_HEIGHT = 25
OUTER_PADDING = 20
SECTION_PADDING_X = 12
SECTION_PADDING_Y = 9
SECTION_GAP = 10
HEADER_HEIGHT = 44
BOTTOM_PADDING = 20

COLORS = {
    "canvas": "#F7F8FA",
    "header_background": "#E6EDF8",
    "header_text": "#172033",
    "content_background": "#FFFFFF",
    "path_background": "#EAF7EF",
    "path_badge_background": "#DDF3E5",
    "path_badge": "#16803C",
    "region_background": "#EEF0F3",
    "region_border": "#D7DADE",
    "plain": "#20242A",
    "metadata": "#172033",
    "markup": "#2563EB",
    "path": "#16803C",
    "keyword": "#2563EB",
    "definition": "#16803C",
    "string": "#C65D18",
    "number": "#7C3AED",
    "decorator": "#A21CAF",
    "operator": "#334155",
    "builtin": "#0F766E",
    "comment": "#59616B",
    "structure": "#6B7280",
    "label": "#59616B",
}

_MARKUP = re.compile(r"(<[^>]+>)")
_EXCEPTION = re.compile(r"<exception>(?P<value>.*?)</exception>", re.DOTALL)


class HeaderOverflowError(ValueError):
    pass


@dataclass(frozen=True)
class VisualLine:
    atoms: tuple[tuple[str, str, rendering.FontFace], ...]


@dataclass(frozen=True)
class LayoutSection:
    kind: str
    title: str | None
    background: str
    lines: tuple[VisualLine, ...]
    y: int
    height: int


def _visible_markup(text: str) -> list[StyledAtom]:
    text = (
        text.replace("\r\n", HARD_NEWLINE_MARKER)
        .replace("\r", HARD_NEWLINE_MARKER)
        .replace("\n", HARD_NEWLINE_MARKER)
    )
    atoms: list[StyledAtom] = []
    cursor = 0
    for match in _MARKUP.finditer(text):
        if match.start() > cursor:
            atoms.append(StyledAtom(text[cursor : match.start()], "plain"))
        atoms.append(StyledAtom(match.group(0), "markup"))
        cursor = match.end()
    if cursor < len(text):
        atoms.append(StyledAtom(text[cursor:], "plain"))
    return atoms


def build_compact_document(
    observation: CompactObservationInput,
) -> CompactDocument | None:
    wrapper = parse_mini_swe_observation(observation.content)
    if wrapper is None:
        return None
    path_records = build_path_record_document(observation, wrapper)
    if path_records is not None:
        terminal = rendering.sanitize_terminal_text(wrapper.body)
        path_records.information_preservation["terminal_sanitizer"] = terminal.manifest
        return path_records
    if wrapper.truncated:
        return build_structured_text_document(observation, wrapper)

    terminal = rendering.sanitize_terminal_text(wrapper.body)
    blame_compacted_body, git_blame_timestamps = compact_git_blame_timestamps(
        terminal.text
    )
    visual_wrapper = replace(wrapper, body=blame_compacted_body)
    is_python, complete = classify_long_python(observation, visual_wrapper)
    if not is_python:
        return build_structured_text_document(observation, wrapper)
    source_file, path_mappings = source_file_from_tool(
        observation.tool_arguments, observation.project_root
    )
    regions = build_python_regions(blame_compacted_body, complete=complete)
    if git_blame_timestamps["changed"] and regions:
        regions[0].atoms[0:0] = [
            StyledAtom(
                "[git-blame timestamps omitted={}]".format(
                    git_blame_timestamps["timestamps_omitted"]
                ),
                "structure",
                generated=True,
                generated_kind="git_blame_timestamp_omission",
            ),
            StyledAtom(
                HARD_NEWLINE_MARKER,
                "structure",
                generated=True,
                generated_kind="newline",
            ),
        ]
    opens, closes = brace_counts(regions)
    visual_removal = strip_python_nonsemantic_text(blame_compacted_body)
    return CompactDocument(
        observation=observation,
        content_prefix=wrapper.prefix,
        content_suffix=wrapper.suffix,
        body=wrapper.body,
        wrapper_kind=wrapper.kind,
        regions=regions,
        source_file=source_file,
        path_mappings=path_mappings,
        source_spans=list(wrapper.spans),
        complete_python=complete,
        generated_open_braces=opens,
        generated_close_braces=closes,
        information_preservation={
            "raw_observation_retained": True,
            "visual_python_comment_policy": "strip_token_comments_v1",
            "visual_python_comments_removed": visual_removal.comment_count,
            "visual_python_comment_characters_removed": (
                visual_removal.comment_characters
            ),
            "visual_python_comment_lines_removed": visual_removal.comment_lines,
            "visual_python_docstring_policy": (
                "strip_ast_module_class_function_docstrings_v1"
            ),
            "visual_python_docstrings_removed": visual_removal.docstring_count,
            "visual_python_docstring_characters_removed": (
                visual_removal.docstring_characters
            ),
            "visual_python_docstring_lines_removed": visual_removal.docstring_lines,
            "visual_python_docstring_ast_complete": (
                visual_removal.docstring_ast_complete
            ),
            "ordinary_triple_quoted_strings_retained": True,
            "source_body_sha256": hashlib.sha256(
                wrapper.body.encode("utf-8")
            ).hexdigest(),
            "visual_body_sha256": hashlib.sha256(
                blame_compacted_body.encode("utf-8")
            ).hexdigest(),
            "terminal_sanitizer": terminal.manifest,
            "git_blame_timestamp_compaction": git_blame_timestamps,
            "source_text_deleted": bool(
                terminal.manifest["changed"] or git_blame_timestamps["changed"]
            ),
        },
    )


def _wrap_atoms(
    atoms: list[StyledAtom], resolver: rendering.FontResolver, available_width: int,
) -> tuple[list[VisualLine], int]:
    lines: list[VisualLine] = []
    current: list[tuple[str, str, rendering.FontFace]] = []
    width = 0.0
    soft_wraps = 0
    for atom in atoms:
        for source_character in atom.text:
            for character, face in resolver.display_units(source_character):
                advance = rendering.glyph_advance(face.font, character)
                if current and width + advance > available_width:
                    lines.append(VisualLine(tuple(current)))
                    current = []
                    width = 0.0
                    soft_wraps += 1
                current.append((character, atom.style, face))
                width += advance
    lines.append(VisualLine(tuple(current)))
    return lines, soft_wraps


@lru_cache(maxsize=2048)
def _text_mask(font: ImageFont.FreeTypeFont, text: str, fraction: float):
    mask, offset = font.getmask2(text, "L", start=(fraction, 0.0))
    bitmap = Image.frombytes("L", mask.size, bytes(mask)) if all(mask.size) else None
    return bitmap, offset, font.getlength(text)


def _draw_line(draw: ImageDraw.ImageDraw, line: VisualLine, x: int, y: int) -> None:
    cursor = float(x)
    run: list[str] = []
    run_style: str | None = None
    run_face: rendering.FontFace | None = None

    def flush() -> None:
        nonlocal cursor, run
        if not run or run_face is None or run_style is None:
            return
        text = "".join(run)
        font = run_face.font
        use_mask = len(text) <= 96
        if use_mask:
            bitmap, offset, advance = _text_mask(font, text, cursor - int(cursor))
        else:
            advance = font.getlength(text)
        if run_style == "path_badge":
            draw.rounded_rectangle(
                (cursor - 3, y - 2, cursor + advance + 3, y + LINE_HEIGHT - 2),
                radius=5,
                fill=COLORS["path_badge_background"],
            )
        fill = COLORS.get(run_style, COLORS["plain"])
        if use_mask:
            if bitmap is not None:
                draw.bitmap((int(cursor) + offset[0], y + offset[1]), bitmap, fill=fill)
        else:
            draw.text((cursor, y), text, font=font, fill=fill)
        cursor += advance
        run = []

    for character, style, face in line.atoms:
        if run and (style != run_style or face != run_face):
            flush()
        run_style = style
        run_face = face
        run.append(character)
    flush()


def _status_atoms(document: CompactDocument) -> list[StyledAtom]:
    if document.wrapper_kind == "truncated_output":
        return []

    atoms: list[StyledAtom] = []
    exception = _EXCEPTION.search(document.content_prefix)
    if exception is not None:
        atoms.append(StyledAtom("exception=", "label"))
        atoms.extend(_visible_markup(exception.group("value")))

    if _RETURNCODE.search(document.content_prefix) is None:
        atoms.extend(_visible_markup(document.content_prefix))
    atoms.extend(_visible_markup(document.body_prefix))
    return atoms


def _header_atoms(document: CompactDocument) -> list[StyledAtom]:
    observation = document.observation
    call_digest = hashlib.sha256(observation.tool_call_id.encode("utf-8")).hexdigest()[
        :10
    ]
    atoms = [
        StyledAtom(
            f"OA{observation.observation_index} · "
            f"Tool {observation.tool_message_index} · "
            f"page {observation.page_index}/{observation.page_count} · "
            f"call:{call_digest}",
            "metadata",
            generated=True,
        )
    ]
    returncode = _RETURNCODE.search(document.content_prefix)
    if returncode is not None:
        atoms.append(StyledAtom(" · ", "structure", generated=True))
        atoms.append(StyledAtom("returncode=", "label", generated=True))
        atoms.append(StyledAtom(returncode.group("value"), "number"))
    return atoms


def _region_title_atoms(
    document: CompactDocument, region_index: int
) -> list[StyledAtom]:
    region = document.regions[region_index]
    if region.kind == "path_records" and region.title.startswith("FILE "):
        return [
            StyledAtom("FILE ", "label"),
            StyledAtom(region.title.removeprefix("FILE "), "path"),
        ]
    atoms = [StyledAtom(region.title, "label")]
    if region_index == 0 and document.source_file:
        atoms.extend(
            [
                StyledAtom(" ·  ", "structure", generated=True),
                StyledAtom(
                    f"FILE {document.source_file}",
                    "path_badge",
                    generated=True,
                ),
            ]
        )
    return atoms


def _logical_atom_width(atoms: list[StyledAtom], resolver: rendering.FontResolver) -> float:
    width = 0.0
    maximum = 0.0
    for atom in atoms:
        for source_character in atom.text:
            for character, face in resolver.display_units(
                source_character, record_fallback=False
            ):
                width += rendering.glyph_advance(face.font, character)
        if atom.generated_kind == "newline":
            maximum = max(maximum, width)
            width = 0.0
    return max(maximum, width)


def _select_canvas_width(
    document: CompactDocument, resolver: rendering.FontResolver
) -> tuple[int, dict[str, Any]]:
    critical = {
        "compact_python_v1",
        "compact_path_records_v1",
        "compact_diff_v1",
        "compact_error_v1",
        "compact_traceback_v1",
        "compact_pytest_v1",
    }
    minimum = 1152 if document.classification in critical else 768
    candidates = [
        _logical_atom_width(_header_atoms(document), resolver) + 2 * OUTER_PADDING,
        _logical_atom_width(_content_atoms(document), resolver) + 2 * OUTER_PADDING,
        _logical_atom_width(_suffix_atoms(document), resolver) + 2 * OUTER_PADDING,
    ]
    for index, region in enumerate(document.regions):
        candidates.append(
            _logical_atom_width(_region_title_atoms(document, index), resolver)
            + 2 * (OUTER_PADDING + SECTION_PADDING_X)
        )
        candidates.append(
            _logical_atom_width(region.atoms, resolver)
            + 2 * (OUTER_PADDING + SECTION_PADDING_X)
        )
    natural = max(candidates, default=float(minimum))
    required = max(float(minimum), natural)
    selected = _select_width_tier(required)
    return selected, {
        "policy_version": "content-width-tiers-v1",
        "tiers": list(WIDTH_TIERS),
        "critical_minimum_width": 1152,
        "classification_minimum_width": minimum,
        "measured_natural_width": int(natural + 0.999999),
        "selected_base_width": selected,
        "generated_at_selected_width": True,
        "resampled_up": False,
        "overflow_soft_wrapped": natural > selected,
    }


def _select_width_tier(required_width: float) -> int:
    if required_width < 0:
        raise ValueError("required_width must be non-negative")
    return next(
        (tier for tier in WIDTH_TIERS if tier >= required_width), WIDTH_TIERS[-1]
    )


def _content_atoms(document: CompactDocument) -> list[StyledAtom]:
    return _status_atoms(document)


def _suffix_atoms(document: CompactDocument) -> list[StyledAtom]:
    return _visible_markup(document.body_suffix)


def _transcript(document: CompactDocument) -> str:
    status = "".join(atom.text for atom in _status_atoms(document))
    header = "".join(atom.text for atom in _header_atoms(document))
    parts = [header]
    if status:
        parts.append(status)
    for region_index, region in enumerate(document.regions):
        title = f"[{region.title}]"
        if region_index == 0 and document.source_file:
            title += f" · FILE {document.source_file}"
        parts.append(title)
        parts.append(region.plain_text)
    if document.body_suffix:
        parts.append("".join(atom.text for atom in _suffix_atoms(document)))
    return "\n".join(parts) + "\n"


def _debug_fragments(document: CompactDocument) -> dict[str, str]:
    paths = ""
    if document.source_file:
        paths += f"FILE {document.source_file}\n"
    for mapping in document.path_mappings:
        paths += (
            f"- `{mapping.display}` ← `{mapping.original}` ({mapping.source_kind})\n"
        )
    code: list[str] = []
    if document.classification == "compact_path_records_v1":
        for region in document.regions:
            paths += f"\n## {region.title}\n\n{region.plain_text}\n"
    else:
        for region in document.regions:
            code.extend([f"## {region.title}", "", region.plain_text, ""])
    other = document.content_prefix + document.content_suffix
    return {
        "lujing.md": paths,
        "defcode.md": "\n".join(code),
        "other.md": other,
    }


def _compact_document_region_whitespace(document: CompactDocument) -> None:
    if "sparse_padding_compaction" in document.information_preservation:
        return
    policy = document.observation.visual_whitespace_policy
    before_parts: list[str] = []
    after_parts: list[str] = []
    manifests: list[dict[str, object]] = []
    for region in document.regions:
        compacted_atoms: list[StyledAtom] = []
        for atom in region.atoms:
            before_parts.append(atom.text)
            compacted, manifest = compact_visual_whitespace(atom.text, policy)
            after_parts.append(compacted)
            manifests.append(manifest)
            compacted_atoms.append(replace(atom, text=compacted))
        region.atoms = compacted_atoms
    if not manifests:
        _empty, manifest = compact_visual_whitespace("", policy)
        manifests.append(manifest)
    before = "".join(before_parts)
    after = "".join(after_parts)
    first = manifests[0]
    audit = {
        "policy_version": policy,
        "visual_copy_only": True,
        "minimum_marker_run_characters": first.get("minimum_marker_run_characters"),
        "moderate_space_run_minimum": first.get("moderate_space_run_minimum"),
        "moderate_space_run_maximum": first.get("moderate_space_run_maximum"),
        "moderate_space_replacement_characters": first.get(
            "moderate_space_replacement_characters"
        ),
        "changed": before != after,
        "run_count": sum(int(item["run_count"]) for item in manifests),
        "source_characters_compacted": sum(
            int(item["source_characters_compacted"]) for item in manifests
        ),
        "markers_inserted": sum(int(item["markers_inserted"]) for item in manifests),
        "moderate_space_runs_compacted": sum(
            int(item["moderate_space_runs_compacted"]) for item in manifests
        ),
        "moderate_space_characters_compacted": sum(
            int(item["moderate_space_characters_compacted"]) for item in manifests
        ),
        "binary_like_runs_marked": sum(
            int(item["binary_like_runs_marked"]) for item in manifests
        ),
        "input_sha256": hashlib.sha256(before.encode("utf-8")).hexdigest(),
        "output_sha256": hashlib.sha256(after.encode("utf-8")).hexdigest(),
    }
    document.information_preservation["sparse_padding_compaction"] = audit
    document.information_preservation["source_text_deleted"] = bool(
        document.information_preservation.get("source_text_deleted") or audit["changed"]
    )


def render_compact_observation(
    observation: CompactObservationInput,
    output_dir: Path,
    *,
    stem: str | None = None,
    write_supporting_files: bool = False,
    emit_debug_markdown: bool = False,
    backend: str = "cpu",
    cuda_device: int = 0,
    target: dict | None = None,
    image_format: str = "png",
    fonts: Path | None = None,
) -> CompactRenderResult | None:
    document = build_compact_document(observation)
    if document is None:
        return None
    _compact_document_region_whitespace(document)
    resolver = rendering.FontResolver(fonts)
    width, width_selection = _select_canvas_width(document, resolver)
    available = width - 2 * OUTER_PADDING
    header_atoms = _header_atoms(document)

    sections: list[LayoutSection] = []
    y = 0
    header_lines, header_wraps = _wrap_atoms(
        header_atoms, resolver, available
    )
    header_height = max(
        HEADER_HEIGHT,
        2 * SECTION_PADDING_Y + len(header_lines) * LINE_HEIGHT,
    )
    sections.append(
        LayoutSection(
            kind="header",
            title=None,
            background=COLORS["header_background"],
            lines=tuple(header_lines),
            y=y,
            height=header_height,
        )
    )
    y += header_height

    soft_wraps = header_wraps
    content_atoms = _content_atoms(document)
    if content_atoms:
        content_lines, count = _wrap_atoms(
            content_atoms, resolver, available
        )
        soft_wraps += count
        content_height = 2 * SECTION_PADDING_Y + len(content_lines) * LINE_HEIGHT
        sections.append(
            LayoutSection(
                kind="content",
                title=None,
                background=COLORS["content_background"],
                lines=tuple(content_lines),
                y=y,
                height=content_height,
            )
        )
        y += content_height + SECTION_GAP

    for region_index, region in enumerate(document.regions):
        title_atoms = _region_title_atoms(document, region_index)
        title_lines, title_wraps = _wrap_atoms(
            title_atoms, resolver, available - 2 * SECTION_PADDING_X,
        )
        body_lines, body_wraps = _wrap_atoms(
            region.atoms, resolver, available - 2 * SECTION_PADDING_X,
        )
        soft_wraps += title_wraps + body_wraps
        lines = [*title_lines, *body_lines]
        height = 2 * SECTION_PADDING_Y + len(lines) * LINE_HEIGHT
        sections.append(
            LayoutSection(
                kind=region.kind,
                title=region.title,
                background=(
                    COLORS["path_background"]
                    if region.kind == "path_records"
                    else COLORS["region_background"]
                ),
                lines=tuple(lines),
                y=y,
                height=height,
            )
        )
        y += height + SECTION_GAP

    suffix_atoms = _suffix_atoms(document)
    if suffix_atoms:
        suffix_lines, count = _wrap_atoms(
            suffix_atoms, resolver, available
        )
        soft_wraps += count
        suffix_height = 2 * SECTION_PADDING_Y + len(suffix_lines) * LINE_HEIGHT
        sections.append(
            LayoutSection(
                kind="suffix",
                title=None,
                background=COLORS["content_background"],
                lines=tuple(suffix_lines),
                y=y,
                height=suffix_height,
            )
        )
        y += suffix_height
    height = y + BOTTOM_PADDING

    image, draw = rendering.make_canvas(
        width, height, COLORS["canvas"],
        backend=backend, cuda_device=cuda_device,
    )
    for section in sections:
        if section.kind == "header":
            draw.rectangle(
                (0, section.y, width, section.y + section.height),
                fill=section.background,
            )
            for index, line in enumerate(section.lines):
                _draw_line(
                    draw,
                    line,
                    OUTER_PADDING,
                    section.y + SECTION_PADDING_Y + index * LINE_HEIGHT,
                )
            continue
        left = OUTER_PADDING if section.kind not in {"content", "suffix"} else 0
        right = width - OUTER_PADDING if left else width
        draw.rounded_rectangle(
            (left, section.y, right, section.y + section.height),
            radius=8 if left else 0,
            fill=section.background,
            outline=COLORS["region_border"] if left else None,
            width=1,
        )
        text_x = left + SECTION_PADDING_X if left else OUTER_PADDING
        text_y = section.y + SECTION_PADDING_Y
        for index, line in enumerate(section.lines):
            _draw_line(draw, line, text_x, text_y + index * LINE_HEIGHT)

    output_dir.mkdir(parents=True, exist_ok=True)
    extension = "jpg" if target and image_format == "jpeg" else "png"
    page_path = output_dir / f"{stem or observation.stem}_p001.{extension}"
    if target:
        geometry = rendering.save_target_page(image, page_path, target)
    else:
        image.save(page_path, format="PNG", optimize=False, compress_level=1)
    transcript = resolver.renderable_text(_transcript(document))
    document.visual_transcript = transcript
    debug = _debug_fragments(document)
    raw_bytes = observation.content.encode("utf-8")
    manifest: dict[str, Any] = {
        "schema_version": (
            "compact-path-record-observation-v1"
            if document.classification == "compact_path_records_v1"
            else (
                "compact-python-observation-v1"
                if document.classification == "compact_python_v1"
                else "compact-structured-text-observation-v1"
            )
        ),
        "classification": document.classification,
        "classification_strategy": {
            "policy_version": "compact-observation-classifier-v2",
            "classification": document.classification,
            "critical_high_detail_class": document.classification
            in {
                "compact_python_v1",
                "compact_path_records_v1",
                "compact_diff_v1",
                "compact_error_v1",
                "compact_traceback_v1",
                "compact_pytest_v1",
            },
            "width_selection": width_selection,
        },
        "semantic_encoding": document.semantic_encoding,
        "visual_whitespace_policy": observation.visual_whitespace_policy,
        "content_rewritten": True,
        "header": observation.header,
        "raw_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "raw_bytes": len(raw_bytes),
        "raw_characters": len(observation.content),
        "wrapper_kind": document.wrapper_kind,
        "complete_python": document.complete_python,
        "source_spans": [span.as_dict() for span in document.source_spans],
        "source_span_coverage": {
            "start": 0,
            "end": len(observation.content),
            "complete": bool(document.source_spans)
            and document.source_spans[0].start == 0
            and document.source_spans[-1].end == len(observation.content)
            and all(
                left.end == right.start
                for left, right in zip(
                    document.source_spans, document.source_spans[1:], strict=False
                )
            ),
        },
        "source_file": document.source_file,
        "path_mappings": [mapping.as_dict() for mapping in document.path_mappings],
        "path_records": document.path_records,
        "information_preservation": document.information_preservation,
        "terminal_sanitizer": document.information_preservation.get(
            "terminal_sanitizer"
        ),
        "visual_envelope": {
            "returncode_encoding": "returncode=<value>",
            "returncode_location": "metadata_header",
            "output_tags_visible": False,
        },
        "regions": [
            {
                "kind": region.kind,
                "title": region.title,
                "source_start_line": region.source_start_line,
                "source_end_line": region.source_end_line,
            }
            for region in document.regions
        ],
        "generated_structure": {
            "open_braces": document.generated_open_braces,
            "close_braces": document.generated_close_braces,
            "balanced": document.generated_open_braces
            == document.generated_close_braces,
        },
        "visual_layout": {
            "width": width,
            "height": height,
            "font_size": FONT_SIZE,
            "line_height": LINE_HEIGHT,
            "bottom_padding": BOTTOM_PADDING,
            "hard_newline_marker": HARD_NEWLINE_GLYPH,
            "soft_wrap_marker": None,
            "soft_wrap_count": soft_wraps,
            "header_height": header_height,
            "header_line_count": len(header_lines),
            "header_soft_wrap_count": header_wraps,
            "header_overlaps_body": False,
            "width_selection": width_selection,
            "fixed_height": False,
            "page_count": 1,
        },
        "colors": COLORS,
        "fonts": resolver.manifest(),
        "unicode_glyph_fallbacks": resolver.unicode_fallback_manifest(),
        "unsupported_codepoint_visualization": "[[U+XXXX]] or [[U+XXXXXXXX]]",
        "visual_transcript_sha256": hashlib.sha256(
            transcript.encode("utf-8")
        ).hexdigest(),
    }
    if target:
        manifest["target_geometry"] = geometry
    else:
        manifest["png"] = {
            "path": page_path.name,
            "sha256": hashlib.sha256(page_path.read_bytes()).hexdigest(),
            "byte_length": page_path.stat().st_size,
            "width": width,
            "height": height,
            "compress_level": 1,
        }
    if backend == "gpu":
        manifest["raster_backend"] = "cuda"
        manifest["cuda_device"] = cuda_device
    if write_supporting_files:
        (output_dir / "visual_transcript.txt").write_text(transcript, encoding="utf-8")
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if emit_debug_markdown:
        for name, text in debug.items():
            (output_dir / name).write_text(text, encoding="utf-8")
    return CompactRenderResult(
        png_path=str(page_path),
        manifest=manifest,
        visual_transcript=transcript,
        debug_fragments=debug,
    )


def compact_renderer_manifest() -> dict[str, Any]:
    resolver = rendering.FontResolver()
    return {
        "schema_version": "compact-python-renderer-v1",
        "supported_classifications": [
            "compact_python_v1",
            "compact_path_records_v1",
            "compact_empty_v1",
            "compact_error_v1",
            "compact_truncated_v2",
            "compact_diff_v1",
            "compact_traceback_v1",
            "compact_pytest_v1",
            "compact_json_v1",
            "compact_listing_v1",
            "compact_log_v1",
            "compact_shell_v1",
            "compact_text_v1",
            "preserve_table_layout",
            "preserve_matrix_layout",
        ],
        "width": WIDTH,
        "width_tiers": list(WIDTH_TIERS),
        "width_policy": "content-width-tiers-v1",
        "font_size": FONT_SIZE,
        "line_height": LINE_HEIGHT,
        "fixed_height": False,
        "bottom_padding": BOTTOM_PADDING,
        "hard_newline_marker": HARD_NEWLINE_GLYPH,
        "python_comment_policy": "strip_token_comments_v1",
        "python_docstring_policy": (
            "strip_ast_module_class_function_docstrings_v1_fail_closed"
        ),
        "ordinary_triple_quoted_strings_retained": True,
        "colors": COLORS,
        "unsupported_codepoint_visualization": "[[U+XXXX]] or [[U+XXXXXXXX]]",
        "fonts": resolver.manifest(),
    }


SEPARATOR = "=" * 36


@dataclass(frozen=True)
class ObservationImageBlock:
    sequence_index: int
    oa_index: int
    tool_index: int
    tool_call_id: str
    content: str
    source_text: str

    @property
    def stem(self) -> str:
        return f"OA{self.oa_index:04d}_Tool{self.tool_index:03d}"

    @property
    def page_label(self) -> str:
        return f"OA {self.oa_index} - TOOL MESSAGE {self.tool_index}"


def render_responses_image_response_only_observation(
    *, oa_index: int, tool_index: int, tool_call_id: str, content: str
) -> str:
    if oa_index < 1 or tool_index < 1:
        raise ValueError("observation image indexes must be positive")
    if not isinstance(tool_call_id, str) or not tool_call_id:
        raise ValueError("observation image requires a non-empty tool_call_id")
    if not isinstance(content, str):
        raise ValueError("observation image requires string tool content")
    return (
        "\n".join(
            [
                SEPARATOR,
                f"OA {oa_index} - TOOL MESSAGE {tool_index}",
                SEPARATOR,
                "",
                "role: tool",
                "",
                f"tool_call_id: {tool_call_id}",
                "",
                "content:",
                content,
            ]
        )
        + "\n"
    )


def build_responses_observation_image_block(
    *,
    sequence_index: int,
    oa_index: int,
    tool_index: int,
    tool_call_id: str,
    content: str,
) -> ObservationImageBlock:
    return ObservationImageBlock(
        sequence_index=sequence_index,
        oa_index=oa_index,
        tool_index=tool_index,
        tool_call_id=tool_call_id,
        content=content,
        source_text=render_responses_image_response_only_observation(
            oa_index=oa_index,
            tool_index=tool_index,
            tool_call_id=tool_call_id,
            content=content,
        ),
    )


def render_observation(
    observation: CompactObservationInput,
    output_dir: Path,
    *,
    strategy: rendering.RenderingStrategy | None = None,
) -> list[Path]:
    strategy = strategy or rendering.RenderingStrategy()
    output_dir = Path(output_dir)
    try:
        compact = render_compact_observation(
            observation,
            output_dir,
            backend=strategy.backend,
            cuda_device=strategy.cuda_device,
            target=strategy.target,
            image_format=strategy.image_format,
            fonts=strategy.fonts,
        )
    except HeaderOverflowError:
        compact = None
    if compact is not None:
        return [Path(compact.png_path)]

    block = build_responses_observation_image_block(
        sequence_index=observation.sequence_index or 1,
        oa_index=observation.observation_index,
        tool_index=observation.tool_message_index,
        tool_call_id=observation.tool_call_id,
        content=observation.content,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    result = []
    with TemporaryDirectory(dir=output_dir) as temp:
        pages = rendering.render_text_pages(
            block.source_text,
            Path(temp),
            block.stem,
            page_label=block.page_label,
            always_page_suffix=True,
            backend=strategy.backend,
            cuda_device=strategy.cuda_device,
            fonts=strategy.fonts,
        )
        for page in pages:
            target_path = output_dir / page.name
            if strategy.image_format == "jpeg":
                target_path = target_path.with_suffix(".jpg")
            rendering.downscale_png_to_visual_token_ratio(
                page, target_numerator=1, target_denominator=strategy.factor,
                destination=target_path,
            )
            result.append(target_path)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a UTF-8 file or a mini-SWE-agent tool response.",
        epilog="Example: python renderer.py example.py --output preview --factor 4",
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Directory for rendered pages")
    parser.add_argument("--factor", type=int, choices=rendering.FACTORS, default=4)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--image-format", choices=("png", "jpeg"), default="png")
    parser.add_argument("--fonts", type=Path, help="Directory with the three reference fonts")
    parser.add_argument("--command", help="Original tool command used for classification only")
    parser.add_argument("--call-id", default="call_1")
    parser.add_argument("--project-root", default="/testbed")
    parser.add_argument("--returncode", type=int, default=0, help="Exit status for raw text input")
    args = parser.parse_args()
    content = args.input.read_bytes().decode("utf-8")
    if parse_mini_swe_observation(content) is None:
        content = f"<returncode>{args.returncode}</returncode>\n<output>{content}</output>"
    command = args.command or shlex.join(["cat", args.input.name])
    observation = CompactObservationInput(
        observation_index=1,
        tool_message_index=1,
        page_index=1,
        page_count=1,
        role="tool",
        tool_call_id=args.call_id,
        project_root=args.project_root,
        content=content,
        tool_name="bash",
        tool_arguments=json.dumps({"command": command}),
        visual_whitespace_policy="compact_visual_whitespace_v2",
    )
    strategy = rendering.RenderingStrategy(
        args.factor, args.fonts, backend=args.backend,
        cuda_device=args.cuda_device, image_format=args.image_format,
    )
    for page in render_observation(observation, args.output, strategy=strategy):
        print(page)


if __name__ == "__main__":
    main()
