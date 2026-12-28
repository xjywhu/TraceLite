from __future__ import annotations

import hashlib
import os
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isqrt
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTCollection, TTFont
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from . import canvas
else:
    import canvas


ESTIMATOR = "patch32_high_v2"
DETAIL = "high"
PATCH_SIZE = 32
MAX_DIMENSION = 2048
PATCH_BUDGET = 2500


class UnattainableVisualTokenBudget(ValueError):
    pass


def _positive_integer(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def patch_count(width: int, height: int) -> int:
    return ((width + PATCH_SIZE - 1) // PATCH_SIZE) * ((height + PATCH_SIZE - 1) // PATCH_SIZE)


def estimate_visual_tokens(width: int, height: int, *, detail: str = DETAIL) -> dict:
    _positive_integer(width, "width")
    _positive_integer(height, "height")
    if detail != DETAIL:
        raise ValueError("the visual budget requires detail=high")
    scale = min(Fraction(1), Fraction(MAX_DIMENSION, max(width, height)))
    limited_width = max(1, width * scale.numerator // scale.denominator)
    limited_height = max(1, height * scale.numerator // scale.denominator)
    processed_width, processed_height = limited_width, limited_height
    limited_patches = patch_count(limited_width, limited_height)
    if limited_patches > PATCH_BUDGET:
        columns = isqrt(PATCH_BUDGET * limited_width // limited_height)
        rows = isqrt(PATCH_BUDGET * limited_height // limited_width)
        patch_scale = min(Fraction(PATCH_SIZE * columns, limited_width),
                          Fraction(PATCH_SIZE * rows, limited_height))
        processed_width = max(1, limited_width * patch_scale.numerator // patch_scale.denominator)
        processed_height = max(1, limited_height * patch_scale.numerator // patch_scale.denominator)
    patches = patch_count(processed_width, processed_height)
    if patches > PATCH_BUDGET:
        raise ValueError("patch preprocessing exceeded the model budget")
    return {
        "estimator": ESTIMATOR, "detail": detail,
        "original_width": width, "original_height": height,
        "dimension_limited_width": limited_width, "dimension_limited_height": limited_height,
        "processed_width": processed_width, "processed_height": processed_height,
        "patch_size": PATCH_SIZE, "patch_budget": PATCH_BUDGET,
        "dimension_limit": MAX_DIMENSION, "patch_count": patches,
        "patch_multiplier_numerator": 6, "patch_multiplier_denominator": 5,
        "tokens": (patches * 6 + 4) // 5,
        "dimension_rounding": "floor_with_minimum_one_pixel",
        "provider_usage_measured": False,
    }


def plan_visual_token_resize(width: int, height: int, *, target_numerator: int,
                             target_denominator: int, detail: str = DETAIL) -> dict:
    _positive_integer(target_numerator, "target_numerator")
    _positive_integer(target_denominator, "target_denominator")
    if target_numerator > target_denominator:
        raise ValueError("target ratio must not exceed one")
    baseline = estimate_visual_tokens(width, height, detail=detail)
    baseline_tokens = baseline["tokens"]
    target = Fraction(baseline_tokens * target_numerator, target_denominator)
    budget = target.numerator // target.denominator
    minimum = estimate_visual_tokens(1, 1, detail=detail)["tokens"]
    if budget < minimum:
        raise UnattainableVisualTokenBudget(
            f"budget {budget} is below this estimator's minimum {minimum}; no image was resized")
    if target_numerator == target_denominator:
        out_width, out_height = width, height
    else:
        long_side, short_side = max(width, height), min(width, height)
        patch_limit = min(PATCH_BUDGET, budget * 5 // 6)
        left, right, best = 1, min(long_side, MAX_DIMENSION), 1
        while left <= right:
            candidate = (left + right) // 2
            short = max(1, short_side * candidate // long_side)
            if patch_count(candidate, short) <= patch_limit:
                best = candidate
                left = candidate + 1
            else:
                right = candidate - 1
        out_short = max(1, short_side * best // long_side)
        out_width, out_height = (best, out_short) if width >= height else (out_short, best)
    output = estimate_visual_tokens(out_width, out_height, detail=detail)
    achieved = output["tokens"]
    if achieved > budget:
        raise ValueError("selected dimensions exceed the strict token budget")
    return {
        "compression_definition": "visual_token_ratio", "visual_token_estimator": ESTIMATOR,
        "input_image_detail": detail,
        "target_visual_token_ratio_numerator": target_numerator,
        "target_visual_token_ratio_denominator": target_denominator,
        "baseline_visual_tokens": baseline_tokens, "target_visual_tokens": float(target),
        "token_budget": budget, "estimated_visual_tokens": achieved,
        "achieved_visual_token_ratio": achieved / baseline_tokens,
        "achieved_estimated_compression_factor": baseline_tokens / achieved,
        "budget_satisfied": True, "exact_target_achieved": Fraction(achieved) == target,
        "budget_slack_tokens": budget - achieved,
        "original_width": width, "original_height": height,
        "width": out_width, "height": out_height,
        "resampling": "none" if (out_width, out_height) == (width, height) else "lanczos",
        "selection_policy": "largest_api_ready_integer_long_side_within_hard_token_budget_v2",
        "aspect_policy": "original_aspect_ratio_short_side_floor_minimum_one_pixel",
        "baseline_preprocessing": baseline, "output_preprocessing": output,
        "provider_usage_measured": False,
    }


FACTORS = (1, 2, 3, 4, 5, 6, 8, 10)


class RenderingStrategy:
    def __init__(self, factor: int = 4, fonts: Path | None = None, *, backend: str = "cpu",
                 cuda_device: int = 0, image_format: str = "png"):
        if isinstance(factor, bool) or factor not in FACTORS:
            raise ValueError(f"factor must be one of {FACTORS}")
        if backend not in {"cpu", "gpu"}:
            raise ValueError("backend must be cpu or gpu")
        if backend == "gpu":
            canvas.cuda_device(cuda_device)
        if image_format not in {"png", "jpeg"}:
            raise ValueError("image_format must be png or jpeg")
        self.image_format = image_format
        self.factor = int(factor)
        self.fonts = Path(fonts) if fonts is not None else None
        self.backend = backend
        self.cuda_device = cuda_device

    @property
    def target(self) -> dict:
        return {
            "estimator": ESTIMATOR,
            "detail": DETAIL,
            "target_numerator": 1,
            "target_denominator": self.factor,
        }

    def create_transformer(self, root: Path, project_root: str):
        from image_memory.proxy import RequestTransformer

        if self.fonts is not None:
            os.environ.setdefault(
                "IMAGE_MEMORY_FONT_PATHS",
                os.pathsep.join(str(self.fonts / name) for name in FONT_FILES),
            )
        return RequestTransformer(
            root=root, session=root.name, instance=root.name,
            mode=f"image{self.factor}*_recent3_overlap2_clear",
            project_root=project_root,
            raster_backend=self.backend, cuda_device=self.cuda_device,
            image_format=self.image_format,
        )


TERMINAL_SANITIZER_POLICY_VERSION = "terminal-sanitize-v1"

_ESC = "\x1b"
_BEL = "\x07"
_ST = "\x9c"
_C1_CSI = "\x9b"
_C1_OSC = "\x9d"
_C1_STRINGS = {
    "\x90": "dcs",
    "\x98": "sos",
    "\x9e": "pm",
    "\x9f": "apc",
}
_ESC_STRINGS = {
    "P": "dcs",
    "X": "sos",
    "^": "pm",
    "_": "apc",
}


@dataclass(frozen=True)
class TerminalSanitizeResult:
    text: str
    manifest: dict[str, Any]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _find_csi_end(text: str, start: int) -> int | None:
    for index in range(start, len(text)):
        character = text[index]
        if character in "\r\n":
            return None
        codepoint = ord(character)
        if 0x40 <= codepoint <= 0x7E:
            return index + 1
        if not (0x20 <= codepoint <= 0x3F):
            return None
    return None


def _find_st_terminated_end(text: str, start: int, *, allow_bel: bool) -> int | None:
    index = start
    while index < len(text):
        if allow_bel and text[index] == _BEL:
            return index + 1
        if text[index] == _ST:
            return index + 1
        if text.startswith(_ESC + "\\", index):
            return index + 2
        index += 1
    return None


def _find_escape_end(text: str, start: int) -> int | None:
    index = start
    while index < len(text) and 0x20 <= ord(text[index]) <= 0x2F:
        index += 1
    if index < len(text) and 0x30 <= ord(text[index]) <= 0x7E:
        return index + 1
    return None


def _strip_terminal_controls(
    text: str,
) -> tuple[str, Counter[str], Counter[str], list[dict[str, Any]], int]:
    output: list[str] = []
    removed: Counter[str] = Counter()
    incomplete: Counter[str] = Counter()
    spans: list[dict[str, Any]] = []
    inserted_markers = 0
    index = 0

    def record(start: int, end: int, kind: str, *, complete: bool = True) -> None:
        removed[kind] += 1
        spans.append(
            {
                "start": start,
                "end": end,
                "kind": kind,
                "complete": complete,
            }
        )

    def preserve_incomplete(start: int, end: int, kind: str) -> None:
        nonlocal inserted_markers
        incomplete[kind] += 1
        record(start, end, kind, complete=False)
        output.append(f"[[INCOMPLETE_{kind.upper()}]]")
        inserted_markers += 1

    while index < len(text):
        character = text[index]

        if character == _ESC:
            if index + 1 >= len(text):
                record(index, index + 1, "single_escape")
                index += 1
                continue
            introducer = text[index + 1]
            if introducer == "[":
                end = _find_csi_end(text, index + 2)
                if end is None:
                    preserve_incomplete(index, index + 2, "csi")
                    index += 2
                else:
                    record(index, end, "csi")
                    index = end
                continue
            if introducer == "]":
                end = _find_st_terminated_end(text, index + 2, allow_bel=True)
                if end is None:
                    preserve_incomplete(index, index + 2, "osc")
                    index += 2
                else:
                    record(index, end, "osc")
                    index = end
                continue
            string_kind = _ESC_STRINGS.get(introducer)
            if string_kind is not None:
                end = _find_st_terminated_end(text, index + 2, allow_bel=False)
                if end is None:
                    preserve_incomplete(index, index + 2, string_kind)
                    index += 2
                else:
                    record(index, end, string_kind)
                    index = end
                continue
            if introducer == "\\":
                record(index, index + 2, "st")
                index += 2
                continue
            end = _find_escape_end(text, index + 1)
            if end is not None:
                record(index, end, "escape")
                index = end
                continue
            record(index, index + 1, "single_escape")
            index += 1
            continue

        if character == _C1_CSI:
            end = _find_csi_end(text, index + 1)
            if end is None:
                preserve_incomplete(index, index + 1, "csi")
                index += 1
            else:
                record(index, end, "csi")
                index = end
            continue
        if character == _C1_OSC:
            end = _find_st_terminated_end(text, index + 1, allow_bel=True)
            if end is None:
                preserve_incomplete(index, index + 1, "osc")
                index += 1
            else:
                record(index, end, "osc")
                index = end
            continue
        string_kind = _C1_STRINGS.get(character)
        if string_kind is not None:
            end = _find_st_terminated_end(text, index + 1, allow_bel=False)
            if end is None:
                preserve_incomplete(index, index + 1, string_kind)
                index += 1
            else:
                record(index, end, string_kind)
                index = end
            continue
        if character == _ST:
            record(index, index + 1, "st")
            index += 1
            continue
        if character == _BEL:
            record(index, index + 1, "bel")
            index += 1
            continue
        if 0x80 <= ord(character) <= 0x9F:
            record(index, index + 1, "c1_control")
            index += 1
            continue

        output.append(character)
        index += 1

    return "".join(output), removed, incomplete, spans, inserted_markers


def _apply_terminal_line_editing(text: str) -> tuple[str, dict[str, int]]:
    output: list[str] = []
    cells: list[str] = []
    cursor = 0
    index = 0
    carriage_returns = 0
    backspaces = 0
    overwritten = 0
    edited_lines = 0
    line_edited = False
    crlf_normalized = 0

    def flush(*, newline: bool) -> None:
        nonlocal cells, cursor, line_edited, edited_lines
        output.extend(cells)
        if newline:
            output.append("\n")
        if line_edited:
            edited_lines += 1
        cells = []
        cursor = 0
        line_edited = False

    while index < len(text):
        character = text[index]
        if character == "\r" and index + 1 < len(text) and text[index + 1] == "\n":
            crlf_normalized += 1
            flush(newline=True)
            index += 2
            continue
        if character == "\n":
            flush(newline=True)
            index += 1
            continue
        if character == "\r":
            carriage_returns += 1
            line_edited = True
            cursor = 0
            index += 1
            continue
        if character == "\b":
            backspaces += 1
            line_edited = True
            cursor = max(0, cursor - 1)
            index += 1
            continue
        if cursor < len(cells):
            if cells[cursor] != character:
                overwritten += 1
            cells[cursor] = character
        else:
            cells.append(character)
        cursor += 1
        index += 1
    flush(newline=False)
    return "".join(output), {
        "carriage_returns_applied": carriage_returns,
        "backspaces_applied": backspaces,
        "overwritten_characters": overwritten,
        "edited_lines": edited_lines,
        "crlf_normalized": crlf_normalized,
    }


def sanitize_terminal_text(text: str) -> TerminalSanitizeResult:
    text.encode("utf-8", errors="strict")
    stripped, removed, incomplete, spans, inserted_markers = _strip_terminal_controls(
        text
    )
    normalized, line_editing = _apply_terminal_line_editing(stripped)
    removed_characters = sum(span["end"] - span["start"] for span in spans)
    manifest: dict[str, Any] = {
        "policy_version": TERMINAL_SANITIZER_POLICY_VERSION,
        "visual_copy_only": True,
        "input_sha256": _digest(text),
        "output_sha256": _digest(normalized),
        "input_characters": len(text),
        "output_characters": len(normalized),
        "changed": normalized != text,
        "complete_sequences_removed": sum(removed.values()) - sum(incomplete.values()),
        "removed_sequence_counts": dict(sorted(removed.items())),
        "removed_source_characters": removed_characters,
        "removed_spans": spans,
        "incomplete_sequence_counts": dict(sorted(incomplete.items())),
        "incomplete_markers_inserted": inserted_markers,
        **line_editing,
        "literal_unicode_labels_preserved": True,
    }
    return TerminalSanitizeResult(normalized, manifest)


BACKGROUND = "#FFFFFF"
FOREGROUND = "#111111"
BASE_WIDTH = 2048
MAX_PAGE_HEIGHT = 4096
FONT_SIZE = 18
LINE_HEIGHT = 25
PADDING = 24


class FontCoverageError(ValueError):
    pass


@dataclass(frozen=True)
class FontFace:
    path: Path
    index: int
    coverage: frozenset[int]
    font: ImageFont.FreeTypeFont


@lru_cache(maxsize=32768)
def glyph_advance(font: ImageFont.FreeTypeFont, character: str) -> float:
    return font.getlength(character)


@lru_cache(maxsize=32)
def _font_digest(path: Path, size: int, mtime_ns: int) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FONT_FILES = ("CascadiaMono.ttf", "NotoSansCJK-Regular.ttc", "DejaVuSansMono.ttf")


def _font_candidates(fonts: Path | None = None) -> list[Path]:
    if fonts is not None:
        return [fonts / name for name in FONT_FILES]
    configured = os.getenv("IMAGE_MEMORY_FONT_PATHS")
    if configured:
        return [Path(item) for item in configured.split(os.pathsep) if item]
    local = [Path(__file__).parent / "fonts" / name for name in FONT_FILES]
    if any(path.is_file() for path in local):
        return local
    return [
        Path("/System/Library/Fonts/Menlo.ttc"),
        Path("/System/Library/Fonts/Hiragino Sans GB.ttc"),
        Path("/usr/local/share/fonts/CascadiaMono.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("C:/Windows/Fonts/consola.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/seguisym.ttf"),
    ]


def _coverage(font: TTFont) -> frozenset[int]:
    result: set[int] = set()
    for table in font["cmap"].tables:
        result.update(table.cmap)
    return frozenset(result)


def load_font_faces(fonts: Path | None = None) -> tuple[FontFace, ...]:
    return _load_font_faces(tuple(_font_candidates(fonts)))


@lru_cache(maxsize=2)
def _load_font_faces(paths: tuple[Path, ...]) -> tuple[FontFace, ...]:
    faces: list[FontFace] = []
    for path in paths:
        if not path.is_file():
            continue
        if path.suffix.lower() == ".ttc":
            collection = TTCollection(path, lazy=True)
            for index, font_data in enumerate(collection.fonts):
                faces.append(
                    FontFace(
                        path=path,
                        index=index,
                        coverage=_coverage(font_data),
                        font=ImageFont.truetype(str(path), FONT_SIZE, index=index),
                    )
                )
            collection.close()
        else:
            font_data = TTFont(path, lazy=True)
            faces.append(
                FontFace(
                    path=path,
                    index=0,
                    coverage=_coverage(font_data),
                    font=ImageFont.truetype(str(path), FONT_SIZE),
                )
            )
            font_data.close()
    if not faces:
        raise FontCoverageError("No fonts loaded. Set IMAGE_MEMORY_FONT_PATHS or supply a directory with CascadiaMono.ttf, NotoSansCJK-Regular.ttc and DejaVuSansMono.ttf.")
    return tuple(faces)


class FontResolver:
    def __init__(self, fonts: Path | None = None) -> None:
        self.faces = load_font_faces(fonts)
        self._cache: dict[str, FontFace] = {}
        self._unicode_fallbacks: Counter[str] = Counter()

    def face_for(self, character: str) -> FontFace:
        cached = self._cache.get(character)
        if cached is not None:
            return cached
        codepoint = ord(character)
        for face in self.faces:
            if codepoint in face.coverage:
                self._cache[character] = face
                return face
        raise FontCoverageError(
            f"no configured font covers U+{codepoint:04X} ({character!r})"
        )

    @staticmethod
    def codepoint_label(character: str) -> str:
        width = 4 if ord(character) <= 0xFFFF else 8
        return f"[[U+{ord(character):0{width}X}]]"

    def display_units(
        self, character: str, *, record_fallback: bool = True
    ) -> tuple[tuple[str, FontFace], ...]:
        try:
            return ((character, self.face_for(character)),)
        except FontCoverageError:
            if record_fallback:
                self._unicode_fallbacks[character] += 1
            label = self.codepoint_label(character)
            return tuple((item, self.face_for(item)) for item in label)

    def renderable_text(self, text: str) -> str:
        output: list[str] = []
        for character in text:
            if character in {"\r", "\n"}:
                output.append(character)
                continue
            units = self.display_units(character, record_fallback=False)
            output.extend(item for item, _face in units)
        return "".join(output)

    def unicode_fallback_manifest(self) -> list[dict[str, str | int]]:
        return [
            {
                "codepoint": f"U+{ord(character):04X}",
                "source_character": character,
                "visual_label": self.codepoint_label(character),
                "occurrences": count,
            }
            for character, count in sorted(
                self._unicode_fallbacks.items(), key=lambda item: ord(item[0])
            )
        ]

    def manifest(self) -> list[dict[str, str | int]]:
        records: list[dict[str, str | int]] = []
        seen: set[tuple[Path, int]] = set()
        for face in self.faces:
            key = (face.path, face.index)
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "path": str(face.path),
                    "index": face.index,
                    "sha256": _font_digest(
                        face.path, face.path.stat().st_size, face.path.stat().st_mtime_ns
                    ),
                }
            )
        return records


def _expand_tabs(text: str) -> str:
    output: list[str] = []
    column = 0
    for character in text:
        if character == "\t":
            count = 4 - (column % 4)
            output.append(" " * count)
            column += count
        else:
            output.append(character)
            column = 0 if character == "\n" else column + 1
    return "".join(output)


def _strip_ansi(text: str) -> str:
    return sanitize_terminal_text(text).text


def _visual_lines(
    text: str, resolver: FontResolver, available_width: int
) -> list[list[tuple[str, FontFace]]]:
    text = _expand_tabs(text.replace("\r\n", "\n").replace("\r", "\n"))
    logical_lines = text.split("\n")
    visual: list[list[tuple[str, FontFace]]] = []
    for logical in logical_lines:
        current: list[tuple[str, FontFace]] = []
        width = 0.0
        if not logical:
            visual.append(current)
            continue
        for source_character in logical:
            for character, face in resolver.display_units(source_character):
                advance = glyph_advance(face.font, character)
                if current and width + advance > available_width:
                    visual.append(current)
                    current = []
                    width = 0.0
                current.append((character, face))
                width += advance
        visual.append(current)
    if text.endswith("\n") and visual and not visual[-1]:
        visual.pop()
    return visual or [[]]


def _draw_visual_line(
    draw: ImageDraw.ImageDraw,
    line: list[tuple[str, FontFace]],
    x: int,
    y: int,
) -> None:
    cursor = float(x)
    run: list[str] = []
    run_face: FontFace | None = None

    def flush() -> None:
        nonlocal cursor, run
        if run_face is None or not run:
            return
        text = "".join(run)
        draw.text((cursor, y), text, font=run_face.font, fill=FOREGROUND)
        cursor += run_face.font.getlength(text)
        run = []

    for character, face in line:
        if run_face is not None and face != run_face:
            flush()
        run_face = face
        run.append(character)
    flush()


def make_canvas(
    width: int,
    height: int,
    background: str,
    *,
    backend: str = "cpu",
    cuda_device: int = 0,
):
    if backend == "cpu":
        image = Image.new("RGB", (width, height), background)
        return image, ImageDraw.Draw(image)
    if backend == "gpu":
        image = canvas.GPUCanvas(width, height, background, device_id=cuda_device)
        return image, image
    raise ValueError("backend must be cpu or gpu")


def render_text_pages(
    text: str,
    output_dir: Path,
    stem: str,
    *,
    page_label: str | None = None,
    always_page_suffix: bool = False,
    fonts: Path | None = None,
    backend: str = "cpu",
    cuda_device: int = 0,
) -> list[Path]:
    text = _strip_ansi(text)
    text.encode("utf-8", errors="strict")
    resolver = FontResolver(fonts)
    lines = _visual_lines(text, resolver, BASE_WIDTH - 2 * PADDING)
    total_lines_per_page = max(1, (MAX_PAGE_HEIGHT - 2 * PADDING) // LINE_HEIGHT)
    header_line_count = 2 if page_label else 0
    lines_per_page = max(1, total_lines_per_page - header_line_count)
    chunks = [
        lines[index : index + lines_per_page]
        for index in range(0, len(lines), lines_per_page)
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for page_index, chunk in enumerate(chunks, start=1):
        display_lines = chunk
        if page_label:
            header = _visual_lines(
                f"{page_label} — PAGE {page_index}/{len(chunks)}",
                resolver,
                BASE_WIDTH - 2 * PADDING,
            )
            display_lines = [*header, [], *chunk]
        height = min(
            MAX_PAGE_HEIGHT,
            max(
                2 * PADDING + LINE_HEIGHT,
                2 * PADDING + len(display_lines) * LINE_HEIGHT,
            ),
        )
        image, draw = make_canvas(
            BASE_WIDTH, height, BACKGROUND,
            backend=backend, cuda_device=cuda_device,
        )
        for line_index, line in enumerate(display_lines):
            _draw_visual_line(draw, line, PADDING, PADDING + line_index * LINE_HEIGHT)
        filename = (
            f"{stem}_p{page_index:03d}.png"
            if len(chunks) > 1 or always_page_suffix
            else f"{stem}.png"
        )
        path = output_dir / filename
        image.save(
            path, format="PNG", optimize=False,
            compress_level=1,
        )
        paths.append(path)
    return paths


def save_target_page(canvas, destination: Path, target: dict) -> dict:
    if target["estimator"] != ESTIMATOR:
        raise ValueError("unsupported visual token estimator")
    geometry = plan_visual_token_resize(
        *canvas.size, target_numerator=target["target_numerator"],
        target_denominator=target["target_denominator"],
        detail=target["detail"],
    )
    size = geometry["width"], geometry["height"]
    if isinstance(canvas, Image.Image):
        image = canvas if canvas.mode == "RGB" else canvas.convert("RGB")
        if size != canvas.size:
            image = image.resize(size, resample=Image.Resampling.LANCZOS)
    else:
        image = canvas.to_image(size)
    if destination.suffix == ".jpg":
        image.save(destination, format="JPEG", quality=95, subsampling=0)
    else:
        image.save(destination, format="PNG", compress_level=3)
    return geometry


def downscale_png_to_visual_token_ratio(
    path: Path,
    *,
    target_numerator: int,
    target_denominator: int,
    estimator: str = ESTIMATOR,
    detail: str = DETAIL,
    destination: Path | None = None,
) -> dict[str, object]:
    if estimator != ESTIMATOR:
        raise ValueError("unsupported visual token estimator")
    with Image.open(path) as opened:
        original_width, original_height = opened.size
        geometry = plan_visual_token_resize(original_width, original_height,
            target_numerator=target_numerator, target_denominator=target_denominator,
            detail=detail)
        width, height = geometry["width"], geometry["height"]
        target = destination or path
        resize = (width, height) != opened.size
        if not resize and target == path:
            return geometry
        image = opened if opened.mode == "RGB" else opened.convert("RGB")
        if resize:
            image = image.resize((width, height), resample=Image.Resampling.LANCZOS)
        if target.suffix == ".jpg":
            image.save(target, format="JPEG", quality=95, subsampling=0)
        else:
            image.save(target, format="PNG", compress_level=3)
    return geometry
