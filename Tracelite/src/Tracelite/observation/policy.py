from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..Overlap.overlap_clear import OverlapClearPolicy
from ..Render.renderer import CompactObservationInput, render_observation
from ..Render.rendering import RenderingStrategy

DEFAULT_RECENT_OA_COUNT = 3
# Retained for backwards-compatible imports.  The old OA 1..5 all-text
# exception is deliberately disabled: the recent window applies immediately.
TEXT_ONLY_THROUGH_OA_COUNT = 0


@dataclass(frozen=True)
class ResponsesObservationRef:
    """One native Responses function output and its causal OA location."""

    input_index: int
    sequence_index: int
    oa_index: int
    tool_index: int
    tool_call_id: str
    content: str
    tool_name: str | None = None
    tool_arguments: str | None = None


@dataclass(frozen=True)
class ResponsesObservationPartition:
    """Early image observations and the latest native-text OA window."""

    image_observations: tuple[ResponsesObservationRef, ...]
    text_observations: tuple[ResponsesObservationRef, ...]
    image_oa_indexes: tuple[int, ...]
    text_oa_indexes: tuple[int, ...]

    @property
    def uses_images(self) -> bool:
        return bool(self.image_observations)

    @property
    def image_input_indexes(self) -> tuple[int, ...]:
        return tuple(item.input_index for item in self.image_observations)

    @property
    def text_input_indexes(self) -> tuple[int, ...]:
        return tuple(item.input_index for item in self.text_observations)


def enumerate_responses_observations(
    items: Sequence[Any],
) -> tuple[ResponsesObservationRef, ...]:
    """Validate native Responses call linkage and enumerate visible outputs.

    Consecutive ``function_call`` items form one OA/tool batch.  Their matching
    ``function_call_output`` items may be separated by opaque reasoning or
    message items, but every call ID must be unique and consumed exactly once.
    """

    pending: dict[str, tuple[int, int, str | None, str | None]] = {}
    known_call_ids: set[str] = set()
    consumed_call_ids: set[str] = set()
    observations: list[ResponsesObservationRef] = []
    oa_index = 0
    for input_index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type == "function_call":
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Responses history has an empty function call_id")
            if call_id in known_call_ids:
                raise ValueError("Responses history has a duplicate function call_id")
            if not pending:
                oa_index += 1
            name = item.get("name")
            arguments = item.get("arguments")
            pending[call_id] = (
                oa_index,
                len(pending) + 1,
                name if isinstance(name, str) else None,
                arguments if isinstance(arguments, str) else None,
            )
            known_call_ids.add(call_id)
            continue
        if item_type != "function_call_output":
            continue
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("function_call_output has an empty call_id")
        if call_id in consumed_call_ids:
            raise ValueError("Responses history repeats a function_call_output")
        location = pending.pop(call_id, None)
        if location is None:
            raise ValueError(
                "function_call_output does not match a preceding function_call"
            )
        output = item.get("output")
        if not isinstance(output, str):
            raise ValueError("function_call_output must contain text before rendering")
        consumed_call_ids.add(call_id)
        observations.append(
            ResponsesObservationRef(
                input_index=input_index,
                sequence_index=len(observations) + 1,
                oa_index=location[0],
                tool_index=location[1],
                tool_call_id=call_id,
                content=output,
                tool_name=location[2],
                tool_arguments=location[3],
            )
        )
    if pending:
        raise ValueError("Responses history contains function calls without outputs")
    return tuple(observations)


def _unique_oa_indexes(
    observations: Sequence[ResponsesObservationRef],
) -> tuple[int, ...]:
    return tuple(dict.fromkeys(item.oa_index for item in observations))


def partition_responses_observations(
    observations: Sequence[ResponsesObservationRef],
    *,
    recent_oa_count: int = DEFAULT_RECENT_OA_COUNT,
) -> ResponsesObservationPartition:
    """Image observations outside the exact recent-OA text window.

    Assistant reasoning, function calls, opaque reasoning items and all other
    Responses items are outside this partition and remain native.  Every tool
    output in the same OA is assigned to the same transport.
    """

    if recent_oa_count < 0:
        raise ValueError("recent_oa_count must be non-negative")
    observations = tuple(observations)
    oa_indexes = _unique_oa_indexes(observations)
    if oa_indexes and oa_indexes != tuple(range(1, oa_indexes[-1] + 1)):
        raise ValueError("Responses observation OA indexes are not contiguous")
    if not observations:
        return ResponsesObservationPartition(
            image_observations=(),
            text_observations=observations,
            image_oa_indexes=(),
            text_oa_indexes=oa_indexes,
        )

    cutoff_oa = oa_indexes[-1] - recent_oa_count
    image = tuple(item for item in observations if item.oa_index <= cutoff_oa)
    text = tuple(item for item in observations if item.oa_index > cutoff_oa)
    return ResponsesObservationPartition(
        image_observations=image,
        text_observations=text,
        image_oa_indexes=_unique_oa_indexes(image),
        text_oa_indexes=_unique_oa_indexes(text),
    )


class RequestTransformer:
    def __init__(self, root: Path, project_root: str, strategy: RenderingStrategy):
        self.root = Path(root).resolve()
        self.project_root = project_root
        self.strategy = strategy
        self.snapshots = self.root / "request_snapshots"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        self.request_index = max(
            (int(p.stem[8:]) for p in self.snapshots.glob("request_*.json")
             if p.stem[8:].isdigit()),
            default=0,
        )
        self.overlap_clear_policy = OverlapClearPolicy(self.root / "overlap_clear_state.json")

    def _render(self, obs: ResponsesObservationRef, content: str, directory: Path):
        source = CompactObservationInput(
            observation_index=obs.oa_index,
            tool_message_index=obs.tool_index,
            page_index=1,
            page_count=1,
            role="tool",
            tool_call_id=obs.tool_call_id,
            project_root=self.project_root,
            content=content,
            input_index=obs.input_index,
            sequence_index=obs.sequence_index,
            tool_name=obs.tool_name,
            tool_arguments=obs.tool_arguments,
            visual_whitespace_policy="compact_visual_whitespace_v2",
        )
        pages = render_observation(source, directory / source.stem, strategy=self.strategy)
        for index, path in enumerate(pages, 1):
            yield {
                "input_index": obs.input_index,
                "tool_call_id": obs.tool_call_id,
                "page_index": index,
                "path": path,
            }

    def transform_responses_observation_history(
        self, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], Path]:
        if payload.get("previous_response_id") is not None:
            raise ValueError("TraceLite requires the full raw observation history")
        if not isinstance(payload.get("input"), list):
            raise ValueError("Responses input must be a list")
        observations = enumerate_responses_observations(payload["input"])
        partition = partition_responses_observations(observations)
        policy = self.overlap_clear_policy
        rewritten, removed, audit = policy.plan(observations, partition)
        cleared = set(policy.state.get("page_cleared_call_ids", []))
        request_index = self.request_index + 1
        stem = f"request_{request_index:04d}"
        directory = self.root / "images" / stem
        transformed = deepcopy(payload)
        items = transformed["input"]
        pages = []
        for obs in partition.image_observations:
            index = obs.input_index
            if index in removed:
                items[index]["output"] = f"[observation removed: {removed[index]}]"
            elif obs.tool_call_id in cleared:
                items[index]["output"] = "[observation removed: image_count_clear_keep_latest_5]"
            else:
                pages.extend(self._render(obs, rewritten.get(index, obs.content), directory))
                items[index]["output"] = []

        retained = policy.filter_image_pages(pages)
        for page in retained:
            encoded = base64.b64encode(page["path"].read_bytes()).decode("ascii")
            items[page["input_index"]]["output"].append({
                "type": "input_image",
                "image_url": f"data:image/{self.strategy.image_format};base64,{encoded}",
                "detail": "high",
            })
        for obs in partition.image_observations:
            item = items[obs.input_index]
            if item["output"] == []:
                item["output"] = [{
                    "type": "input_text",
                    "text": "[observation images cleared; latest 5 images retained]",
                }]

        snapshot = self.snapshots / f"{stem}.json"
        with snapshot.open("x", encoding="utf-8") as stream:
            json.dump({
                "request_index": request_index,
                "overlap_clear_policy": audit,
                "retained_page_ids": [
                    f"{p['tool_call_id']}:{p['page_index']}" for p in retained
                ],
            }, stream, indent=2)
        self.request_index = request_index
        return transformed, snapshot
