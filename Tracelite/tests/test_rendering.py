from pathlib import Path

from PIL import Image

from Tracelite.Render.renderer import CompactObservationInput, render_observation
from Tracelite.Render.rendering import RenderingStrategy, estimate_visual_tokens

SAMPLE = Path(__file__).resolve().parents[2] / "examples/assets/django__django-13279.txt"


def test_rendering(tmp_path: Path) -> None:
    observation = CompactObservationInput(
        observation_index=2,
        tool_message_index=2,
        page_index=1,
        page_count=1,
        role="tool",
        tool_call_id="django__django-13279-step2-tool2",
        project_root="/testbed",
        content=SAMPLE.read_text(encoding="utf-8"),
        tool_name="bash",
        visual_whitespace_policy="compact_visual_whitespace_v2",
    )
    tokens = {}
    for factor in (1, 4):
        pages = render_observation(
            observation,
            tmp_path / f"{factor}x",
            strategy=RenderingStrategy(factor=factor),
        )
        assert len(pages) == 1
        with Image.open(pages[0]) as image:
            assert image.format == "PNG"
            image.load()
            assert any(low < high for low, high in image.convert("RGB").getextrema())
            tokens[factor] = estimate_visual_tokens(*image.size)["tokens"]

    assert 0 < tokens[4] <= tokens[1] // 4
