"""Write JSON Schemas to docs/schema/. Run from agent/: python -m app.export_schema"""

import json
from pathlib import Path

from app.protocol import ResetRequest, TickRequest, TickResponse

OUT = Path(__file__).resolve().parents[2] / "docs" / "schema"
MODELS = {
    "tick_request": TickRequest,
    "tick_response": TickResponse,
    "reset_request": ResetRequest,
}


def render() -> dict[str, str]:
    return {
        f"{name}.json": json.dumps(m.model_json_schema(), indent=2, sort_keys=True) + "\n"
        for name, m in MODELS.items()
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fname, text in render().items():
        (OUT / fname).write_text(text)
