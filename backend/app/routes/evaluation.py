from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter

BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BACKEND_ROOT / "evaluation" / "results"

router = APIRouter(prefix="/api/v1", tags=["evaluation"])


def _read_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/evaluation")
def get_evaluation() -> dict[str, Any]:
    dev_compare = _read_json_if_exists(RESULTS_DIR / "dev_retrieval_compare.json")
    test_retrieval = _read_json_if_exists(RESULTS_DIR / "test_retrieval.json")
    test_gen = _read_json_if_exists(RESULTS_DIR / "test_generation_summary.json")

    if not any((dev_compare, test_retrieval, test_gen)):
        return {"available": False, "message": "Not evaluated yet."}

    sanitized_test_ret = None
    if isinstance(test_retrieval, dict):
        sanitized_test_ret = {
            k: v for k, v in test_retrieval.items() if k not in ("per_case", "gate_details")
        }

    return {
        "available": True,
        "dev_retrieval_compare": dev_compare,
        "test_retrieval": sanitized_test_ret,
        "test_generation": test_gen,
    }
