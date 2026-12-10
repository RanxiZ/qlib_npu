"""Conservative stage-only MSE verdict from known nearest %.6f A0 logs."""
from decimal import Decimal
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent.parent / "qrun/scores.json"
HALF_WIDTH = Decimal("0.0000005")
STAGE_PLACES = 4


def verdict(recorded, candidate):
    center, value = Decimal(recorded), Decimal(candidate)
    assert center > HALF_WIDTH and value >= 0
    lower, upper = center - HALF_WIDTH, center + HALF_WIDTH
    # Non-negative MSE makes the integer bins monotone. Keep both possible end points.
    low_bin = int(lower.scaleb(STAGE_PLACES))
    high_bin = int(upper.scaleb(STAGE_PLACES))
    candidate_bin = int(value.scaleb(STAGE_PLACES))
    if low_bin == high_bin == candidate_bin:
        result = "PASS"
    elif not low_bin <= candidate_bin <= high_bin:
        result = "FAIL"
    else:
        result = "UNKNOWN"
    return {"stage_verdict": result, "a100_possible": [str(lower), str(upper)],
            "a100_raw": None, "exact_raw_error": None}


def main():
    source = json.loads(NATIVE.read_text())
    rows = []
    for row in source["trajectory"]:
        rows.append(dict(epoch=row["epoch"], split=row["split"], a100_display=row["a0_rounded"],
                         npu_raw=row["mse"], **verdict(row["a0_rounded"], row["mse"])))
    print(json.dumps(dict(stage_decimal_places=STAGE_PLACES, source=str(NATIVE.name),
                          recorder=source["recorder"], rows=rows), indent=2))


if __name__ == "__main__":
    main()
