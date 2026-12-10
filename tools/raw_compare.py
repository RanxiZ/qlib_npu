"""Compare numeric archives without quantization or acceptance thresholds."""
import argparse
import json
import sys
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "_handoff"))
from decimal_agreement import matching_decimal_places


def load(path):
    return json.loads(Path(path).read_text(), parse_float=Decimal)


def value(item):
    meta = item if isinstance(item, dict) else {"value": item, "precision": "raw"}
    raw = meta.get("value")
    result = {**meta, "value": None if raw is None else str(raw)}
    if result.get("precision") != "raw":
        return result, None
    try:
        num = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        num = None
    if num is None or not num.is_finite():
        result["precision"] = "missing_or_nonfinite"
        return result, None
    return result, num


def difference(reference, observed):
    ref, a = value(reference)
    obs, b = value(observed)
    result = {"a100": ref, "npu": obs, "status": "UNKNOWN",
              "signed_error": None, "absolute_error": None, "relative_error": None,
              "matching_decimal_digits": None, "decimal_match": "UNKNOWN"}
    if a is None or b is None:
        return result
    count = matching_decimal_places(a, b)
    if format(a, "f").partition(".")[0] != format(b, "f").partition(".")[0]:
        result.update(matching_decimal_digits=0, decimal_match="different_integer_or_sign")
    elif count == "all":
        result["decimal_match"] = "all"
    else:
        result.update(matching_decimal_digits=count, decimal_match="finite_prefix")
    with localcontext() as ctx:
        ctx.prec = max(60, max(a.adjusted(), b.adjusted()) -
                       min(a.as_tuple().exponent, b.as_tuple().exponent) + 5)
        delta = b - a
        absolute = abs(delta)
        result.update(status="exact" if not delta else "different",
                      signed_error=str(delta) if delta else "0",
                      absolute_error=str(absolute) if delta else "0",
                      relative_error=str(absolute / abs(a)) if a and delta else ("0" if not delta else None))
    return result


def panel(rows):
    values = [Decimal(r["absolute_error"]) for r in rows if r["absolute_error"] is not None]
    result = {"coverage": [len(values), len(rows)], "mae": None, "rms": None,
              "p99": None, "max_abs": None}
    if values and len(values) == len(rows):
        with localcontext() as ctx:
            ctx.prec = 60
            n = len(values)
            result.update(mae=str(sum(values) / n),
                          rms=str((sum(v*v for v in values) / n).sqrt()),
                          p99=str(sorted(values)[(99*n + 99)//100 - 1]),
                          max_abs=str(max(values)))
    return result


def compare(reference, candidate, before=None):
    def measured(a, b, prior):
        row = difference(a, b)
        if before is not None:
            row["before"] = difference(a, prior)
            old, new = row["before"]["absolute_error"], row["absolute_error"]
            with localcontext() as ctx:
                ctx.prec = 60
                row["abs_error_change"] = str(Decimal(new) - Decimal(old)) if None not in (new, old) else None
        return row

    def rows(key):
        a, b = reference.get(key, {}), candidate.get(key, {})
        prior = (before or {}).get(key, {})
        return {name: measured(a.get(name), b.get(name), prior.get(name))
                for name in dict.fromkeys([*a, *b])}

    result = {"source_ids": {k: r.get("recorder") for k, r in
                             [("a100", reference), ("npu", candidate), ("before", before or {})]},
              "metrics": rows("metrics"), "mse": rows("mse"), "operator_panels": {}}
    result["natural_fit"] = {}
    for name in ("epochs", "best_epoch"):
        a, b = reference.get(name), candidate.get(name)
        result["natural_fit"][name] = {"a100": a, "npu": b, "match": a == b if None not in (a, b) else None}
    for name, a in reference.get("operator_panels", {}).items():
        b = candidate.get("operator_panels", {}).get(name)
        if b is None or len(a) != len(b):
            result["operator_panels"][name] = {"status": "UNKNOWN", "reason": "missing or unequal coverage"}
            continue
        prior = (before or {}).get("operator_panels", {}).get(name, [])
        samples = [measured(x, y, prior[i] if len(prior) == len(a) else None)
                   for i, (x, y) in enumerate(zip(a, b))]
        result["operator_panels"][name] = {"stats": panel(samples), "samples": samples}
        if before is not None:
            result["operator_panels"][name]["before_stats"] = panel([r["before"] for r in samples])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference")
    cli.add_argument("candidate")
    cli.add_argument("--before")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = compare(load(args.reference), load(args.candidate), load(args.before) if args.before else None)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
