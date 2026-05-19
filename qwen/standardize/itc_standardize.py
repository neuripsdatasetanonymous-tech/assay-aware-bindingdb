"""Standardize ITC extraction JSON files to conform to itc_schema.json.

Normalizations applied to each record's `structured_description`:
- Replace Unicode micro signs (µ U+00B5, μ U+03BC) with ASCII 'u' everywhere in strings.
- Strip units from numeric-string fields and convert to the schema's target unit:
    * concentrations -> uM   (mM*1000, nM/1000, M*1e6)
    * solution_volume, first_volume, subsequent_volume -> uL (mL*1000, L*1e6)
    * duration, spacing -> s  (min*60, ms/1000, h*3600)
    * temperature_c -> number string in °C
    * stirring_speed -> number string in rpm
    * total_count -> integer string
- Convert pH from string to number (schema declares it as number).
- Preserve ranges like "75-225" (converted element-wise when units attached).
- Preserve null values.

Usage:
    python itc_standardize.py
    python itc_standardize.py \
        --input_dir /path/to/extraction_results \
        --output_dir /path/to/standardized_results \
        --schema_path /path/to/itc_schema.json
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
QWEN_DIR = SCRIPT_DIR.parent
REPO_ROOT = QWEN_DIR.parent

DEFAULT_INPUT_DIR = QWEN_DIR / "itc_extraction_results_two_step_bindingdb"
DEFAULT_OUTPUT_DIR = (
    QWEN_DIR / "itc_extraction_results_two_step_bindingdb_standardized"
)
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schema" / "itc_schema.json"


MICRO_CHARS = ["\u00b5", "\u03bc"]  # µ (micro sign), μ (greek mu)


def ascii_u(text):
    """Replace Unicode micro characters with ASCII 'u' in a string."""
    if not isinstance(text, str):
        return text
    out = text
    for ch in MICRO_CHARS:
        out = out.replace(ch, "u")
    return out


def deep_ascii_u(obj):
    """Recursively replace Unicode micro with ASCII 'u' in any strings."""
    if isinstance(obj, str):
        return ascii_u(obj)
    if isinstance(obj, dict):
        return {k: deep_ascii_u(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_ascii_u(v) for v in obj]
    return obj


# --- unit parsing helpers ---------------------------------------------------

# Concentration: M, mM, uM, nM, pM
CONC_FACTORS_TO_UM = {
    "m": 1_000_000.0,       # M -> uM
    "mm": 1000.0,           # mM -> uM
    "um": 1.0,
    "nm": 0.001,
    "pm": 0.000001,
}

# Volume: L, mL, uL
VOL_FACTORS_TO_UL = {
    "l": 1_000_000.0,
    "ml": 1000.0,
    "ul": 1.0,
}

# Time: h, min, s, ms
TIME_FACTORS_TO_S = {
    "h": 3600.0,
    "hr": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "ms": 0.001,
}


NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def _fmt(num):
    """Format number: integer if clean, else trimmed float."""
    if num is None:
        return None
    if abs(num - round(num)) < 1e-9:
        return str(int(round(num)))
    # strip trailing zeros
    s = f"{num:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _extract_unit(value_str, factor_table):
    """Return (unit_key, factor) if any known unit is present in value_str (case-insensitive).
    Longest match wins so 'mm' doesn't shadow 'm' when 'mm' is present.
    """
    s = ascii_u(value_str).lower()
    # Strip non-letter chars between number and unit word but keep letters
    candidates = sorted(factor_table.keys(), key=len, reverse=True)
    for key in candidates:
        # Match whole-word-ish: key must appear and not be part of a longer letter sequence
        pattern = r"(?<![a-z])" + re.escape(key) + r"(?![a-z])"
        if re.search(pattern, s):
            return key, factor_table[key]
    return None, None


def _convert_scalar(value_str, factor_table, default_factor=1.0):
    """Parse a number from value_str and scale it by the unit factor found.
    If no unit found, assume already in target unit (factor=default_factor).
    Returns float or None if no number parsed.
    """
    s = ascii_u(value_str)
    m = NUMBER_RE.search(s)
    if not m:
        return None
    num = float(m.group(0))
    _, factor = _extract_unit(s, factor_table)
    if factor is None:
        factor = default_factor
    return num * factor


def normalize_unit_field(value, factor_table):
    """Normalize a scalar-or-range string to a plain numeric string in target units.
    Handles None, numeric, range like '75-225 uM' or '75 - 225 uM', plain numbers.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _fmt(float(value))
    if not isinstance(value, str):
        return value

    s = ascii_u(value).strip()
    if not s:
        return None

    # detect single unit on the whole expression; apply to all numbers in range
    _, factor = _extract_unit(s, factor_table)
    if factor is None:
        factor = 1.0

    # range like "a-b" where both are numbers (allow spaces and decimal)
    range_match = re.match(
        r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*[-–]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\b",
        s,
    )
    if range_match:
        a = float(range_match.group(1)) * factor
        b = float(range_match.group(2)) * factor
        return f"{_fmt(a)}-{_fmt(b)}"

    m = NUMBER_RE.search(s)
    if not m:
        return None
    return _fmt(float(m.group(0)) * factor)


def normalize_plain_number_field(value):
    """Strip units/whitespace; keep as numeric string. For temperature, stirring_speed, total_count."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _fmt(float(value))
    if not isinstance(value, str):
        return value
    s = ascii_u(value).strip()
    if not s:
        return None
    # range?
    range_match = re.match(
        r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*[-–]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\b",
        s,
    )
    if range_match:
        return f"{_fmt(float(range_match.group(1)))}-{_fmt(float(range_match.group(2)))}"
    m = NUMBER_RE.search(s)
    if not m:
        return None
    return _fmt(float(m.group(0)))


def normalize_ph(value):
    """pH schema type is number; coerce from string/int when possible."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = ascii_u(value).strip()
        m = NUMBER_RE.search(s)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def normalize_text(value):
    """For string fields that aren't numeric: just strip and fix micro char."""
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    return ascii_u(value).strip() or None


# --- schema application -----------------------------------------------------


def standardize_structured_description(sd):
    """Return a new dict with fields normalized to conform to itc_schema.json."""
    if not isinstance(sd, dict):
        return sd

    out = {}

    instr = sd.get("instrument") or {}
    out["instrument"] = {"model": normalize_text(instr.get("model"))}

    prot = sd.get("protein") or {}
    out["protein"] = {
        "name": normalize_text(prot.get("name")),
        "location": normalize_text(prot.get("location")),
        "concentration": normalize_unit_field(prot.get("concentration"), CONC_FACTORS_TO_UM),
        "solution_volume": normalize_unit_field(prot.get("solution_volume"), VOL_FACTORS_TO_UL),
    }

    lig = sd.get("ligand") or {}
    out["ligand"] = {
        "name": normalize_text(lig.get("name")),
        "location": normalize_text(lig.get("location")),
        "concentration": normalize_unit_field(lig.get("concentration"), CONC_FACTORS_TO_UM),
    }

    ac = sd.get("assay_conditions") or {}
    ip = ac.get("injection_parameters") or {}
    out["assay_conditions"] = {
        "buffer_composition": normalize_text(ac.get("buffer_composition")),
        "pH": normalize_ph(ac.get("pH")),
        "temperature_c": normalize_plain_number_field(ac.get("temperature_c")),
        "stirring_speed": normalize_plain_number_field(ac.get("stirring_speed")),
        "reference_cell_content": normalize_text(ac.get("reference_cell_content")),
        "control_method": normalize_text(ac.get("control_method")),
        "injection_parameters": {
            "first_volume": normalize_unit_field(ip.get("first_volume"), VOL_FACTORS_TO_UL),
            "subsequent_volume": normalize_unit_field(ip.get("subsequent_volume"), VOL_FACTORS_TO_UL),
            "duration": normalize_unit_field(ip.get("duration"), TIME_FACTORS_TO_S),
            "spacing": normalize_unit_field(ip.get("spacing"), TIME_FACTORS_TO_S),
            "total_count": normalize_plain_number_field(ip.get("total_count")),
        },
    }

    da = sd.get("data_analysis") or {}
    out["data_analysis"] = {"binding_model": normalize_text(da.get("binding_model"))}

    return out


# --- optional schema validation ---------------------------------------------


def try_validate(record_for_schema, schema):
    """Validate using jsonschema if available; otherwise skip silently.
    record_for_schema must include pmid and instrument/protein/ligand/... at the top level.
    """
    try:
        import jsonschema  # type: ignore
    except Exception:
        return None
    try:
        jsonschema.validate(record_for_schema, schema)
        return True, None
    except jsonschema.ValidationError as e:
        return False, str(e)


# --- file driver ------------------------------------------------------------


def process_file(
    in_path: Path,
    out_path: Path,
    schema: dict,
    validator_issues: list,
):
    with in_path.open() as f:
        data = json.load(f)

    # Apply ASCII-u normalization across the whole record first, then structured fixups.
    data = deep_ascii_u(data)

    if not isinstance(data, dict):
        out_path.write_text(json.dumps(data, indent=4, ensure_ascii=False))
        return

    for rid, rec in data.items():
        if not isinstance(rec, dict):
            continue
        sd = rec.get("structured_description")
        if sd is None:
            continue
        new_sd = standardize_structured_description(sd)
        rec["structured_description"] = new_sd

        # schema validation against the structured_description + pmid
        validation_record = {"pmid": str(rec.get("pmid", "")), **new_sd}
        result = try_validate(validation_record, schema)
        if result is not None:
            ok, err = result
            if not ok:
                validator_issues.append(f"{in_path.name}::{rid}: {err.splitlines()[0]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standardize ITC extraction JSON files."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Input JSON directory (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Standardized JSON directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--schema_path",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help=f"ITC JSON Schema path (default: {DEFAULT_SCHEMA_PATH})",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    schema_path = args.schema_path.expanduser().resolve()

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory not found: {input_dir}")
    if not schema_path.is_file():
        raise FileNotFoundError(f"ITC schema not found: {schema_path}")

    with schema_path.open("r", encoding="utf-8") as f:
        schema = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)

    validator_issues: list = []
    files = sorted(input_dir.glob("*.json"))
    for in_path in files:
        out_path = output_dir / in_path.name
        process_file(in_path, out_path, schema, validator_issues)

    print(f"Input: {input_dir}")
    print(f"Schema: {schema_path}")
    print(f"Processed {len(files)} file(s). Output -> {output_dir}")
    if validator_issues:
        print(f"Schema validation issues: {len(validator_issues)} (showing up to 20):")
        for line in validator_issues[:20]:
            print(" -", line)


if __name__ == "__main__":
    main()
