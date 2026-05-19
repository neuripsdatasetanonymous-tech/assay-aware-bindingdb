"""Standardize SPR extraction JSON files to conform to spr_schema.json.

Normalizations applied to each record's `structured_description`:
- Replace Unicode micro signs (µ U+00B5, μ U+03BC) with ASCII 'u' everywhere in strings.
- immobilization.concentration_for_immobilization -> number (uM) or null.
    * molar units (M, mM, uM, nM, pM) are converted to uM as a number.
    * mass units (mg/mL, ug/mL, ug/uL, etc.) -> null per schema note.
    * ranges / multi-values -> null (schema type is number | null, not string).
- immobilization.density_ru: keep as string-or-number, only ASCII-u fix.
- analyte.concentration_range: keep as string; normalize unit words and micro char.
- assay_conditions.assay_flow_rate (input is {value, unit}) -> single number (uL/min).
    * mL/min * 1000, L/min * 1e6, uL/min * 1.
    * ranges -> null (schema type number only).
- assay_conditions.pH -> number.
- assay_conditions.temperature_c -> string; numeric -> str; preserve "room temperature".
- assay_conditions.association_time_s / dissociation_time_s -> numeric string in s.
    * min * 60, ms / 1000, h * 3600.
- Other string fields: strip + ASCII-u only.

Usage:
    python spr_standardize.py
    python spr_standardize.py \
        --input_dir /path/to/extraction_results \
        --output_dir /path/to/standardized_results \
        --schema_path /path/to/spr_schema.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
QWEN_DIR = SCRIPT_DIR.parent
REPO_ROOT = QWEN_DIR.parent

DEFAULT_INPUT_DIR = QWEN_DIR / "spr_extraction_results_two_step_bindingdb"
DEFAULT_OUTPUT_DIR = (
    QWEN_DIR / "spr_extraction_results_two_step_bindingdb_standardized"
)
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schema" / "spr_schema.json"


MICRO_CHARS = ["\u00b5", "\u03bc"]  # µ, μ


def ascii_u(text):
    if not isinstance(text, str):
        return text
    out = text
    for ch in MICRO_CHARS:
        out = out.replace(ch, "u")
    return out


def deep_ascii_u(obj):
    if isinstance(obj, str):
        return ascii_u(obj)
    if isinstance(obj, dict):
        return {k: deep_ascii_u(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_ascii_u(v) for v in obj]
    return obj


# --- unit parsing -----------------------------------------------------------

CONC_FACTORS_TO_UM = {
    "m": 1_000_000.0,
    "mm": 1000.0,
    "um": 1.0,
    "nm": 0.001,
    "pm": 0.000001,
}

FLOW_FACTORS_TO_UL_PER_MIN = {
    "l/min": 1_000_000.0,
    "ml/min": 1000.0,
    "ul/min": 1.0,
}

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

# Mass-per-volume patterns => forces null for concentration_for_immobilization.
MASS_PER_VOLUME_RE = re.compile(
    r"(?:\bp?g|\bng|\bug|\bmg|\bg)\s*[/]\s*(?:m?l|u?l)\b",
    re.IGNORECASE,
)

NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
RANGE_RE = re.compile(
    r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*[-–]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\b"
)


def _fmt(num):
    if num is None:
        return None
    if abs(num - round(num)) < 1e-9:
        return str(int(round(num)))
    s = f"{num:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _find_unit(value_str, factor_table):
    s = ascii_u(value_str).lower()
    candidates = sorted(factor_table.keys(), key=len, reverse=True)
    for key in candidates:
        if "/" in key:
            # flow-rate keys like "ul/min" — match literally
            pattern = r"(?<![a-z])" + re.escape(key) + r"(?![a-z])"
        else:
            pattern = r"(?<![a-z])" + re.escape(key) + r"(?![a-z])"
        if re.search(pattern, s):
            return key, factor_table[key]
    return None, None


def _parse_range_pair(text):
    m = RANGE_RE.match(text)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


# --- field normalizers ------------------------------------------------------


def normalize_text(value):
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    return ascii_u(value).strip() or None


def normalize_ph(value):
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


def normalize_density_ru(value):
    """Schema allows string or number; just ASCII-u and pass through."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return ascii_u(value).strip() or None
    return value


def normalize_concentration_for_immobilization(value):
    """Schema: number or null, in uM. Mass units / ranges / multi-values -> null."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None

    s = ascii_u(value).strip()
    if not s:
        return None

    # If contains a mass-per-volume unit, the schema says null.
    if MASS_PER_VOLUME_RE.search(s):
        return None

    # If it's a range or a comma-separated list of multi-values, can't fit number type.
    if _parse_range_pair(s) is not None:
        return None
    if "," in s or ";" in s:
        return None

    _, factor = _find_unit(s, CONC_FACTORS_TO_UM)
    if factor is None:
        # No recognizable molar unit -> we can't be sure; be conservative and null.
        return None
    m = NUMBER_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0)) * factor
    except ValueError:
        return None


def normalize_concentration_range(value):
    """Schema: string. Keep as-is but ASCII-u and strip."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return ascii_u(value).strip() or None
    return str(value)


def normalize_temperature_c(value):
    """Schema: string. Allow 'room temperature' text verbatim; numerics -> numeric string."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _fmt(float(value))
    if not isinstance(value, str):
        return str(value)
    s = ascii_u(value).strip()
    if not s:
        return None
    # If purely a number with optional °C/C, coerce to number string; else keep free-text.
    stripped = re.sub(r"\s*°?\s*[cCfF]\s*$", "", s)
    if NUMBER_RE.fullmatch(stripped.strip()):
        try:
            return _fmt(float(stripped.strip()))
        except ValueError:
            pass
    return s


def normalize_time_seconds(value):
    """Schema: string or number in seconds. Emit numeric string (or range string)."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _fmt(float(value))
    if not isinstance(value, str):
        return str(value)
    s = ascii_u(value).strip()
    if not s:
        return None

    _, factor = _find_unit(s, TIME_FACTORS_TO_S)
    if factor is None:
        factor = 1.0  # assume already seconds

    pair = _parse_range_pair(s)
    if pair is not None:
        a, b = pair
        return f"{_fmt(a * factor)}-{_fmt(b * factor)}"

    m = NUMBER_RE.search(s)
    if not m:
        return None
    return _fmt(float(m.group(0)) * factor)


def normalize_flow_rate(value):
    """Input shape seen: {'value': <num|str|None>, 'unit': <str|None>}.
    Schema expects a plain number (uL/min). Range / unparseable -> None.
    """
    if value is None:
        return None

    # If already a bare number/string, try to use as-is in uL/min.
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = ascii_u(value).strip()
        _, factor = _find_unit(s, FLOW_FACTORS_TO_UL_PER_MIN)
        if factor is None:
            factor = 1.0
        if _parse_range_pair(s) is not None:
            return None
        m = NUMBER_RE.search(s)
        if not m:
            return None
        return float(m.group(0)) * factor

    if not isinstance(value, dict):
        return None

    v = value.get("value")
    u = value.get("unit")

    # Determine factor from provided unit; fall back to 1 (assume uL/min).
    factor = 1.0
    if isinstance(u, str) and u.strip():
        u_norm = ascii_u(u).lower().strip()
        # normalize common variations
        u_norm = u_norm.replace("μ", "u").replace(" ", "")
        # match known keys
        for key in sorted(FLOW_FACTORS_TO_UL_PER_MIN.keys(), key=len, reverse=True):
            if key.replace(" ", "") in u_norm:
                factor = FLOW_FACTORS_TO_UL_PER_MIN[key]
                break

    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) * factor
    if isinstance(v, str):
        s = ascii_u(v).strip()
        if _parse_range_pair(s) is not None:
            return None  # schema type is number
        m = NUMBER_RE.search(s)
        if not m:
            return None
        try:
            return float(m.group(0)) * factor
        except ValueError:
            return None
    return None


# --- schema application -----------------------------------------------------


def standardize_structured_description(sd):
    if not isinstance(sd, dict):
        return sd

    out = {}

    instr = sd.get("instrument") or {}
    out["instrument"] = {
        "manufacturer": normalize_text(instr.get("manufacturer")),
        "model": normalize_text(instr.get("model")),
    }

    chip = sd.get("sensor_chip") or {}
    out["sensor_chip"] = {
        "type": normalize_text(chip.get("type")),
        "manufacturer": normalize_text(chip.get("manufacturer")),
    }

    imm = sd.get("immobilization") or {}
    out["immobilization"] = {
        "ligand_name": normalize_text(imm.get("ligand_name")),
        "strategy": normalize_text(imm.get("strategy")),
        "density_ru": normalize_density_ru(imm.get("density_ru")),
        "concentration_for_immobilization": normalize_concentration_for_immobilization(
            imm.get("concentration_for_immobilization")
        ),
    }

    ana = sd.get("analyte") or {}
    out["analyte"] = {
        "description": normalize_text(ana.get("description")),
        "concentration_range": normalize_concentration_range(ana.get("concentration_range")),
    }

    ac = sd.get("assay_conditions") or {}
    out["assay_conditions"] = {
        "running_buffer_composition": normalize_text(ac.get("running_buffer_composition")),
        "pH": normalize_ph(ac.get("pH")),
        "assay_type": normalize_text(ac.get("assay_type")),
        "assay_flow_rate": normalize_flow_rate(ac.get("assay_flow_rate")),
        "temperature_c": normalize_temperature_c(ac.get("temperature_c")),
        "association_time_s": normalize_time_seconds(ac.get("association_time_s")),
        "dissociation_time_s": normalize_time_seconds(ac.get("dissociation_time_s")),
        "regeneration_solution": normalize_text(ac.get("regeneration_solution")),
    }

    da = sd.get("data_analysis") or {}
    out["data_analysis"] = {
        "reference_description": normalize_text(da.get("reference_description")),
        "subtraction_method": normalize_text(da.get("subtraction_method")),
        "fitting_model": normalize_text(da.get("fitting_model")),
        "software": normalize_text(da.get("software")),
    }

    return out


# --- optional schema validation ---------------------------------------------


def try_validate(record_for_schema, schema):
    try:
        import jsonschema  # type: ignore
    except Exception:
        return None
    try:
        jsonschema.validate(record_for_schema, schema)
        return True, None
    except jsonschema.ValidationError as e:
        return False, str(e)


# --- driver -----------------------------------------------------------------


def process_file(
    in_path: Path,
    out_path: Path,
    schema: dict,
    validator_issues: list,
):
    with in_path.open() as f:
        data = json.load(f)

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
        description="Standardize SPR extraction JSON files."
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
        help=f"SPR JSON Schema path (default: {DEFAULT_SCHEMA_PATH})",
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
        raise FileNotFoundError(f"SPR schema not found: {schema_path}")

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
