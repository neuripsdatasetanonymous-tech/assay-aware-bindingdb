"""Standardize FPA extraction JSON files to conform to fpa_schema.json.

Normalizations applied to each record's `structured_description`:
- Replace Unicode micro signs (µ U+00B5, μ U+03BC) with ASCII 'u' everywhere in strings.
- biological_preparation.protein_concentration  -> number in nM or null.
    * molar units: uM*1000, mM*1e6, pM/1000, fM/1e6
    * mass or amount units (mg/mL, ug/mL, pmol, ...) -> null
    * ranges / multi-values / free text ("Not specified") -> null
- fluorescent_tracer.concentration_used          -> number in nM or null (same rules).
- fluorescent_tracer.kd_value                    -> {value: number|null (nM), source: str}
    * Consumes and drops a top-level `unit` field if present (raw data shape).
- fluorescent_tracer.excitation_wavelength_nm / emission_wavelength_nm -> number or null.
- assay_conditions.incubation_time (raw shape {value, unit}) -> number or string in minutes.
    * h -> min*60; s -> min/60; ranges preserved as numeric strings.
- assay_conditions.total_assay_volume            -> number in uL or null (mL*1000).
- assay_conditions.ph                            -> number.
- assay_conditions.incubation_temperature        -> string.
    * "25 °C" -> "25"; K -> Celsius; "room temperature"/"RT"/"rt"/"ambient" preserved.
- test_compound.concentration_range              -> string with ASCII-u only.
- detection.assay_window.{bound_signal,free_signal,delta}: kept permissive (str|num|null).
- All other string fields: strip + ASCII-u only.

Usage:
    python fpa_standardize.py
    python fpa_standardize.py \
        --input_dir /path/to/extraction_results \
        --output_dir /path/to/standardized_results \
        --schema_path /path/to/fpa_schema.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
QWEN_DIR = SCRIPT_DIR.parent
REPO_ROOT = QWEN_DIR.parent

DEFAULT_INPUT_DIR = QWEN_DIR / "fpa_extraction_results_two_step_bindingdb"
DEFAULT_OUTPUT_DIR = (
    QWEN_DIR / "fpa_extraction_results_two_step_bindingdb_standardized"
)
DEFAULT_SCHEMA_PATH = REPO_ROOT / "schema" / "fpa_schema.json"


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


# --- unit tables ------------------------------------------------------------

CONC_FACTORS_TO_NM = {
    "m": 1_000_000_000.0,  # M -> nM
    "mm": 1_000_000.0,
    "um": 1000.0,
    "nm": 1.0,
    "pm": 0.001,
    "fm": 0.000001,
}

CONC_FACTORS_TO_UM = {
    "m": 1_000_000.0,
    "mm": 1000.0,
    "um": 1.0,
    "nm": 0.001,
    "pm": 0.000001,
}

VOL_FACTORS_TO_UL = {
    "l": 1_000_000.0,
    "ml": 1000.0,
    "ul": 1.0,
}

TIME_FACTORS_TO_MIN = {
    "h": 60.0,
    "hr": 60.0,
    "hour": 60.0,
    "hours": 60.0,
    "min": 1.0,
    "mins": 1.0,
    "minute": 1.0,
    "minutes": 1.0,
    "s": 1.0 / 60.0,
    "sec": 1.0 / 60.0,
    "secs": 1.0 / 60.0,
    "second": 1.0 / 60.0,
    "seconds": 1.0 / 60.0,
    "ms": 1.0 / 60000.0,
}

# Mass or amount units that force null when the schema asks for molar concentration.
MASS_OR_AMOUNT_RE = re.compile(
    r"(?:"
    r"\b(?:p?g|ng|ug|mg|kg|g)\s*/\s*(?:u?l|m?l|kg)\b"  # mass per volume (e.g. ug/mL)
    r"|\b(?:f|p|n|u|m)?mol(?!ar)\b"                     # pmol / nmol / umol (amount, not concentration)
    r"|\b(?:f|p|n|u|m)?moles?\b"
    r")",
    re.IGNORECASE,
)

NUMBER_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
RANGE_RE = re.compile(
    r"^\s*~?\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*[-–]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\b"
)
MULTIVALUE_HINT = re.compile(r"\bor\b|,|;", re.IGNORECASE)


def _fmt(num):
    if num is None:
        return None
    if abs(num - round(num)) < 1e-9:
        return str(int(round(num)))
    s = f"{num:.6f}".rstrip("0").rstrip(".")
    return s if s else "0"


def _find_unit(value_str, factor_table):
    s = ascii_u(value_str).lower()
    for key in sorted(factor_table.keys(), key=len, reverse=True):
        pattern = r"(?<![a-z])" + re.escape(key) + r"(?![a-z])"
        if re.search(pattern, s):
            return key, factor_table[key]
    return None, None


# --- concentration helpers --------------------------------------------------


def _concentration_to_number(value, factor_table):
    """Convert a concentration string to a number in target units, else None.

    Returns None for: None, free text without a number, mass/amount units, ranges,
    multi-values ("A or B"), unrecognized units.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    s = ascii_u(value).strip()
    if not s:
        return None
    if MASS_OR_AMOUNT_RE.search(s):
        return None
    if RANGE_RE.match(s):
        return None
    if MULTIVALUE_HINT.search(s):
        return None
    _, factor = _find_unit(s, factor_table)
    if factor is None:
        return None
    m = NUMBER_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0)) * factor
    except ValueError:
        return None


def normalize_concentration_nm(value):
    return _concentration_to_number(value, CONC_FACTORS_TO_NM)


# --- volume / time / wavelength helpers ------------------------------------


def normalize_volume_ul(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    s = ascii_u(value).strip()
    if not s:
        return None
    if MASS_OR_AMOUNT_RE.search(s):
        return None
    if RANGE_RE.match(s):
        return None
    _, factor = _find_unit(s, VOL_FACTORS_TO_UL)
    if factor is None:
        # No unit recognized - if the string is purely numeric we assume uL; else None.
        if NUMBER_RE.fullmatch(s):
            return float(s)
        return None
    m = NUMBER_RE.search(s)
    if not m:
        return None
    try:
        return float(m.group(0)) * factor
    except ValueError:
        return None


def normalize_incubation_time(value):
    """Input seen as {value, unit} object. Output: number (min) or string (range/qualitative).

    Examples:
        {value: 15, unit: 'min'}     -> 15
        {value: 4, unit: 'h'}        -> 240
        {value: '15-45', unit: 'min'} -> '15-45'
        {value: '30-60', unit: 'min'} -> '30-60'
        {value: None, unit: None}     -> None
        'overnight'                   -> 'overnight'
    """
    if value is None:
        return None

    # Handle the {value, unit} shape common in the extractions.
    if isinstance(value, dict):
        v = value.get("value")
        u = value.get("unit")
        factor = 1.0
        if isinstance(u, str) and u.strip():
            _, f = _find_unit(ascii_u(u), TIME_FACTORS_TO_MIN)
            if f is not None:
                factor = f
        if v is None:
            return None
        if isinstance(v, (int, float)):
            scaled = float(v) * factor
            # emit int when clean
            if abs(scaled - round(scaled)) < 1e-9:
                return int(round(scaled))
            return scaled
        if isinstance(v, str):
            s = ascii_u(v).strip()
            if not s:
                return None
            pair = RANGE_RE.match(s)
            if pair:
                a = float(pair.group(1)) * factor
                b = float(pair.group(2)) * factor
                return f"{_fmt(a)}-{_fmt(b)}"
            m = NUMBER_RE.search(s)
            if m:
                scaled = float(m.group(0)) * factor
                if abs(scaled - round(scaled)) < 1e-9:
                    return int(round(scaled))
                return scaled
            # qualitative like "overnight"
            return s
        return None

    # Bare forms
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        s = ascii_u(value).strip()
        if not s:
            return None
        _, factor = _find_unit(s, TIME_FACTORS_TO_MIN)
        if factor is None:
            factor = 1.0
        pair = RANGE_RE.match(s)
        if pair:
            a = float(pair.group(1)) * factor
            b = float(pair.group(2)) * factor
            return f"{_fmt(a)}-{_fmt(b)}"
        m = NUMBER_RE.search(s)
        if m:
            scaled = float(m.group(0)) * factor
            if abs(scaled - round(scaled)) < 1e-9:
                return int(round(scaled))
            return scaled
        return s
    return None


def normalize_wavelength_nm(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        s = ascii_u(value).strip()
        m = NUMBER_RE.search(s)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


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


def normalize_temperature(value):
    """Schema says string. Strip °C; convert K->°C; preserve 'room temperature'/RT/etc."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _fmt(float(value))
    if not isinstance(value, str):
        return str(value)
    s = ascii_u(value).strip()
    if not s:
        return None
    # Convert Kelvin to Celsius when the value is purely "<num> K".
    k_match = re.fullmatch(r"\s*([-+]?\d*\.?\d+)\s*K\s*", s)
    if k_match:
        try:
            return _fmt(float(k_match.group(1)) - 273.15)
        except ValueError:
            return s
    # "25 °C" or "25 C" -> "25"
    c_stripped = re.sub(r"\s*°?\s*[cCfF]\s*$", "", s).strip()
    if NUMBER_RE.fullmatch(c_stripped):
        try:
            return _fmt(float(c_stripped))
        except ValueError:
            pass
    return s


def normalize_text(value):
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    return ascii_u(value).strip() or None


def normalize_concentration_range_str(value):
    """Schema: string. Just ASCII-u + strip."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return ascii_u(value).strip() or None
    return str(value)


def normalize_assay_window_value(value):
    """Schema allows string | number | null. ASCII-u if string."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return ascii_u(value).strip() or None
    return value


# --- sub-object helpers -----------------------------------------------------


def normalize_kd_value(kd):
    """Input may include an extra `unit` field; convert value to nM and drop `unit`."""
    if not isinstance(kd, dict):
        return {"value": None, "source": "Not specified"}

    unit = kd.get("unit")
    value = kd.get("value")
    source = normalize_text(kd.get("source")) or "Not specified"

    # Determine conversion factor: prefer the explicit `unit` field, else parse from value string.
    factor = 1.0
    unit_known = False
    if isinstance(unit, str) and unit.strip():
        _, f = _find_unit(ascii_u(unit), CONC_FACTORS_TO_NM)
        if f is not None:
            factor = f
            unit_known = True

    num = None
    if value is None:
        num = None
    elif isinstance(value, (int, float)):
        num = float(value) * factor
    elif isinstance(value, str):
        s = ascii_u(value).strip()
        if not s or MASS_OR_AMOUNT_RE.search(s):
            num = None
        elif RANGE_RE.match(s) or MULTIVALUE_HINT.search(s):
            num = None
        else:
            # If value itself carries a unit, prefer that over the separate `unit` field.
            _, f2 = _find_unit(s, CONC_FACTORS_TO_NM)
            local_factor = f2 if f2 is not None else (factor if unit_known else None)
            if local_factor is None:
                num = None
            else:
                m = NUMBER_RE.search(s)
                if m:
                    try:
                        num = float(m.group(0)) * local_factor
                    except ValueError:
                        num = None
    return {"value": num, "source": source}


def normalize_reported_value(obj, required_field="reported"):
    """For {reported, value} objects. Preserve structure; light cleaning only."""
    if not isinstance(obj, dict):
        return obj
    out = dict(obj)
    if required_field in out and isinstance(out[required_field], str):
        out[required_field] = ascii_u(out[required_field]).strip() or None
    v = out.get("value")
    if isinstance(v, str):
        s = ascii_u(v).strip()
        m = NUMBER_RE.search(s)
        if m:
            try:
                out["value"] = float(m.group(0))
            except ValueError:
                out["value"] = None
        else:
            out["value"] = None
    return out


# --- full standardization ---------------------------------------------------


def standardize_structured_description(sd):
    if not isinstance(sd, dict):
        return sd

    out = {}

    bp = sd.get("biological_preparation") or {}
    out["biological_preparation"] = {
        "source_type": normalize_text(bp.get("source_type")),
        "tissue_or_cell_line": normalize_text(bp.get("tissue_or_cell_line")),
        "species": normalize_text(bp.get("species")),
        "target_protein": normalize_text(bp.get("target_protein")),
        "protein_concentration": normalize_concentration_nm(bp.get("protein_concentration")),
        "protein_purity_method": normalize_text(bp.get("protein_purity_method")),
    }

    ft = sd.get("fluorescent_tracer") or {}
    out["fluorescent_tracer"] = {
        "name": normalize_text(ft.get("name")),
        "tracer_type": normalize_text(ft.get("tracer_type")),
        "fluorophore": normalize_text(ft.get("fluorophore")),
        "excitation_wavelength_nm": normalize_wavelength_nm(ft.get("excitation_wavelength_nm")),
        "emission_wavelength_nm": normalize_wavelength_nm(ft.get("emission_wavelength_nm")),
        "concentration_used": normalize_concentration_nm(ft.get("concentration_used")),
        "kd_value": normalize_kd_value(ft.get("kd_value")),
    }

    tc = sd.get("test_compound") or {}
    out["test_compound"] = {
        "description": normalize_text(tc.get("description")),
        "concentration_range": normalize_concentration_range_str(tc.get("concentration_range")),
        "vehicle_solvent": normalize_text(tc.get("vehicle_solvent")),
        "dmso_tolerance_tested": normalize_text(tc.get("dmso_tolerance_tested")),
    }

    acl = sd.get("assay_controls") or {}
    out["assay_controls"] = {
        "high_signal_control": normalize_text(acl.get("high_signal_control")),
        "low_signal_control": normalize_text(acl.get("low_signal_control")),
        "positive_control_compound": normalize_text(acl.get("positive_control_compound")),
        "positive_control_expected_value": normalize_text(acl.get("positive_control_expected_value")),
        "z_prime_reported": normalize_reported_value(acl.get("z_prime_reported")),
    }

    ac = sd.get("assay_conditions") or {}
    out["assay_conditions"] = {
        "assay_format": normalize_text(ac.get("assay_format")),
        "plate_type": normalize_text(ac.get("plate_type")),
        "buffer_composition": normalize_text(ac.get("buffer_composition")),
        "ph": normalize_ph(ac.get("ph")),
        "detergent_used": normalize_text(ac.get("detergent_used")),
        "incubation_temperature": normalize_temperature(ac.get("incubation_temperature")),
        "incubation_time": normalize_incubation_time(ac.get("incubation_time")),
        "equilibrium_confirmed": normalize_text(ac.get("equilibrium_confirmed")),
        "total_assay_volume": normalize_volume_ul(ac.get("total_assay_volume")),
        "order_of_addition": normalize_text(ac.get("order_of_addition")),
    }

    det = sd.get("detection") or {}
    aw = det.get("assay_window") or {}
    out["detection"] = {
        "readout_mode": normalize_text(det.get("readout_mode")),
        "readout_unit": normalize_text(det.get("readout_unit")),
        "instrument": normalize_text(det.get("instrument")),
        "g_factor_correction": normalize_text(det.get("g_factor_correction")),
        "assay_window": {
            "bound_signal": normalize_assay_window_value(aw.get("bound_signal")),
            "free_signal": normalize_assay_window_value(aw.get("free_signal")),
            "delta": normalize_assay_window_value(aw.get("delta")),
        },
    }

    da = sd.get("data_analysis") or {}
    reps = da.get("replicates") or {}
    out["data_analysis"] = {
        "endpoint_reported": normalize_text(da.get("endpoint_reported")),
        "ic50_to_ki_conversion": normalize_text(da.get("ic50_to_ki_conversion")),
        "fitting_model": normalize_text(da.get("fitting_model")),
        "hill_slope_reported": normalize_reported_value(da.get("hill_slope_reported")),
        "data_normalization": normalize_text(da.get("data_normalization")),
        "software": normalize_text(da.get("software")),
        "replicates": {
            "technical_replicates": normalize_text(reps.get("technical_replicates")),
            "independent_experiments": (
                reps.get("independent_experiments")
                if isinstance(reps.get("independent_experiments"), (int, float))
                else normalize_text(reps.get("independent_experiments"))
            ),
        },
    }

    art = sd.get("artifact_controls") or {}
    out["artifact_controls"] = {
        "compound_fluorescence_interference": normalize_text(art.get("compound_fluorescence_interference")),
        "compound_aggregation_check": normalize_text(art.get("compound_aggregation_check")),
        "inner_filter_effect": normalize_text(art.get("inner_filter_effect")),
        "orthogonal_assay_confirmation": normalize_text(art.get("orthogonal_assay_confirmation")),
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
        description="Standardize FPA extraction JSON files."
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
        help=f"FPA JSON Schema path (default: {DEFAULT_SCHEMA_PATH})",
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
        raise FileNotFoundError(f"FPA schema not found: {schema_path}")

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
