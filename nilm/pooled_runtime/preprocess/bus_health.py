"""Audit measured bus sources without consulting branch targets."""
import numpy as np


def audit_bus_sources(bus, mode="audit"):
    """Optionally recover a dead ptotal from measured phases, never the reverse.

    Recovery requires all three phases finite on >=95% of rows and positive
    phase-sum P95. Units/mapping must be confirmed by the operator beforehand.
    audit: preserve inputs; phase_sum_if_total_invalid: explicit recovery;
    strict: reject an unavailable selected source. No per-row hole filling.
    """
    if mode not in {"audit", "strict", "phase_sum_if_total_invalid"}:
        raise ValueError("unknown pooled bus_source_policy")
    out = bus.copy()
    def details(series):
        x = np.asarray(series, dtype=float)
        good = np.isfinite(x)
        return {"finite_fraction": float(good.mean()) if len(x) else 0.,
                "p95": float(np.quantile(x[good], .95)) if good.any() else None,
                "p05": float(np.quantile(x[good], .05)) if good.any() else None,
                "negative_fraction": float(np.mean(x[good] < 0)) if good.any() else None}
    phase = bus[["pa", "pb", "pc"]].sum(axis=1, min_count=3)
    selected = bus["ptotal"] if "ptotal" in bus else phase
    current, alternative = details(selected), details(phase)
    valid = lambda d: d["finite_fraction"] >= .95 and d["p95"] is not None and d["p95"] > 1e-9
    report = {"policy": mode, "selected_source": "ptotal" if "ptotal" in bus else "phase_sum",
              "selected_before": current, "phase_sum": alternative, "recovered": False}
    if not valid(current) and valid(alternative) and mode == "phase_sum_if_total_invalid":
        out["ptotal"] = phase
        report.update(recovered=True, selected_source="measured_phase_sum")
    report["available"] = bool(valid(alternative) if report["recovered"] else valid(current))
    if mode == "strict" and not report["available"]:
        raise ValueError("bus active power unavailable; verify field mapping, units and PT/CT")
    return out, report


def apply_active_power_polarity(bus, polarity=1.):
    """Explicit wiring convention only; never infer polarity from target labels."""
    polarity = float(polarity)
    if polarity not in (-1., 1.):
        raise ValueError('bus_active_power_polarity must be +1 or -1 after wiring confirmation')
    out = bus.copy()
    for col in ('pa', 'pb', 'pc', 'ptotal'):
        if col in out:
            out[col] = out[col] * polarity
    return out
