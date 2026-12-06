"""Measure candidate rhythms from saved neural spikes without claiming locomotion."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from malecns_sim.analysis.neural_locomotion_experiment import MAPPED_MOTOR_PROFILE, mapped_motor_ids
from malecns_sim.bridge.store import stage_output
from malecns_sim.cns.graph.store import file_hashes, write_json


def bh_q_values(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q values for finite permutation p values."""
    p_values = np.asarray(p_values, dtype=float)
    if (
        p_values.ndim != 1
        or not np.isfinite(p_values).all()
        or np.any((p_values < 0) | (p_values > 1))
    ):
        raise ValueError("BH correction requires finite one-dimensional p values in [0, 1]")
    if not len(p_values):
        return p_values.copy()
    order = np.argsort(p_values, kind="stable")
    ranks = np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate((p_values[order] * len(order) / ranks)[::-1])[::-1]
    result = np.empty_like(adjusted)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def rhythm_metrics(counts: np.ndarray, bin_ms: float, *, seed: int = 917) -> dict:
    """A conservative, documented spectral/permutation diagnostic for one population."""
    counts = np.asarray(counts, dtype=float)
    if (
        counts.ndim != 1
        or len(counts) < 20
        or not np.isfinite(bin_ms)
        or bin_ms <= 0
        or not np.isfinite(counts).all()
        or (counts < 0).any()
    ):
        raise ValueError("Rhythm analysis needs at least 20 finite bins")
    total = int(counts.sum())
    if total < 20 or np.var(counts) == 0:
        return {
            "classification": "insufficient_activity",
            "dominant_hz": None,
            "autocorrelation_at_period": None,
            "spectral_peak_fraction": None,
            "permutation_p": None,
            "spikes": total,
        }
    step_s = bin_ms / 1000
    frequencies = np.fft.rfftfreq(len(counts), d=step_s)
    band = (frequencies >= 2) & (frequencies <= 40)
    centered = counts - counts.mean()
    window = np.hanning(len(counts))

    def peak_power(x):
        power = np.abs(np.fft.rfft((x - x.mean()) * window)) ** 2
        if not np.any(band) or power[band].sum() == 0:
            return 0.0, None
        # Impulse trains have equally strong harmonics; report the lowest qualifying peak.
        peak = int(np.flatnonzero(band & (power >= 0.95 * power[band].max()))[0])
        return float(power[peak] / power[band].sum()), peak

    fraction, peak = peak_power(counts)
    if peak is None:
        return {
            "classification": "no_resolvable_band",
            "dominant_hz": None,
            "autocorrelation_at_period": None,
            "spectral_peak_fraction": None,
            "permutation_p": None,
            "spikes": total,
        }
    frequency = float(frequencies[peak])
    lag = round(1 / frequency / step_s)
    acf = (
        float(np.dot(centered[:-lag], centered[lag:]) / np.dot(centered, centered))
        if lag < len(counts)
        else 0.0
    )
    rng = np.random.default_rng(seed)
    shuffled = np.array([peak_power(rng.permutation(counts))[0] for _ in range(999)])
    p_value = float((1 + np.count_nonzero(shuffled >= fraction)) / 1000)
    cycles = frequency * len(counts) * step_s
    classification = (
        "rhythmicity_candidate"
        if cycles >= 4 and p_value <= 0.05 and acf >= 0.2
        else "active_without_qualified_rhythm"
    )
    return {
        "classification": classification,
        "dominant_hz": frequency,
        "autocorrelation_at_period": acf,
        "spectral_peak_fraction": fraction,
        "permutation_p": p_value,
        "spikes": total,
    }


def analyze(run: Path, audit: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    experiment = json.loads((run / "report.json").read_text(encoding="utf-8"))
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    audit_provenance = (audit / "provenance.json").read_bytes()
    if hashlib.sha256(audit_provenance).hexdigest() != provenance["audit_provenance_sha256"]:
        raise ValueError("Rhythm run and audit hashes differ")
    if file_hashes(MAPPED_MOTOR_PROFILE)["sha256"] != provenance["mapped_motor_profile_sha256"]:
        raise ValueError("Reviewed motor observation profile hash differs")
    spikes = pd.read_parquet(run / "observed_spikes.parquet")
    catalog = pd.read_parquet(audit / "observed_neurons.parquet")
    onset, offset = experiment["drive_window_ms"]
    activity_times = pd.read_parquet(run / "population_activity.parquet").t_start_ms
    bin_ms = float(activity_times.iloc[1] - activity_times.iloc[0])
    bins = np.arange(onset, offset + bin_ms, bin_ms)
    if len(bins) < 21 or not np.isclose(bins[-1], offset):
        raise ValueError("Drive window too short or not aligned to analysis bins")
    annotated = spikes.merge(
        catalog[["node_index", "subclass"]], on="node_index", validate="many_to_one"
    )
    populations = {
        group: catalog.loc[catalog.group == group, "node_index"].to_numpy()
        for group in sorted(catalog.group.unique())
    }
    for subclass in ("fl", "ml", "hl"):
        for side in ("L", "R"):
            population = catalog[
                (catalog.group == "leg_motor_observation")
                & (catalog.subclass == subclass)
                & (catalog.side == side)
            ]
            populations[f"leg_motor_{subclass}_{side}"] = population.node_index.to_numpy()
    populations["mapped_tibia_motor"] = catalog.loc[
        catalog.body_id.isin(mapped_motor_ids(MAPPED_MOTOR_PROFILE)), "node_index"
    ].to_numpy()
    motor_profile = yaml.safe_load(MAPPED_MOTOR_PROFILE.read_text(encoding="utf-8"))
    for channel in motor_profile["channels"]:
        for group in ("flexor", "extensor"):
            body_ids = channel["male_cns"][group]["body_ids"]
            members = catalog.loc[catalog.body_id.isin(body_ids), "node_index"].to_numpy()
            if len(members) != len(body_ids):
                raise ValueError(f"Incomplete reviewed motor group: {channel['name']}/{group}")
            populations[f"mapped_{channel['name']}_{group}"] = members
    rows = []
    spectra = []
    autocorrelations = []
    traces = {}
    for name, members in populations.items():
        selected = annotated[annotated.node_index.isin(members)]
        during = selected[(selected.t_ms >= onset) & (selected.t_ms < offset)]
        counts, _ = np.histogram(during.t_ms, bins=bins)
        traces[name] = counts
        window = np.hanning(len(counts))
        frequency_hz = np.fft.rfftfreq(len(counts), d=bin_ms / 1000)
        power = np.abs(np.fft.rfft((counts - counts.mean()) * window)) ** 2
        psd = power / ((1000 / bin_ms) * np.sum(window**2))
        if len(psd) > 2:
            psd[1:-1] *= 2
        spectra.extend(
            {"population": name, "frequency_hz": float(f), "psd_spike_count2_per_hz": float(p)}
            for f, p in zip(frequency_hz, psd, strict=True)
            if 2 <= f <= 40
        )
        centered = counts - counts.mean()
        denominator = float(np.dot(centered, centered))
        autocorrelations.extend(
            {
                "population": name,
                "lag_ms": float(lag * bin_ms),
                "normalized_autocorrelation": (
                    float(np.dot(centered[:-lag], centered[lag:]) / denominator)
                    if denominator > 0
                    else None
                ),
            }
            for lag in range(1, min(len(counts), round(500 / bin_ms) + 1))
        )
        metrics = rhythm_metrics(counts, bin_ms)
        metrics.update(
            {
                "population": name,
                "observed_cells": len(members),
                "active_cells": int(during.node_index.nunique()),
                "rate_hz_per_neuron": float(len(during) / len(members) / ((offset - onset) / 1000))
                if len(members)
                else 0.0,
                "activation_latency_ms": float(during.t_ms.min() - onset) if len(during) else None,
                "post_stimulus_spikes": int((selected.t_ms >= offset).sum()),
            }
        )
        rows.append(metrics)
    result = pd.DataFrame(rows)
    tested = result.permutation_p.notna()
    result["permutation_q_bh"] = np.nan
    if tested.any():
        result.loc[tested, "permutation_q_bh"] = bh_q_values(
            result.loc[tested, "permutation_p"].to_numpy()
        )
    exploratory = (result.classification == "rhythmicity_candidate") & (
        result.permutation_q_bh > 0.05
    )
    result.loc[exploratory, "classification"] = "exploratory_rhythm_hit"
    metric_by_population = result.set_index("population")

    def phase_pair(left: str, right: str) -> dict:
        left_metrics, right_metrics = (
            metric_by_population.loc[left],
            metric_by_population.loc[right],
        )
        phase = None
        frequency = None
        if (
            left_metrics.classification == "rhythmicity_candidate"
            and right_metrics.classification == "rhythmicity_candidate"
            and np.isclose(left_metrics.dominant_hz, right_metrics.dominant_hz)
        ):
            frequency = float(left_metrics.dominant_hz)
            fft_index = int(round(frequency * len(bins[:-1]) * bin_ms / 1000))
            window = np.hanning(len(bins) - 1)
            left_fft = np.fft.rfft((traces[left] - traces[left].mean()) * window)
            right_fft = np.fft.rfft((traces[right] - traces[right].mean()) * window)
            phase = float(np.angle(right_fft[fft_index] / left_fft[fft_index]))
        return {
            "first_population": left,
            "second_population": right,
            "frequency_hz": frequency,
            "second_minus_first_phase_rad": phase,
            "status": "estimated" if phase is not None else "not_estimated",
        }

    phase_rows = [
        phase_pair(f"leg_motor_{subclass}_L", f"leg_motor_{subclass}_R")
        for subclass in ("fl", "ml", "hl")
    ]
    antagonist_rows = [
        phase_pair(f"mapped_{channel['name']}_flexor", f"mapped_{channel['name']}_extensor")
        for channel in motor_profile["channels"]
    ]
    with stage_output(output) as stage:
        result.to_parquet(stage / "rhythm_metrics.parquet", index=False)
        pd.DataFrame(spectra).to_parquet(stage / "population_psd.parquet", index=False)
        pd.DataFrame(autocorrelations).to_parquet(
            stage / "population_autocorrelation.parquet", index=False
        )
        pd.DataFrame(phase_rows).to_parquet(stage / "interleg_phase.parquet", index=False)
        pd.DataFrame(antagonist_rows).to_parquet(stage / "antagonist_phase.parquet", index=False)
        summary = {
            "condition": experiment["condition"],
            "seed": experiment["seed"],
            "drive_window_ms": [onset, offset],
            "candidate_populations": result.loc[
                result.classification == "rhythmicity_candidate", "population"
            ].tolist(),
            "leg_motor_spikes": experiment["leg_motor_spikes"],
            "mapped_tibia_motor_spikes": experiment["mapped_tibia_motor_spikes"],
            "classification_policy": (
                "20+ spikes, 4+ spectral cycles, 2-40 Hz, permutation p<=0.05, "
                "BH q<=0.05 across tested populations, normalized period ACF>=0.2; "
                "engineering diagnostic, not biological proof"
            ),
        }
        write_json(stage / "report.json", summary)
        write_json(
            stage / "provenance.json",
            {
                "source_experiment_sha256": hashlib.sha256(
                    (run / "report.json").read_bytes()
                ).hexdigest(),
                "source_audit_sha256": provenance["audit_provenance_sha256"],
                "mapped_motor_profile_sha256": provenance["mapped_motor_profile_sha256"],
            },
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--audit", type=Path, default=Path("outputs/analysis/neural_locomotion_audit_20261205")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.audit, args.output), indent=2))


if __name__ == "__main__":
    main()
