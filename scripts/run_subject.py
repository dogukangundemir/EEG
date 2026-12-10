"""Run the full EEG preprocessing, QA figure generation, and SPN analysis for one subject.

Usage:
    python -m scripts.run_subject --subject 001 --out results/sub-001
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np

from src.io import get_events, load_raw
from src.preprocessing import (
    ICLABEL_EXCLUDE_CLASSES,
    N1_WINDOW,
    POSTERIOR_PLOT_CHANNELS,
    ROI_CHANNELS,
    SPN_WINDOW,
    AutoRejectResult,
    ICAResult,
    apply_average_reference,
    compute_evokeds,
    compute_roi_metrics,
    create_epochs,
    detect_bad_channels,
    filter_raw,
    interpolate_bad_channels,
    resample_raw_and_events,
    run_autoreject,
    run_ica_cleaning,
    validate_roi_channels,
)

DPI = 150


def _subject_label(subject: str) -> str:
    """Normalize a subject identifier to 'sub-<id>' for filenames."""
    return subject if subject.startswith("sub-") else f"sub-{subject}"


def _save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a matplotlib figure at 150 DPI and close it."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_raw_vs_clean(
    raw_initial: mne.io.BaseRaw,
    raw_clean: mne.io.BaseRaw,
    subject: str,
    out_path: Path,
) -> None:
    """Plot the same 10 s of 8 posterior channels before and after cleaning on one scale."""
    channels = validate_roi_channels(raw_initial, POSTERIOR_PLOT_CHANNELS)
    validate_roi_channels(raw_clean, POSTERIOR_PLOT_CHANNELS)

    raw_disp = (
        raw_initial.copy()
        .pick(channels)
        .filter(
            l_freq=0.1,
            h_freq=None,
            method="fir",
            phase="zero",
            fir_window="hamming",
            fir_design="firwin",
            verbose=False,
        )
    )
    clean_disp = raw_clean.copy().pick(channels)

    max_time = min(float(raw_disp.times[-1]), float(clean_disp.times[-1]))
    t_start = 10.0 if max_time >= 20.0 else 0.0
    t_end = min(t_start + 10.0, max_time)

    raw_seg = raw_disp.crop(tmin=t_start, tmax=t_end)
    clean_seg = clean_disp.crop(tmin=t_start, tmax=t_end)

    raw_uv = raw_seg.get_data() * 1e6
    clean_uv = clean_seg.get_data() * 1e6
    raw_times = raw_seg.times
    clean_times = clean_seg.times

    combined_abs = np.concatenate([np.abs(raw_uv).ravel(), np.abs(clean_uv).ravel()])
    robust_amp = float(np.percentile(combined_abs, 99.0))
    spacing = max(50.0, math.ceil((robust_amp * 2.2) / 10.0) * 10.0)

    n_ch = len(channels)
    offsets = np.arange(n_ch - 1, -1, -1, dtype=float) * spacing
    ylim = (-0.75 * spacing, (n_ch - 1 + 0.75) * spacing)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for idx, ch in enumerate(channels):
        axes[0].plot(raw_times, raw_uv[idx] + offsets[idx], linewidth=0.7, color="tab:blue")
        axes[1].plot(clean_times, clean_uv[idx] + offsets[idx], linewidth=0.7, color="tab:green")

    for ax, panel_title in zip(
        axes,
        [
            f"Before cleaning (raw, display-only 0.1 Hz HP) — spacing = {spacing:.0f} uV",
            f"After full cleaning (filtered + avg ref + ICA) — spacing = {spacing:.0f} uV",
        ],
    ):
        ax.set_yticks(offsets)
        ax.set_yticklabels(channels)
        ax.set_ylim(ylim)
        ax.set_ylabel("Channel (same scale)")
        ax.set_title(panel_title)
        ax.grid(True, axis="x", alpha=0.3)

    axes[1].set_xlabel("Time (s)")
    fig.suptitle(
        f"Subject {subject}: Posterior channels ({t_start:.1f}-{t_end:.1f} s)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _save_figure(fig, out_path)


def plot_psd_before_after(
    raw_before_filter: mne.io.BaseRaw,
    raw_after_filter: mne.io.BaseRaw,
    subject: str,
    out_path: Path,
) -> None:
    """Plot 1-70 Hz EEG PSD before and after filtering with a 50 Hz marker."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    raw_before_filter.compute_psd(
        method="welch", fmin=1.0, fmax=70.0, picks="eeg", verbose=False
    ).plot(axes=axes[0], show=False)
    raw_after_filter.compute_psd(
        method="welch", fmin=1.0, fmax=70.0, picks="eeg", verbose=False
    ).plot(axes=axes[1], show=False)

    axes[0].set_title("Before filtering (EEG, 1-70 Hz)")
    axes[1].set_title("After filtering (0.1-30 Hz FIR, EEG, 1-70 Hz)")
    for ax in axes:
        ax.axvline(50.0, color="crimson", linestyle="--", linewidth=1.2, label="50 Hz")
        ax.legend(loc="upper right")

    fig.suptitle(f"Subject {subject}: EEG Power Spectral Density", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _save_figure(fig, out_path)


def plot_ica_components(
    ica_result: ICAResult,
    subject: str,
    out_path: Path,
) -> None:
    """Plot all ICA component topographies with ICLabel titles (red for excluded)."""
    n_comp = ica_result.n_components
    ncols = min(8, n_comp)
    nrows = math.ceil(n_comp / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.1, nrows * 2.2))
    axes_flat = np.atleast_1d(axes).ravel()
    axes_comp = list(axes_flat[:n_comp])

    ica_result.ica.plot_components(
        picks=list(range(n_comp)),
        axes=axes_comp,
        colorbar=False,
        show=False,
    )
    for ax in axes_flat[n_comp:]:
        ax.set_visible(False)

    excluded_set = set(ica_result.excluded_indices)
    for idx, ax in enumerate(axes_comp):
        label = ica_result.labels[idx]
        prob = ica_result.probabilities[idx]
        is_excluded = idx in excluded_set
        ax.set_title(
            f"IC{idx:02d}: {label}\n(p={prob:.2f})",
            fontsize=8,
            color="red" if is_excluded else "black",
            fontweight="bold" if is_excluded else "normal",
        )

    fig.suptitle(
        f"Subject {subject}: ICA Components (ICLabel; red = excluded)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _save_figure(fig, out_path)


def plot_ica_excluded_overlay(
    raw_pre_ica: mne.io.BaseRaw,
    ica_result: ICAResult,
    subject: str,
    out_path: Path,
) -> None:
    """Plot ICA overlay on pre-ICA EEG data showing effect of excluded components."""
    raw_pre_ica_eeg = raw_pre_ica.copy().pick("eeg")
    fig = ica_result.ica.plot_overlay(
        raw_pre_ica_eeg,
        exclude=ica_result.excluded_indices,
        picks="eeg",
        show=False,
    )
    fig.suptitle(
        f"Subject {subject}: ICA Overlay (excluded={ica_result.excluded_indices})",
        fontsize=11,
    )
    _save_figure(fig, out_path)


def plot_butterfly(
    evokeds: dict[str, mne.Evoked],
    subject: str,
    out_path: Path,
) -> None:
    """Plot EEG butterfly waveforms with GFP for reflection and random evokeds."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    evokeds["reflection"].plot(
        picks="eeg",
        spatial_colors=True,
        gfp=True,
        axes=axes[0],
        time_unit="ms",
        show=False,
    )
    evokeds["random"].plot(
        picks="eeg",
        spatial_colors=True,
        gfp=True,
        axes=axes[1],
        time_unit="ms",
        show=False,
    )

    ymin = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
    ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
    for ax in axes:
        ax.set_ylim(ymin, ymax)

    axes[0].set_title(
        f"Reflection (n={evokeds['reflection'].nave}) — EEG butterfly + GFP"
    )
    axes[1].set_title(
        f"Random (n={evokeds['random'].nave}) — EEG butterfly + GFP"
    )
    fig.suptitle(f"Subject {subject}: Condition Evokeds (EEG)", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    _save_figure(fig, out_path)


def plot_erp_po7po8(
    epochs_clean: mne.Epochs,
    subject: str,
    out_path: Path,
) -> None:
    """Plot PO7/PO8 mean +/- SEM ERPs for reflection, random, and difference wave."""
    picks = validate_roi_channels(epochs_clean, ROI_CHANNELS)
    times_ms = epochs_clean.times * 1000.0

    refl_trials = epochs_clean["reflection"].get_data(picks=picks).mean(axis=1) * 1e6
    rand_trials = epochs_clean["random"].get_data(picks=picks).mean(axis=1) * 1e6

    refl_mean = np.mean(refl_trials, axis=0)
    rand_mean = np.mean(rand_trials, axis=0)
    refl_sem = (
        np.std(refl_trials, axis=0, ddof=1) / np.sqrt(len(refl_trials))
        if len(refl_trials) > 1
        else np.zeros_like(refl_mean)
    )
    rand_sem = (
        np.std(rand_trials, axis=0, ddof=1) / np.sqrt(len(rand_trials))
        if len(rand_trials) > 1
        else np.zeros_like(rand_mean)
    )
    diff_mean = refl_mean - rand_mean
    diff_sem = np.sqrt(refl_sem**2 + rand_sem**2)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axvspan(
        N1_WINDOW[0] * 1000.0,
        N1_WINDOW[1] * 1000.0,
        color="tab:orange",
        alpha=0.15,
        label="N1 window (170-200 ms)",
    )
    ax.axvspan(
        SPN_WINDOW[0] * 1000.0,
        SPN_WINDOW[1] * 1000.0,
        color="tab:purple",
        alpha=0.12,
        label="SPN window (300-1000 ms)",
    )

    ax.plot(times_ms, refl_mean, color="tab:blue", linewidth=1.8, label="Reflection")
    ax.fill_between(
        times_ms, refl_mean - refl_sem, refl_mean + refl_sem, color="tab:blue", alpha=0.2
    )

    ax.plot(times_ms, rand_mean, color="tab:gray", linewidth=1.8, label="Random")
    ax.fill_between(
        times_ms, rand_mean - rand_sem, rand_mean + rand_sem, color="tab:gray", alpha=0.2
    )

    ax.plot(
        times_ms,
        diff_mean,
        color="crimson",
        linewidth=1.8,
        linestyle="--",
        label="Difference (Reflection - Random)",
    )
    ax.fill_between(
        times_ms, diff_mean - diff_sem, diff_mean + diff_sem, color="crimson", alpha=0.15
    )

    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.axvline(0.0, color="black", linewidth=0.8, linestyle=":", alpha=0.7)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (uV)")
    ax.set_title(
        f"Subject {subject}: Posterior ROI (PO7/PO8) ERP (mean +/- SEM across trials)"
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    _save_figure(fig, out_path)


def plot_topo_spn(
    evoked_diff: mne.Evoked,
    subject: str,
    out_path: Path,
) -> None:
    """Plot scalp topomap of the reflection - random difference averaged 300-1000 ms."""
    center_s = 0.5 * (SPN_WINDOW[0] + SPN_WINDOW[1])
    width_s = SPN_WINDOW[1] - SPN_WINDOW[0]
    fig = evoked_diff.plot_topomap(
        times=[center_s],
        average=width_s,
        ch_type="eeg",
        time_unit="ms",
        show=False,
    )
    fig.suptitle(
        f"Subject {subject}: SPN Difference Topography (Reflection - Random, 300-1000 ms)",
        fontsize=11,
    )
    _save_figure(fig, out_path)


def plot_autoreject_log(
    ar_result: AutoRejectResult,
    subject: str,
    out_path: Path,
) -> None:
    """Plot horizontal AutoReject epoch/channel rejection log."""
    fig = ar_result.reject_log.plot("horizontal", show=False)
    fig.suptitle(f"Subject {subject}: AutoReject Log", fontsize=11)
    _save_figure(fig, out_path)


def run_pipeline(subject: str, out_dir: Path) -> dict[str, Any]:
    """Execute steps 1-10 for one subject, save figures, cleaned epochs, and summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    subj_file_prefix = _subject_label(subject)

    params: dict[str, Any] = {
        "pyprep_random_state": 42,
        "filter_l_freq_hz": 0.1,
        "filter_h_freq_hz": 30.0,
        "filter_method": "fir",
        "filter_phase": "zero",
        "filter_fir_design": "firwin",
        "line_noise_freq_hz": 50.0,
        "line_noise_threshold_db": 3.0,
        "reference": "average_eeg",
        "resample_sfreq_hz": 256.0,
        "ica_hp_freq_hz": 1.0,
        "ica_method": "infomax_extended",
        "ica_n_components": 0.99,
        "ica_random_state": 97,
        "ica_decim": 3,
        "iclabel_exclude_classes": sorted(ICLABEL_EXCLUDE_CLASSES),
        "iclabel_prob_threshold": 0.8,
        "veog_bipolar": "EXG1 - EXG2",
        "epoch_tmin_s": -0.2,
        "epoch_tmax_s": 1.0,
        "baseline_s": [-0.2, 0.0],
        "autoreject_n_interpolate": [1, 4, 8, 16],
        "autoreject_cv": 5,
        "autoreject_random_state": 11,
        "roi_channels": list(ROI_CHANNELS),
        "spn_window_s": list(SPN_WINDOW),
        "n1_window_s": list(N1_WINDOW),
    }

    # Step 1: Load raw and events
    print(f"[Step 1] Loading subject {subject}...")
    raw = load_raw(subject)
    events, event_id = get_events(raw)
    validate_roi_channels(raw, ROI_CHANNELS)
    n_events = {
        cond: int(np.sum(events[:, 2] == code)) for cond, code in event_id.items()
    }
    print(
        f"[Step 1] Loaded raw ({len(raw.ch_names)} ch, {raw.info['sfreq']:.1f} Hz); "
        f"events={n_events}"
    )
    raw_initial = raw.copy()

    # Step 2: Detect and interpolate bad channels
    bad_channels = detect_bad_channels(raw, random_state=42)
    raw_interp = interpolate_bad_channels(raw, bad_channels)

    # Step 3: Line-noise check + 0.1-30 Hz FIR filtering
    raw_before_filter = raw_interp.copy()
    raw_filt, notch_info = filter_raw(
        raw_interp,
        l_freq=0.1,
        h_freq=30.0,
        line_freq=50.0,
        line_noise_threshold_db=3.0,
    )

    # Step 4: Average reference over EEG channels (after interpolation)
    raw_ref = apply_average_reference(raw_filt)

    # Step 5: Resample continuous data and events jointly to 256 Hz
    raw_res, events_res = resample_raw_and_events(raw_ref, events, target_sfreq=256.0)

    # Step 6: ICA + ICLabel + bipolar VEOG cross-check
    ica_result = run_ica_cleaning(
        raw_res,
        hp_freq=1.0,
        n_components=0.99,
        method="infomax",
        random_state=97,
        decim=3,
        prob_threshold=0.8,
        exclude_classes=ICLABEL_EXCLUDE_CLASSES,
        veog_anode="EXG1",
        veog_cathode="EXG2",
    )

    # Step 7: Epochs (-0.2 to 1.0 s, baseline -0.2 to 0 s, no rejection yet)
    epochs = create_epochs(
        ica_result.raw_clean,
        events=events_res,
        event_id=event_id,
        tmin=-0.2,
        tmax=1.0,
        baseline=(-0.2, 0.0),
    )

    # Step 8: Local AutoReject
    ar_result = run_autoreject(
        epochs,
        n_interpolate=(1, 4, 8, 16),
        cv=5,
        random_state=11,
    )

    # Step 9: Condition evokeds and difference wave
    evokeds, evoked_diff = compute_evokeds(
        ar_result.epochs_clean,
        conditions=("reflection", "random"),
    )

    # Step 10: PO7/PO8 SPN & N1 metrics + exploratory Welch t-test
    roi_metrics = compute_roi_metrics(
        ar_result.epochs_clean,
        evokeds,
        roi_channels=ROI_CHANNELS,
        spn_window=SPN_WINDOW,
        n1_window=N1_WINDOW,
        conditions=("reflection", "random"),
    )

    # Save cleaned epochs
    epochs_path = out_dir / f"{subj_file_prefix}_clean-epo.fif"
    ar_result.epochs_clean.save(epochs_path, overwrite=True, verbose=False)
    print(f"[Output] Saved cleaned epochs: {epochs_path.name}")

    # Generate and save all diagnostic & ERP figures
    print("[Output] Saving figures (dpi=150)...")
    plot_raw_vs_clean(raw_initial, ica_result.raw_clean, subject, out_dir / "raw_vs_clean.png")
    plot_psd_before_after(raw_before_filter, raw_filt, subject, out_dir / "psd_before_after.png")
    plot_ica_components(ica_result, subject, out_dir / "ica_components.png")
    plot_ica_excluded_overlay(raw_res, ica_result, subject, out_dir / "ica_excluded_overlay.png")
    plot_butterfly(evokeds, subject, out_dir / "butterfly.png")
    plot_erp_po7po8(ar_result.epochs_clean, subject, out_dir / "erp_po7po8.png")
    plot_topo_spn(evoked_diff, subject, out_dir / "topo_spn.png")
    plot_autoreject_log(ar_result, subject, out_dir / "autoreject.png")

    summary: dict[str, Any] = {
        "subject": subject,
        "n_events": n_events,
        "bad_channels": bad_channels,
        "notch": notch_info,
        "ica": {
            "n_components": ica_result.n_components,
            "excluded_components": ica_result.excluded_details,
            "eog_component_indices": ica_result.eog_indices,
            "eog_overlap_with_excluded": ica_result.eog_overlap_excluded,
            "eog_overlap_with_iclabel_eye_blink": ica_result.eog_overlap_eye_blink,
            "iclabel_note": (
                "ICLabel applied to 1-30 Hz average-referenced copy "
                "(deviating from ICLabel's nominal 1-100 Hz band)."
            ),
        },
        "epochs": {
            "kept": ar_result.counts_kept,
            "rejected": ar_result.counts_rejected,
        },
        "roi_po7_po8": {
            "channels": list(roi_metrics.roi_channels),
            "spn_mean_uV": roi_metrics.spn_mean_uv,
            "n1_mean_uV": roi_metrics.n1_mean_uv,
            "spn_trials_uV": roi_metrics.spn_trials_uv,
            "n1_trials_uV": roi_metrics.n1_trials_uv,
            "spn_welch_t": roi_metrics.spn_welch_t,
            "spn_welch_p": roi_metrics.spn_welch_p,
            "test_note": (
                "Single-subject, trial-level Welch t-test (reflection vs random, exploratory)."
            ),
        },
        "parameters": params,
    }

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[Output] Saved summary: {summary_path.name}")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-subject preprocessing."""
    parser = argparse.ArgumentParser(
        description="Run EEG preprocessing and SPN analysis for a single subject."
    )
    parser.add_argument(
        "--subject",
        required=True,
        type=str,
        help="Subject identifier (e.g., 001).",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory for figures, cleaned epochs, and summary.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    args = parse_args(argv)
    run_pipeline(subject=args.subject, out_dir=args.out)


if __name__ == "__main__":
    main()
