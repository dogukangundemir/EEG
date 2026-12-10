"""EEG preprocessing and SPN/N1 analysis pipeline for OpenNeuro ds004347.

Implements a modular, deterministic preprocessing pipeline for BioSemi 64-channel
EEG recordings (Makin et al. 2012, task jacobsen) investigating the sustained
posterior negativity (SPN, 300-1000 ms, PO7/PO8) for reflectional symmetry
versus random patterns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mne
import numpy as np
from autoreject import AutoReject, RejectLog
from mne.preprocessing import ICA
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels
from scipy import stats

DEFAULT_EVENT_ID: dict[str, int] = {"reflection": 1, "random": 3}
ROI_CHANNELS: tuple[str, str] = ("PO7", "PO8")
POSTERIOR_PLOT_CHANNELS: tuple[str, ...] = (
    "P7",
    "P5",
    "PO7",
    "PO3",
    "O1",
    "O2",
    "PO4",
    "PO8",
)
ICLABEL_EXCLUDE_CLASSES: frozenset[str] = frozenset(
    {"eye blink", "muscle artifact", "heart beat", "channel noise"}
)
SPN_WINDOW: tuple[float, float] = (0.3, 1.0)
N1_WINDOW: tuple[float, float] = (0.17, 0.20)


@dataclass(frozen=True)
class LineNoiseReport:
    """Summary of 50 Hz line-noise prominence relative to neighboring bands."""

    has_line_noise: bool
    peak_db: float
    neighbor_db: float
    excess_db: float
    threshold_db: float
    line_freq: float


@dataclass(frozen=True)
class ICAResult:
    """Outputs and diagnostics from ICA decomposition, ICLabel, and EOG check."""

    raw_clean: mne.io.BaseRaw
    ica: ICA
    n_components: int
    labels: list[str]
    probabilities: list[float]
    excluded_indices: list[int]
    excluded_details: list[dict[str, Any]]
    eog_indices: list[int]
    eog_overlap_excluded: list[int]
    eog_overlap_eye_blink: list[int]


@dataclass(frozen=True)
class AutoRejectResult:
    """Cleaned epochs, AutoReject log, and per-condition trial counts."""

    epochs_clean: mne.Epochs
    reject_log: RejectLog
    counts_before: dict[str, int]
    counts_kept: dict[str, int]
    counts_rejected: dict[str, int]


@dataclass(frozen=True)
class ROIMetrics:
    """Posterior ROI (PO7/PO8) SPN and N1 amplitudes and exploratory t-test."""

    roi_channels: tuple[str, ...]
    spn_mean_uv: dict[str, float]
    n1_mean_uv: dict[str, float]
    spn_trials_uv: dict[str, list[float]]
    n1_trials_uv: dict[str, list[float]]
    spn_welch_t: float
    spn_welch_p: float


def validate_roi_channels(
    inst: mne.io.BaseRaw | mne.Epochs | mne.Evoked,
    roi_channels: Sequence[str] = ROI_CHANNELS,
) -> list[str]:
    """Validate that all required ROI channels are present in an MNE object.

    What: Checks that each channel in ``roi_channels`` (default PO7, PO8) is
    present in ``inst.ch_names`` and returns them as a list.
    Why: SPN and N1 analyses depend specifically on lateral posterior channels
    PO7 and PO8; failing early with an explicit error prevents silent fallback
    to a partial ROI or confusing downstream indexing failures.
    """
    missing = [ch for ch in roi_channels if ch not in inst.ch_names]
    if missing:
        raise ValueError(
            f"Required ROI channel(s) missing from data: {missing}. "
            f"Expected all of {list(roi_channels)}."
        )
    return list(roi_channels)


def detect_bad_channels(
    raw: mne.io.BaseRaw,
    random_state: int = 42,
) -> list[str]:
    """Detect bad EEG channels with PyPREP NoisyChannels.

    What: Runs PyPREP's NaN/flat, amplitude deviation, low-correlation, and
    RANSAC detectors on an EEG-only copy of ``raw`` using a fixed seed and
    returns a sorted list of bad channel names.
    Why: Noisy or bridged electrodes corrupt spatial average referencing,
    bias ICA decomposition, and degrade posterior ERP estimates. Excluding
    EXG/EOG channels ensures ocular electrodes do not distort scalp-wide
    robust statistics or spherical RANSAC predictions.
    """
    raw_eeg = raw.copy().pick("eeg")
    nc = NoisyChannels(raw_eeg, do_detrend=True, random_state=random_state)
    nc.find_bad_by_nan_flat()
    nc.find_bad_by_deviation()
    nc.find_bad_by_correlation()
    nc.find_bad_by_ransac()
    bad_channels = sorted(nc.get_bads())
    print(f"[Step 2] Bad channels detected ({len(bad_channels)}): {bad_channels}")
    return bad_channels


def interpolate_bad_channels(
    raw: mne.io.BaseRaw,
    bad_channels: Sequence[str],
) -> mne.io.BaseRaw:
    """Mark bad EEG channels and interpolate them using spherical splines.

    What: Marks ``bad_channels`` in ``raw.info['bads']`` on a copy of ``raw``,
    reconstructs them via spherical spline interpolation, and resets ``bads``.
    Why: Interpolating bad channels prior to common-average referencing keeps
    artifactual channels from contaminating every other electrode through the
    reference while maintaining a consistent 64-channel montage across subjects.
    """
    raw_interp = raw.copy()
    valid_bads = [ch for ch in bad_channels if ch in raw_interp.ch_names]
    raw_interp.info["bads"] = valid_bads
    if valid_bads:
        raw_interp.interpolate_bads(
            reset_bads=True,
            method={"eeg": "spline"},
            verbose=False,
        )
        print(f"[Step 2] Interpolated {len(valid_bads)} bad channel(s) via spherical splines.")
    else:
        print("[Step 2] No bad channels to interpolate.")
    return raw_interp


def measure_line_noise(
    raw: mne.io.BaseRaw,
    line_freq: float = 50.0,
    neighbor_band: tuple[float, float] = (45.0, 55.0),
    exclude_band: tuple[float, float] = (49.0, 51.0),
    threshold_db: float = 3.0,
) -> LineNoiseReport:
    """Measure whether a 50 Hz line-noise peak stands out above neighbors.

    What: Computes the channel-averaged Welch PSD across EEG channels in
    ``neighbor_band`` (45-55 Hz) and compares the power at ``line_freq``
    (within +/- 0.5 Hz) against the median power in ``neighbor_band`` excluding
    ``exclude_band`` (49-51 Hz), flagging line noise if excess > ``threshold_db``.
    Why: Checking line-noise prominence empirically documents whether mains
    interference is present before applying an unnecessary notch filter.
    """
    sfreq = float(raw.info["sfreq"])
    if sfreq / 2.0 <= neighbor_band[1]:
        raise ValueError(
            f"Sampling rate ({sfreq} Hz) is too low to evaluate {neighbor_band} Hz "
            f"(Nyquist = {sfreq / 2.0} Hz)."
        )

    raw_eeg = raw.copy().pick("eeg", exclude="bads")
    n_fft = min(int(round(sfreq * 2.0)), raw_eeg.n_times)
    spectrum = raw_eeg.compute_psd(
        method="welch",
        fmin=neighbor_band[0],
        fmax=neighbor_band[1],
        n_fft=n_fft,
        verbose=False,
    )
    psds, freqs = spectrum.get_data(return_freqs=True)
    mean_psd = np.mean(psds, axis=0)
    psd_db = 10.0 * np.log10(np.maximum(mean_psd, 1e-30))

    peak_mask = (freqs >= line_freq - 0.5) & (freqs <= line_freq + 0.5)
    if np.any(peak_mask):
        peak_db = float(np.max(psd_db[peak_mask]))
    else:
        nearest_idx = int(np.argmin(np.abs(freqs - line_freq)))
        peak_db = float(psd_db[nearest_idx])

    neighbor_mask = (
        (freqs >= neighbor_band[0])
        & (freqs <= neighbor_band[1])
        & ~((freqs >= exclude_band[0]) & (freqs <= exclude_band[1]))
    )
    if not np.any(neighbor_mask):
        raise ValueError("No frequency bins found in the line-noise neighbor band.")

    neighbor_db = float(np.median(psd_db[neighbor_mask]))
    excess_db = float(peak_db - neighbor_db)
    has_line_noise = bool(excess_db > threshold_db)

    return LineNoiseReport(
        has_line_noise=has_line_noise,
        peak_db=peak_db,
        neighbor_db=neighbor_db,
        excess_db=excess_db,
        threshold_db=threshold_db,
        line_freq=line_freq,
    )


def detect_line_noise(
    raw: mne.io.BaseRaw,
    line_freq: float = 50.0,
    neighbor_band: tuple[float, float] = (45.0, 55.0),
    exclude_band: tuple[float, float] = (49.0, 51.0),
    threshold_db: float = 3.0,
) -> bool:
    """Return True if a 50 Hz line-noise peak exceeds neighbors by > threshold_db.

    What: Pure boolean wrapper around :func:`measure_line_noise`.
    Why: Provides a direct predicate for conditional notch filtering and unit
    testing on synthetic signals with and without 50 Hz interference.
    """
    return measure_line_noise(
        raw,
        line_freq=line_freq,
        neighbor_band=neighbor_band,
        exclude_band=exclude_band,
        threshold_db=threshold_db,
    ).has_line_noise


def filter_raw(
    raw: mne.io.BaseRaw,
    l_freq: float = 0.1,
    h_freq: float = 30.0,
    line_freq: float = 50.0,
    line_noise_threshold_db: float = 3.0,
) -> tuple[mne.io.BaseRaw, dict[str, Any]]:
    """Apply optional 50 Hz notch and 0.1-30 Hz zero-phase FIR bandpass filter.

    What: Checks EEG channels for a 50 Hz line-noise peak (> 3 dB above 45-55 Hz
    neighbors excluding 49-51 Hz), applies a zero-phase FIR notch at 50 Hz only
    when detected, then applies a zero-phase ``firwin`` bandpass filter
    (0.1-30 Hz) to EEG channels while preserving the sampling rate.
    Why: A 0.1 Hz high-pass preserves slow sustained potentials such as the SPN
    (300-1000 ms) without introducing filter-induced ERP distortion, while a
    30 Hz low-pass removes high-frequency muscle and mains noise; logging the
    50 Hz notch decision keeps line-noise handling transparent and auditable.
    """
    raw_filt = raw.copy()
    sfreq = float(raw_filt.info["sfreq"])

    if sfreq / 2.0 > 55.0:
        report = measure_line_noise(
            raw_filt,
            line_freq=line_freq,
            threshold_db=line_noise_threshold_db,
        )
        if report.has_line_noise:
            raw_filt.notch_filter(
                freqs=[line_freq],
                picks="eeg",
                method="fir",
                phase="zero",
                fir_window="hamming",
                fir_design="firwin",
                verbose=False,
            )
            reason = (
                f"{line_freq:.0f} Hz peak exceeded 45-55 Hz neighbors by "
                f"{report.excess_db:.2f} dB (> {line_noise_threshold_db:.1f} dB); "
                f"applied {line_freq:.0f} Hz FIR notch before {l_freq}-{h_freq} Hz "
                f"bandpass (note: the {h_freq:.0f} Hz low-pass attenuates "
                f"{line_freq:.0f} Hz anyway)."
            )
            notch_applied = True
        else:
            reason = (
                f"{line_freq:.0f} Hz peak excess was {report.excess_db:.2f} dB "
                f"(<= {line_noise_threshold_db:.1f} dB); skipped {line_freq:.0f} Hz "
                f"notch (the {h_freq:.0f} Hz low-pass removes {line_freq:.0f} Hz anyway)."
            )
            notch_applied = False

        notch_info: dict[str, Any] = {
            "applied": notch_applied,
            "reason": reason,
            "excess_db": report.excess_db,
            "peak_db": report.peak_db,
            "neighbor_db": report.neighbor_db,
            "threshold_db": report.threshold_db,
            "line_freq_hz": report.line_freq,
        }
    else:
        notch_info = {
            "applied": False,
            "reason": (
                f"Nyquist frequency ({sfreq / 2.0:.1f} Hz) <= 55 Hz; skipped "
                f"{line_freq:.0f} Hz line-noise test and notch."
            ),
            "excess_db": None,
            "peak_db": None,
            "neighbor_db": None,
            "threshold_db": line_noise_threshold_db,
            "line_freq_hz": line_freq,
        }

    raw_filt.filter(
        l_freq=l_freq,
        h_freq=h_freq,
        picks="eeg",
        method="fir",
        phase="zero",
        fir_window="hamming",
        fir_design="firwin",
        verbose=False,
    )
    print(f"[Step 3] Notch decision: {notch_info['reason']}")
    print(
        f"[Step 3] Applied zero-phase FIR firwin filter ({l_freq}-{h_freq} Hz) "
        f"on EEG channels; sfreq={raw_filt.info['sfreq']:.1f} Hz."
    )
    return raw_filt, notch_info


def apply_average_reference(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Re-reference EEG channels to the common average after interpolation.

    What: Sets an average reference across all EEG channels on a copy of ``raw``
    with ``projection=False``, leaving external EOG/EXG channels unchanged.
    Why: BioSemi ActiveTwo recordings require offline re-referencing; common
    average reference over clean/interpolated 64-channel scalp EEG is standard
    for posterior SPN topographies and required by ICLabel.
    """
    raw_ref = raw.copy()
    raw_ref.set_eeg_reference(
        ref_channels="average",
        projection=False,
        ch_type="eeg",
        verbose=False,
    )
    print("[Step 4] Applied common average reference over EEG channels.")
    return raw_ref


def resample_raw_and_events(
    raw: mne.io.BaseRaw,
    events: np.ndarray,
    target_sfreq: float = 256.0,
) -> tuple[mne.io.BaseRaw, np.ndarray]:
    """Resample continuous raw data and event sample indices jointly.

    What: Resamples a copy of ``raw`` and ``events`` together to ``target_sfreq``
    (default 256 Hz) using ``raw.resample(sfreq=..., events=...)``.
    Why: Downsampling from 512 Hz to 256 Hz retains ample headroom above the
    30 Hz low-pass cutoff while substantially speeding up ICA and AutoReject;
    resampling events jointly prevents temporal drift between triggers and data.
    """
    orig_sfreq = float(raw.info["sfreq"])
    raw_res, events_res = raw.copy().resample(
        sfreq=target_sfreq,
        events=events.copy(),
        verbose=False,
    )
    print(
        f"[Step 5] Resampled raw and {len(events_res)} events from "
        f"{orig_sfreq:.1f} Hz to {raw_res.info['sfreq']:.1f} Hz."
    )
    return raw_res, events_res


def add_bipolar_veog(
    raw: mne.io.BaseRaw,
    anode: str = "EXG1",
    cathode: str = "EXG2",
    ch_name: str = "VEOG",
) -> mne.io.BaseRaw:
    """Create a virtual bipolar vertical EOG channel (EXG1 - EXG2).

    What: Subtracts ``cathode`` from ``anode`` via ``mne.set_bipolar_reference``
    on a copy of ``raw`` (retaining original channels) and types it as ``'eog'``.
    Why: A bipolar vertical EOG derivation isolates vertical eye blinks and
    movements from shared scalp/common-mode drift for reliable ICA EOG
    cross-checking.
    """
    missing = [ch for ch in (anode, cathode) if ch not in raw.ch_names]
    if missing:
        raise ValueError(
            f"Cannot create bipolar {ch_name} channel; missing {missing} in raw."
        )
    raw_bipolar = mne.set_bipolar_reference(
        raw,
        anode=anode,
        cathode=cathode,
        ch_name=ch_name,
        drop_refs=False,
        copy=True,
        verbose=False,
    )
    raw_bipolar.set_channel_types({ch_name: "eog"}, verbose=False)
    return raw_bipolar


def run_ica_cleaning(
    raw: mne.io.BaseRaw,
    hp_freq: float = 1.0,
    n_components: float | int = 0.99,
    method: str = "infomax",
    random_state: int = 97,
    decim: int = 3,
    prob_threshold: float = 0.8,
    exclude_classes: frozenset[str] = ICLABEL_EXCLUDE_CLASSES,
    veog_anode: str = "EXG1",
    veog_cathode: str = "EXG2",
) -> ICAResult:
    """Fit ICA on a 1 Hz HP copy, classify with ICLabel, cross-check VEOG, and clean.

    What: High-passes a copy of ``raw`` at 1 Hz (producing a 1-30 Hz average-
    referenced copy), fits extended Infomax (or Picard) ICA explaining 99% of
    EEG variance (``random_state=97``, ``decim=3``), classifies components with
    ``mne_icalabel`` ICLabel, excludes artifact classes (eye blink, muscle
    artifact, heart beat, channel noise) with probability >= 0.8, cross-checks
    against ``ica.find_bads_eog`` on a virtual bipolar VEOG channel (EXG1-EXG2),
    and applies the unmixing/rejection to the 0.1-30 Hz data.
    Why: Fitting ICA on 1 Hz high-passed data stabilizes decomposition against
    slow drifts, while applying the resulting solution back to the 0.1-30 Hz
    signal preserves slow SPN activity. Note: ICLabel was trained on 1-100 Hz
    average-referenced data; here we knowingly deviate by supplying the 1-30 Hz
    copy to match the planned bandpass pipeline.
    """
    raw_ica = raw.copy().filter(
        l_freq=hp_freq,
        h_freq=None,
        picks="eeg",
        method="fir",
        phase="zero",
        fir_window="hamming",
        fir_design="firwin",
        verbose=False,
    )

    if method == "infomax":
        fit_params: dict[str, Any] = {"extended": True}
    elif method == "picard":
        fit_params = {"ortho": False, "extended": True}
    else:
        raise ValueError(f"Unsupported ICA method '{method}'; use 'infomax' or 'picard'.")

    ica = ICA(
        n_components=n_components,
        method=method,
        fit_params=fit_params,
        random_state=random_state,
    )
    ica.fit(raw_ica, picks="eeg", decim=decim, verbose=False)
    n_comp = int(ica.n_components_)

    print(
        f"[Step 6] Fitted ICA ({method} extended, n_components={n_comp}, "
        f"decim={decim}). Running ICLabel on 1-30 Hz average-referenced copy "
        "(note: deviates from ICLabel's nominal 1-100 Hz band)."
    )
    raw_ica_eeg = raw_ica.copy().pick("eeg")
    ic_labels = label_components(raw_ica_eeg, ica, method="iclabel")
    labels = [str(lbl) for lbl in ic_labels["labels"]]
    probabilities = [float(p) for p in ic_labels["y_pred_proba"]]

    excluded_indices: list[int] = []
    excluded_details: list[dict[str, Any]] = []
    iclabel_eye_indices: list[int] = []

    for idx, (label, prob) in enumerate(zip(labels, probabilities)):
        if label in exclude_classes and prob >= prob_threshold:
            excluded_indices.append(idx)
            excluded_details.append(
                {"component": idx, "label": label, "probability": prob}
            )
            if label == "eye blink":
                iclabel_eye_indices.append(idx)

    raw_veog = add_bipolar_veog(
        raw_ica,
        anode=veog_anode,
        cathode=veog_cathode,
        ch_name="VEOG",
    )
    eog_raw_indices, _ = ica.find_bads_eog(
        raw_veog,
        ch_name="VEOG",
        verbose=False,
    )
    eog_indices = sorted(int(i) for i in eog_raw_indices)
    overlap_excluded = sorted(set(excluded_indices) & set(eog_indices))
    overlap_eye_blink = sorted(set(iclabel_eye_indices) & set(eog_indices))

    print(
        f"[Step 6] ICLabel excluded {len(excluded_indices)}/{n_comp} component(s): "
        f"{excluded_indices}"
    )
    print(
        f"[Step 6] Bipolar VEOG ({veog_anode}-{veog_cathode}) cross-check found "
        f"{eog_indices}; overlap with ICLabel excluded={overlap_excluded}, "
        f"overlap with ICLabel 'eye blink'={overlap_eye_blink}."
    )

    ica.exclude = list(excluded_indices)
    raw_clean = ica.apply(raw.copy(), verbose=False)
    print("[Step 6] Applied ICA cleaning to 0.1-30 Hz data.")

    return ICAResult(
        raw_clean=raw_clean,
        ica=ica,
        n_components=n_comp,
        labels=labels,
        probabilities=probabilities,
        excluded_indices=excluded_indices,
        excluded_details=excluded_details,
        eog_indices=eog_indices,
        eog_overlap_excluded=overlap_excluded,
        eog_overlap_eye_blink=overlap_eye_blink,
    )


def create_epochs(
    raw: mne.io.BaseRaw,
    events: np.ndarray,
    event_id: dict[str, int] = DEFAULT_EVENT_ID,
    tmin: float = -0.2,
    tmax: float = 1.0,
    baseline: tuple[float | None, float | None] = (-0.2, 0.0),
) -> mne.Epochs:
    """Segment continuous EEG into stimulus-locked epochs without rejection.

    What: Extracts EEG-only epochs from ``tmin`` (-0.2 s) to ``tmax`` (1.0 s)
    around stimulus onsets with pre-stimulus baseline correction (-0.2 to 0 s)
    and ``reject=None`` / ``flat=None``.
    Why: Deferring trial rejection to AutoReject avoids arbitrary fixed
    amplitude thresholds while keeping all trials available for cross-validated
    sensor-level repair and rejection; restricting to EEG picks excludes EXG
    channels from ERP analyses.
    """
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        picks="eeg",
        reject=None,
        flat=None,
        preload=True,
        verbose=False,
    )
    counts = {cond: len(epochs[cond]) for cond in event_id if cond in epochs.event_id}
    print(
        f"[Step 7] Created epochs [{epochs.tmin:.2f}, {epochs.tmax:.2f}] s "
        f"(baseline={baseline}): {counts}"
    )
    return epochs


def run_autoreject(
    epochs: mne.Epochs,
    n_interpolate: Sequence[int] = (1, 4, 8, 16),
    cv: int = 5,
    random_state: int = 11,
) -> AutoRejectResult:
    """Clean EEG epochs using local AutoReject with cross-validated thresholds.

    What: Fits and transforms ``AutoReject`` on EEG channels with
    ``n_interpolate=[1, 4, 8, 16]``, ``cv=5``, and ``random_state=11``,
    returning the cleaned epochs, reject log, and per-condition kept/rejected
    counts.
    Why: Local AutoReject adapts peak-to-peak thresholds per sensor and
    interpolates transiently bad channels within an epoch before dropping
    irrecoverable trials, maximizing trial retention and SNR.
    """
    epochs_eeg = epochs.copy().pick("eeg")
    conditions = list(epochs_eeg.event_id.keys())
    counts_before = {cond: len(epochs_eeg[cond]) for cond in conditions}

    ar = AutoReject(
        n_interpolate=list(n_interpolate),
        cv=cv,
        random_state=random_state,
        picks="eeg",
        verbose=False,
    )
    epochs_clean, reject_log = ar.fit_transform(epochs_eeg, return_log=True)

    counts_kept = {
        cond: len(epochs_clean[cond]) if cond in epochs_clean.event_id else 0
        for cond in conditions
    }
    counts_rejected = {
        cond: counts_before[cond] - counts_kept[cond] for cond in conditions
    }
    print(
        f"[Step 8] AutoReject complete: kept={counts_kept}, rejected={counts_rejected}"
    )
    return AutoRejectResult(
        epochs_clean=epochs_clean,
        reject_log=reject_log,
        counts_before=counts_before,
        counts_kept=counts_kept,
        counts_rejected=counts_rejected,
    )


def compute_evokeds(
    epochs: mne.Epochs,
    conditions: tuple[str, str] = ("reflection", "random"),
) -> tuple[dict[str, mne.Evoked], mne.Evoked]:
    """Compute per-condition mean evokeds and the reflection - random difference.

    What: Averages cleaned EEG epochs for each condition in ``conditions`` and
    forms the difference wave ``conditions[0] - conditions[1]``.
    Why: Comparing the reflectional-symmetry evoked response against the random
    control isolates the symmetry-specific sustained posterior negativity (SPN).
    """
    evokeds: dict[str, mne.Evoked] = {}
    for cond in conditions:
        if cond not in epochs.event_id or len(epochs[cond]) == 0:
            raise RuntimeError(
                f"No epochs remaining for condition '{cond}'; cannot compute evoked."
            )
        evoked = epochs[cond].average(picks="eeg")
        evoked.comment = cond
        evokeds[cond] = evoked

    diff_wave = mne.combine_evoked(
        [evokeds[conditions[0]], evokeds[conditions[1]]],
        weights=[1.0, -1.0],
    )
    diff_wave.comment = f"{conditions[0]} - {conditions[1]}"
    print(
        "[Step 9] Computed condition evokeds "
        f"({conditions[0]} n={evokeds[conditions[0]].nave}, "
        f"{conditions[1]} n={evokeds[conditions[1]].nave}) and difference wave."
    )
    return evokeds, diff_wave


def compute_roi_mean_amplitude(
    evoked: mne.Evoked,
    tmin: float,
    tmax: float,
    roi_channels: Sequence[str] = ROI_CHANNELS,
) -> float:
    """Compute mean amplitude over an ROI and time window on an Evoked object.

    What: Validates that all ``roi_channels`` (default PO7, PO8) exist, selects
    samples within ``[tmin, tmax]`` seconds (inclusive), and returns the mean
    amplitude in the native data units of ``evoked`` (Volts for MNE Evoked).
    Why: A pure, deterministic helper makes SPN (0.3-1.0 s) and N1 (0.17-0.20 s)
    amplitude extraction directly testable and consistent across conditions.
    """
    picks = validate_roi_channels(evoked, roi_channels)
    time_mask = (evoked.times >= tmin - 1e-9) & (evoked.times <= tmax + 1e-9)
    if not np.any(time_mask):
        raise ValueError(
            f"Time window [{tmin}, {tmax}] s contains no samples "
            f"(evoked spans [{evoked.times[0]:.3f}, {evoked.times[-1]:.3f}] s)."
        )
    data = evoked.get_data(picks=picks)
    return float(np.mean(data[:, time_mask]))


def compute_trial_roi_amplitudes(
    epochs: mne.Epochs,
    tmin: float,
    tmax: float,
    roi_channels: Sequence[str] = ROI_CHANNELS,
) -> np.ndarray:
    """Compute per-trial mean amplitude over an ROI and time window (in Volts).

    What: Validates ``roi_channels``, extracts ``(n_epochs, n_roi, n_times)``
    data, masks samples within ``[tmin, tmax]`` seconds (inclusive), and
    averages over ROI channels and time for each trial.
    Why: Trial-level ROI amplitudes enable exploratory within-subject Welch
    t-tests and variability inspection across reflection and random trials.
    """
    picks = validate_roi_channels(epochs, roi_channels)
    time_mask = (epochs.times >= tmin - 1e-9) & (epochs.times <= tmax + 1e-9)
    if not np.any(time_mask):
        raise ValueError(
            f"Time window [{tmin}, {tmax}] s contains no samples "
            f"(epochs span [{epochs.times[0]:.3f}, {epochs.times[-1]:.3f}] s)."
        )
    data = epochs.get_data(picks=picks)
    return np.mean(data[:, :, time_mask], axis=(1, 2))


def compute_roi_metrics(
    epochs: mne.Epochs,
    evokeds: dict[str, mne.Evoked],
    roi_channels: Sequence[str] = ROI_CHANNELS,
    spn_window: tuple[float, float] = SPN_WINDOW,
    n1_window: tuple[float, float] = N1_WINDOW,
    conditions: tuple[str, str] = ("reflection", "random"),
) -> ROIMetrics:
    """Compute PO7/PO8 SPN & N1 means, per-trial values, and Welch SPN t-test.

    What: Computes SPN (300-1000 ms) and N1 (170-200 ms) ROI mean amplitudes
    (in uV) from condition evokeds, extracts per-trial values from ``epochs``,
    and runs an exploratory trial-level Welch two-sample t-test (reflection vs
    random) for the SPN window.
    Why: Quantifies both the early visual N1 response and the sustained
    posterior negativity (SPN) hypothesis at PO7/PO8 within a single subject.
    """
    validated_roi = tuple(validate_roi_channels(epochs, roi_channels))
    for cond in conditions:
        validate_roi_channels(evokeds[cond], validated_roi)

    spn_mean_uv: dict[str, float] = {}
    n1_mean_uv: dict[str, float] = {}
    spn_trials_uv: dict[str, list[float]] = {}
    n1_trials_uv: dict[str, list[float]] = {}

    for cond in conditions:
        spn_mean_uv[cond] = (
            compute_roi_mean_amplitude(
                evokeds[cond], spn_window[0], spn_window[1], validated_roi
            )
            * 1e6
        )
        n1_mean_uv[cond] = (
            compute_roi_mean_amplitude(
                evokeds[cond], n1_window[0], n1_window[1], validated_roi
            )
            * 1e6
        )
        spn_trials = (
            compute_trial_roi_amplitudes(
                epochs[cond], spn_window[0], spn_window[1], validated_roi
            )
            * 1e6
        )
        n1_trials = (
            compute_trial_roi_amplitudes(
                epochs[cond], n1_window[0], n1_window[1], validated_roi
            )
            * 1e6
        )
        spn_trials_uv[cond] = [float(v) for v in spn_trials]
        n1_trials_uv[cond] = [float(v) for v in n1_trials]

    t_stat, p_val = stats.ttest_ind(
        spn_trials_uv[conditions[0]],
        spn_trials_uv[conditions[1]],
        equal_var=False,
    )
    spn_welch_t = float(t_stat)
    spn_welch_p = float(p_val)

    print(
        f"[Step 10] ROI {list(validated_roi)} SPN (300-1000 ms): "
        f"{conditions[0]}={spn_mean_uv[conditions[0]]:.3f} uV, "
        f"{conditions[1]}={spn_mean_uv[conditions[1]]:.3f} uV | "
        f"N1 (170-200 ms): {conditions[0]}={n1_mean_uv[conditions[0]]:.3f} uV, "
        f"{conditions[1]}={n1_mean_uv[conditions[1]]:.3f} uV | "
        f"Exploratory Welch t={spn_welch_t:.3f}, p={spn_welch_p:.4g}"
    )

    return ROIMetrics(
        roi_channels=validated_roi,
        spn_mean_uv=spn_mean_uv,
        n1_mean_uv=n1_mean_uv,
        spn_trials_uv=spn_trials_uv,
        n1_trials_uv=n1_trials_uv,
        spn_welch_t=spn_welch_t,
        spn_welch_p=spn_welch_p,
    )
