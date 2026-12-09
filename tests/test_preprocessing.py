"""Fast unit tests for src/preprocessing.py using synthetic BioSemi64 data."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from src.preprocessing import (
    DEFAULT_EVENT_ID,
    compute_roi_mean_amplitude,
    create_epochs,
    detect_line_noise,
    filter_raw,
)


def _make_synthetic_raw(
    sfreq: float = 256.0,
    duration_s: float = 40.0,
    add_50hz: bool = False,
    seed: int = 0,
) -> mne.io.RawArray:
    """Create a synthetic 64-channel BioSemi EEG RawArray with standard montage."""
    montage = mne.channels.make_standard_montage("biosemi64")
    ch_names = montage.ch_names
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")

    rng = np.random.default_rng(seed)
    n_samples = int(round(sfreq * duration_s))
    data = rng.normal(loc=0.0, scale=1e-6, size=(len(ch_names), n_samples))

    if add_50hz:
        times = np.arange(n_samples) / sfreq
        sine_50 = 20e-6 * np.sin(2.0 * np.pi * 50.0 * times)
        data = data + sine_50[np.newaxis, :]

    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_montage(montage)
    return raw


def test_filter_raw_keeps_sampling_rate() -> None:
    """Filtering must preserve the original sampling frequency."""
    sfreq = 256.0
    raw = _make_synthetic_raw(sfreq=sfreq, duration_s=40.0, add_50hz=False, seed=1)

    raw_filt, notch_info = filter_raw(raw, l_freq=0.1, h_freq=30.0)

    assert raw_filt.info["sfreq"] == pytest.approx(sfreq)
    assert isinstance(notch_info["applied"], bool)
    assert isinstance(notch_info["reason"], str)


def test_detect_line_noise_with_and_without_50hz() -> None:
    """Line-noise detector returns True with a strong 50 Hz sine and False without."""
    raw_clean = _make_synthetic_raw(sfreq=256.0, duration_s=10.0, add_50hz=False, seed=2)
    raw_50hz = _make_synthetic_raw(sfreq=256.0, duration_s=10.0, add_50hz=True, seed=2)

    assert detect_line_noise(raw_clean) is False
    assert detect_line_noise(raw_50hz) is True


def test_roi_mean_amplitude_on_constant_evoked() -> None:
    """ROI mean function returns the exact constant value on a constant evoked."""
    montage = mne.channels.make_standard_montage("biosemi64")
    sfreq = 256.0
    info = mne.create_info(ch_names=montage.ch_names, sfreq=sfreq, ch_types="eeg")
    n_times = int(round(1.2 * sfreq)) + 1
    constant_volts = -3.5e-6
    data = np.full((len(montage.ch_names), n_times), constant_volts, dtype=float)

    evoked = mne.EvokedArray(data, info, tmin=-0.2, nave=20, verbose=False)
    evoked.set_montage(montage)

    spn_val = compute_roi_mean_amplitude(evoked, tmin=0.3, tmax=1.0)
    n1_val = compute_roi_mean_amplitude(evoked, tmin=0.17, tmax=0.20)

    assert spn_val == pytest.approx(constant_volts)
    assert n1_val == pytest.approx(constant_volts)


def test_roi_mean_raises_when_po7_or_po8_missing() -> None:
    """Missing PO7 or PO8 must raise a clear ValueError."""
    montage = mne.channels.make_standard_montage("biosemi64")
    ch_names = [ch for ch in montage.ch_names if ch != "PO8"]
    sfreq = 256.0
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    data = np.zeros((len(ch_names), int(round(1.2 * sfreq)) + 1), dtype=float)
    evoked = mne.EvokedArray(data, info, tmin=-0.2, nave=10, verbose=False)

    with pytest.raises(ValueError, match="PO8"):
        compute_roi_mean_amplitude(evoked, tmin=0.3, tmax=1.0)


def test_create_epochs_window_is_minus_0_2_to_1_0() -> None:
    """Created epochs must span -0.2 to 1.0 s around stimulus onset."""
    sfreq = 256.0
    raw = _make_synthetic_raw(sfreq=sfreq, duration_s=15.0, add_50hz=False, seed=3)
    event_samples = np.array([512, 1024, 1536, 2048, 2560, 3072], dtype=int)
    event_codes = np.array([1, 3, 1, 3, 1, 3], dtype=int)
    events = np.column_stack(
        [event_samples, np.zeros_like(event_samples), event_codes]
    )

    epochs = create_epochs(
        raw,
        events=events,
        event_id=DEFAULT_EVENT_ID,
        tmin=-0.2,
        tmax=1.0,
        baseline=(-0.2, 0.0),
    )

    tol = 1.0 / raw.info["sfreq"]  # epoch edges snap to the sample grid
    assert epochs.tmin == pytest.approx(-0.2, abs=tol)
    assert epochs.tmax == pytest.approx(1.0, abs=tol)
    assert len(epochs["reflection"]) == 3
    assert len(epochs["random"]) == 3
