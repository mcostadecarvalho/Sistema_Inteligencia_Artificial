"""
Multiprocess real-time pipeline.

Three processes communicate through ``multiprocessing.Queue`` objects:

    Process A (acquisition)
        Reads from hardware → pushes raw sample chunks into ``raw_q``.

    Process B (DSP + inference)
        Reads chunks from ``raw_q`` → filters → extracts features →
        runs model inference → pushes (emg_window, command, label) into
        ``result_q``.

    Process C (feedback)
        Reads from ``result_q`` → updates VisualFeedback / TactileFeedback /
        AudioFeedback.

Usage
-----
    from BCI_EMG.pipeline import BCIPipeline, PipelineConfig
    cfg = PipelineConfig(...)
    pipeline = BCIPipeline(cfg)
    pipeline.run()   # blocks until Ctrl-C
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import signal
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .acquisition.buffer import RingBuffer
from .acquisition.reader import SyntheticReader
from .processing.filters import EMGPreprocessor
from .processing.features import extract_features, smooth_tkeo


@dataclass
class PipelineConfig:
    """Configuration for the full BCI pipeline.

    Attributes
    ----------
    n_channels : int
        Number of EMG channels.
    sample_rate : int
        Hardware sample rate in Hz.
    window_ms : int
        Feature window length in milliseconds.
    overlap_pct : float
        Window overlap fraction in [0, 1).
    bandpass_low : float
        Bandpass lower cut-off in Hz.
    bandpass_high : float
        Bandpass upper cut-off in Hz.
    notch_freq : float
        Notch filter frequency in Hz.
    apply_car : bool
        Apply Common Average Reference.
    model_path : str or None
        Path to a saved joblib model.  If *None*, raw activation (TKEO RMS)
        is used as the command signal.
    task : str
        ``"gesture"`` or ``"proportional"``.
    enable_visual : bool
        Enable the visual feedback dashboard.
    enable_tactile : bool
        Enable serial tactile feedback.
    tactile_port : str
        Serial port for the vibration motor Arduino.
    enable_audio : bool
        Enable auditory feedback.
    serial_port : str
        Hardware serial port (for SerialEMGReader or BrainFlowReader).
    use_synthetic : bool
        Use the synthetic reader (no hardware required).
    record_path : str or None
        If set, write each processed window to an HDF5 file for later replay.
    latency_log_path : str or None
        If set, append per-window latency measurements to a CSV file.
    """

    n_channels: int = 4
    sample_rate: int = 1000
    window_ms: int = 200
    overlap_pct: float = 0.5
    bandpass_low: float = 20.0
    bandpass_high: float = 500.0
    notch_freq: float = 50.0
    apply_car: bool = True
    model_path: Optional[str] = None
    task: str = "proportional"
    enable_visual: bool = True
    enable_tactile: bool = False
    tactile_port: str = "/dev/ttyUSB0"
    enable_audio: bool = False
    use_synthetic: bool = True
    serial_port: str = "/dev/ttyUSB0"
    record_path: Optional[str] = None
    latency_log_path: Optional[str] = None


# ---------------------------------------------------------------------------
# Process A – acquisition
# ---------------------------------------------------------------------------


def _acquisition_worker(
    raw_q: mp.Queue,
    stop_event: mp.Event,
    config: PipelineConfig,
) -> None:
    """Acquire samples and push chunks into *raw_q*."""
    window_samples = int(config.window_ms * config.sample_rate / 1000)
    hop_samples = int(window_samples * (1 - config.overlap_pct))
    buf = RingBuffer(config.n_channels, window_samples)

    reader = SyntheticReader(
        n_channels=config.n_channels,
        sample_rate=config.sample_rate,
        buffer=buf,
    )
    reader.start()
    try:
        while not stop_event.is_set():
            if buf.is_full():
                chunk = buf.read().copy()  # (window_samples, n_channels)
                try:
                    raw_q.put_nowait((time.perf_counter(), chunk))
                except queue.Full:
                    pass  # drop if DSP process is falling behind
                # Sleep for one hop before re-reading
                time.sleep(hop_samples / config.sample_rate)
            else:
                time.sleep(0.005)
    finally:
        reader.stop()


# ---------------------------------------------------------------------------
# Process B – DSP + inference
# ---------------------------------------------------------------------------


def _dsp_worker(
    raw_q: mp.Queue,
    result_q: mp.Queue,
    stop_event: mp.Event,
    config: PipelineConfig,
) -> None:
    """Filter, extract features, run inference."""
    preprocessor = EMGPreprocessor(
        n_channels=config.n_channels,
        sample_rate=config.sample_rate,
        bandpass_low=config.bandpass_low,
        bandpass_high=config.bandpass_high,
        notch_freq=config.notch_freq,
        apply_car=config.apply_car,
    )

    # Load model if provided
    model = None
    if config.model_path:
        import joblib  # type: ignore
        model = joblib.load(config.model_path)

    # Recording sink
    record_file = None
    record_emg_list: list = []
    record_label_list: list = []

    latency_log = None
    if config.latency_log_path:
        latency_log = open(config.latency_log_path, "a")  # noqa: WPS515
        latency_log.write("acq_ts,dsp_ts,feedback_push_ts,latency_ms\n")

    try:
        while not stop_event.is_set():
            try:
                acq_ts, raw_chunk = raw_q.get(timeout=0.1)
            except queue.Empty:
                continue

            dsp_ts = time.perf_counter()

            # Filter
            filtered = preprocessor.process_chunk(raw_chunk)

            # TKEO envelope → scalar command (proportional)
            energy = smooth_tkeo(filtered, config.sample_rate)
            activation = float(np.sqrt(np.mean(energy ** 2)))
            # Normalise loosely to [0, 1] assuming max activation ~500 µV
            activation = min(activation / 500.0, 1.0)

            label = ""
            if model is not None:
                feat = extract_features(filtered).reshape(1, -1)
                if config.task == "gesture":
                    label = str(model.predict(feat)[0])
                    proba = model.predict_proba(feat)[0]
                    activation = float(proba.max())
                else:
                    activation = float(model.predict(feat)[0])

            push_ts = time.perf_counter()

            try:
                result_q.put_nowait((push_ts, filtered, activation, label))
            except queue.Full:
                pass

            if latency_log:
                latency_ms = (push_ts - acq_ts) * 1000
                latency_log.write(f"{acq_ts:.6f},{dsp_ts:.6f},{push_ts:.6f},{latency_ms:.2f}\n")
                latency_log.flush()

            if config.record_path:
                record_emg_list.append(filtered)
                record_label_list.append(activation)

    finally:
        if latency_log:
            latency_log.close()
        if config.record_path and record_emg_list:
            import h5py  # type: ignore
            with h5py.File(config.record_path, "w") as f:
                f.create_dataset("emg", data=np.array(record_emg_list))
                f.create_dataset("activation", data=np.array(record_label_list))
            print(f"Session recorded to {config.record_path}")


# ---------------------------------------------------------------------------
# Process C – feedback rendering
# ---------------------------------------------------------------------------


def _feedback_worker(
    result_q: mp.Queue,
    stop_event: mp.Event,
    config: PipelineConfig,
) -> None:
    """Receive decoded commands and drive feedback modalities."""
    visual: Optional[object] = None
    tactile: Optional[object] = None
    audio: Optional[object] = None

    window_samples = int(config.window_ms * config.sample_rate / 1000)

    if config.enable_visual:
        from .feedback.feedback import VisualFeedback
        visual = VisualFeedback(config.n_channels, window_samples, config.sample_rate)
        visual.start()

    if config.enable_tactile:
        from .feedback.feedback import TactileFeedback
        tactile = TactileFeedback(config.tactile_port)

    if config.enable_audio:
        from .feedback.feedback import AudioFeedback
        audio = AudioFeedback()
        audio.start()

    try:
        while not stop_event.is_set():
            try:
                _ts, emg_window, activation, label = result_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if visual is not None:
                visual.update(emg_window, activation, label)
            if tactile is not None:
                tactile.send(activation)
            if audio is not None:
                audio.set_activation(activation)

    finally:
        if visual is not None:
            visual.stop()
        if tactile is not None:
            tactile.close()
        if audio is not None:
            audio.stop()


# ---------------------------------------------------------------------------
# Main pipeline orchestrator
# ---------------------------------------------------------------------------


class BCIPipeline:
    """Orchestrate the three-process BCI pipeline.

    Parameters
    ----------
    config : PipelineConfig
        Full pipeline configuration.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

    def run(self) -> None:
        """Start all processes and block until interrupted."""
        raw_q: mp.Queue = mp.Queue(maxsize=20)
        result_q: mp.Queue = mp.Queue(maxsize=20)
        stop_event: mp.Event = mp.Event()

        processes = [
            mp.Process(
                target=_acquisition_worker,
                args=(raw_q, stop_event, self.config),
                name="Acquisition",
                daemon=True,
            ),
            mp.Process(
                target=_dsp_worker,
                args=(raw_q, result_q, stop_event, self.config),
                name="DSP",
                daemon=True,
            ),
            mp.Process(
                target=_feedback_worker,
                args=(result_q, stop_event, self.config),
                name="Feedback",
                daemon=True,
            ),
        ]

        def _shutdown(signum, frame):
            print("\nShutting down BCI pipeline …")
            stop_event.set()

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)

        print("Starting BCI pipeline …")
        for p in processes:
            p.start()
            print(f"  [{p.name}] PID {p.pid} started")

        for p in processes:
            p.join()

        print("BCI pipeline stopped.")
