"""
Hardware streaming reader.

Provides:
- ``SerialEMGReader``  – reads raw bytes from a serial/USB device (e.g. ADS1299,
                         BioAmp EXG Pill, custom Arduino board).
- ``BrainFlowReader``  – wraps the BrainFlow SDK for OpenBCI / Muse / Ganglion
                         and other supported boards.
- ``SyntheticReader``  – generates synthetic multi-channel EMG for offline
                         development and testing without hardware.

All readers share a common ``start()`` / ``stop()`` interface and push samples
into a ``RingBuffer`` from a background thread.
"""

from __future__ import annotations

import struct
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from .buffer import RingBuffer


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BaseEMGReader(ABC):
    """Abstract base for EMG hardware readers."""

    def __init__(self, buffer: RingBuffer, sample_rate: int) -> None:
        self.buffer = buffer
        self.sample_rate = sample_rate
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background acquisition thread."""
        self._running = True
        self._thread = threading.Thread(target=self._acquire_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the acquisition thread to stop and wait for it."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @abstractmethod
    def _acquire_loop(self) -> None:
        """Override in subclass: continuously push samples into ``self.buffer``."""


# ---------------------------------------------------------------------------
# Serial reader (ADS1299 / BioAmp / custom Arduino)
# ---------------------------------------------------------------------------


class SerialEMGReader(BaseEMGReader):
    """Read multi-channel EMG from a serial/USB device.

    Parameters
    ----------
    port : str
        Serial port, e.g. ``"/dev/ttyUSB0"`` or ``"COM3"``.
    baud_rate : int
        Baud rate matching the firmware configuration.
    n_channels : int
        Number of EMG channels transmitted per packet.
    sample_rate : int
        Hardware sample rate in Hz.
    buffer : RingBuffer
        Shared ring buffer to push samples into.
    packet_format : str
        ``struct.unpack`` format string for one sample packet.
        Default ``"<{n}f"`` (little-endian floats).
    scale_uv : float
        Scale factor to convert raw ADC counts to microvolts.
    """

    SYNC_BYTE = 0xA0

    def __init__(
        self,
        port: str,
        baud_rate: int,
        n_channels: int,
        sample_rate: int,
        buffer: RingBuffer,
        packet_format: Optional[str] = None,
        scale_uv: float = 1.0,
    ) -> None:
        super().__init__(buffer, sample_rate)
        self.port = port
        self.baud_rate = baud_rate
        self.n_channels = n_channels
        self.scale_uv = scale_uv
        self._fmt = packet_format or f"<{n_channels}f"
        self._packet_size = struct.calcsize(self._fmt)

    def _acquire_loop(self) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pyserial is required for SerialEMGReader. "
                "Install it with: pip install pyserial"
            ) from exc

        with serial.Serial(self.port, self.baud_rate, timeout=1.0) as ser:
            while self._running:
                # Synchronise on the sync byte
                byte = ser.read(1)
                if not byte or byte[0] != self.SYNC_BYTE:
                    continue
                raw = ser.read(self._packet_size)
                if len(raw) < self._packet_size:
                    continue
                values = struct.unpack(self._fmt, raw)
                sample = np.array(values, dtype=np.float64) * self.scale_uv
                self.buffer.push(sample)


# ---------------------------------------------------------------------------
# BrainFlow reader (OpenBCI, Muse, Ganglion, …)
# ---------------------------------------------------------------------------


class BrainFlowReader(BaseEMGReader):
    """Acquire EMG via the BrainFlow SDK.

    Parameters
    ----------
    board_id : int
        BrainFlow ``BoardIds`` value.  Use ``BoardIds.SYNTHETIC_BOARD.value``
        for testing without hardware.
    serial_port : str, optional
        Serial port for boards that need it.
    emg_channels : list[int], optional
        Explicit channel indices.  If *None*, BrainFlow's
        ``get_emg_channels`` is used.
    buffer : RingBuffer
        Shared ring buffer to push samples into.
    """

    def __init__(
        self,
        board_id: int,
        buffer: RingBuffer,
        serial_port: str = "",
        emg_channels: Optional[list] = None,
    ) -> None:
        try:
            from brainflow.board_shim import BoardShim, BrainFlowInputParams  # type: ignore

            params = BrainFlowInputParams()
            if serial_port:
                params.serial_port = serial_port
            self._board = BoardShim(board_id, params)
            sr = BoardShim.get_sampling_rate(board_id)
            self._emg_channels = emg_channels or BoardShim.get_emg_channels(board_id)
        except ImportError as exc:
            raise ImportError(
                "brainflow is required for BrainFlowReader. "
                "Install it with: pip install brainflow"
            ) from exc

        super().__init__(buffer, sr)

    def _acquire_loop(self) -> None:
        self._board.prepare_session()
        self._board.start_stream()
        try:
            while self._running:
                time.sleep(0.01)
                data = self._board.get_board_data()  # (channels, samples)
                if data.shape[1] == 0:
                    continue
                chunk = data[self._emg_channels, :].T  # (samples, n_channels)
                self.buffer.push_chunk(chunk)
        finally:
            self._board.stop_stream()
            self._board.release_session()


# ---------------------------------------------------------------------------
# Synthetic reader (no hardware required)
# ---------------------------------------------------------------------------


class SyntheticReader(BaseEMGReader):
    """Generate realistic synthetic multi-channel EMG for development / testing.

    The signal is a band-limited noise burst (20–500 Hz) modulated by a slow
    sinusoidal envelope that mimics voluntary muscle contraction.

    Parameters
    ----------
    n_channels : int
        Number of simulated EMG channels.
    sample_rate : int
        Simulated sample rate in Hz.
    amplitude_uv : float
        Peak amplitude in microvolts.
    buffer : RingBuffer
        Shared ring buffer to push samples into.
    noise_floor_uv : float
        Background noise amplitude in microvolts.
    """

    def __init__(
        self,
        n_channels: int,
        sample_rate: int,
        buffer: RingBuffer,
        amplitude_uv: float = 500.0,
        noise_floor_uv: float = 5.0,
    ) -> None:
        super().__init__(buffer, sample_rate)
        self.n_channels = n_channels
        self.amplitude_uv = amplitude_uv
        self.noise_floor_uv = noise_floor_uv

    def _acquire_loop(self) -> None:
        from scipy.signal import butter, lfilter  # type: ignore

        dt = 1.0 / self.sample_rate
        # Bandpass coefficients for synthetic EMG spectrum (20–500 Hz)
        b, a = butter(4, [20, 500], btype="band", fs=self.sample_rate)
        # Per-channel filter state
        zi_list = [np.zeros((max(len(b), len(a)) - 1, )) for _ in range(self.n_channels)]

        t = 0.0
        modulation_freq = 0.3  # Hz – slow contraction cycle

        while self._running:
            # Slow envelope: |sin| mimics a voluntary contraction ramp
            envelope = abs(np.sin(2 * np.pi * modulation_freq * t))
            sample = np.zeros(self.n_channels)
            for ch in range(self.n_channels):
                raw_noise = np.random.randn()
                # Filter a single sample by cascading through filter state
                sig_in = np.array([raw_noise])
                from scipy.signal import lfilter_zi  # type: ignore  # noqa: F401
                filtered, zi_list[ch] = lfilter(b, a, sig_in, zi=zi_list[ch][:, None].squeeze() if zi_list[ch].ndim == 1 else zi_list[ch])
                sample[ch] = (
                    self.amplitude_uv * envelope * filtered[0]
                    + self.noise_floor_uv * np.random.randn()
                )
            self.buffer.push(sample)
            t += dt
            time.sleep(dt)
