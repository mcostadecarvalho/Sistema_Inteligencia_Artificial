"""
Perceptive feedback subsystem.

Three feedback modalities are implemented:
- ``VisualFeedback``       – real-time matplotlib dashboard (non-blocking)
- ``TactileFeedback``      – serial PWM signal to an Arduino/vibration motor
- ``AudioFeedback``        – auditory tone whose frequency reflects activation level
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Visual feedback – live matplotlib dashboard
# ---------------------------------------------------------------------------


class VisualFeedback:
    """Live dashboard displaying EMG envelopes and decoded command.

    Uses matplotlib's animation with ``blit=True`` to minimise latency.

    Parameters
    ----------
    n_channels : int
        Number of EMG channels to display.
    window_samples : int
        Number of samples shown in the rolling plot.
    sample_rate : int
        Sample rate in Hz (used to compute the time axis).
    update_interval_ms : int
        Animation update interval in milliseconds.
    """

    def __init__(
        self,
        n_channels: int,
        window_samples: int,
        sample_rate: int,
        update_interval_ms: int = 20,
    ) -> None:
        self.n_channels = n_channels
        self.window_samples = window_samples
        self.sample_rate = sample_rate
        self.update_interval_ms = update_interval_ms

        self._emg_buffer = np.zeros((window_samples, n_channels))
        self._command: float = 0.0
        self._label: str = "Rest"
        self._lock = threading.Lock()
        self._ani = None

    def update(
        self,
        emg_window: np.ndarray,
        command: float,
        label: str = "",
    ) -> None:
        """Push new data.  Thread-safe.

        Parameters
        ----------
        emg_window : np.ndarray
            Shape ``(window_samples, n_channels)``.
        command : float
            Decoded activation level in [0, 1].
        label : str
            Decoded gesture label string.
        """
        with self._lock:
            self._emg_buffer[:] = emg_window[-self.window_samples :]
            self._command = float(command)
            self._label = str(label)

    def start(self) -> None:
        """Open the dashboard window and start the animation."""
        import matplotlib.pyplot as plt  # type: ignore
        from matplotlib.animation import FuncAnimation  # type: ignore

        n_rows = self.n_channels + 1
        fig, axes = plt.subplots(n_rows, 1, figsize=(10, 2 * n_rows))
        fig.tight_layout(pad=1.5)
        self._fig = fig
        self._axes = axes

        t = np.arange(self.window_samples) / self.sample_rate
        self._lines = []
        for ch in range(self.n_channels):
            (ln,) = axes[ch].plot(t, np.zeros(self.window_samples), lw=0.8)
            axes[ch].set_ylabel(f"Ch {ch + 1}\n(µV)")
            axes[ch].set_xlim(0, t[-1])
            self._lines.append(ln)

        # Command bar
        self._bar = axes[-1].bar([0], [0], color="steelblue", width=0.5)
        axes[-1].set_ylim(0, 1)
        axes[-1].set_xlim(-0.5, 0.5)
        axes[-1].set_ylabel("Activation")
        axes[-1].set_xticks([])
        self._cmd_text = axes[-1].text(0, 0.5, "", ha="center", va="center", fontsize=12)

        def _update(_frame):
            with self._lock:
                buf = self._emg_buffer.copy()
                cmd = self._command
                lbl = self._label
            for ch, ln in enumerate(self._lines):
                ln.set_ydata(buf[:, ch])
                axes[ch].relim()
                axes[ch].autoscale_view(scalex=False)
            self._bar[0].set_height(cmd)
            self._cmd_text.set_text(lbl)
            return self._lines + [self._bar[0], self._cmd_text]

        self._ani = FuncAnimation(
            fig,
            _update,
            interval=self.update_interval_ms,
            blit=True,
        )
        plt.show(block=False)

    def stop(self) -> None:
        """Close the dashboard window."""
        import matplotlib.pyplot as plt  # type: ignore
        if self._ani is not None:
            self._ani.event_source.stop()
        plt.close("all")


# ---------------------------------------------------------------------------
# Tactile / vibrotactile feedback via serial (Arduino)
# ---------------------------------------------------------------------------


class TactileFeedback:
    """Send PWM intensity byte to an Arduino driving a vibration motor.

    The Arduino is expected to read a single byte in [0, 255] on the serial
    port and apply it as ``analogWrite(motorPin, value)``.

    Parameters
    ----------
    port : str
        Serial port, e.g. ``"/dev/ttyUSB0"`` or ``"COM3"``.
    baud_rate : int
        Baud rate.
    min_activation : float
        Activation threshold below which vibration is silenced.
    """

    def __init__(
        self,
        port: str,
        baud_rate: int = 115200,
        min_activation: float = 0.05,
    ) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "pyserial is required for TactileFeedback. "
                "Install it with: pip install pyserial"
            ) from exc

        import serial  # type: ignore

        self._ser = serial.Serial(port, baud_rate, timeout=0.1)
        self.min_activation = min_activation
        time.sleep(2.0)  # wait for Arduino reset

    def send(self, activation: float) -> None:
        """Send a PWM byte proportional to *activation* in [0, 1]."""
        value = 0 if activation < self.min_activation else int(np.clip(activation, 0, 1) * 255)
        self._ser.write(bytes([value]))

    def close(self) -> None:
        self._ser.write(bytes([0]))
        self._ser.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ---------------------------------------------------------------------------
# Audio feedback – activation-modulated tone
# ---------------------------------------------------------------------------


class AudioFeedback:
    """Produce a continuous tone whose frequency tracks activation level.

    Parameters
    ----------
    min_freq : float
        Tone frequency (Hz) at zero activation.
    max_freq : float
        Tone frequency (Hz) at full activation.
    sample_rate : int
        Audio sample rate.
    chunk_size : int
        Samples per audio output chunk.
    """

    def __init__(
        self,
        min_freq: float = 200.0,
        max_freq: float = 800.0,
        sample_rate: int = 44100,
        chunk_size: int = 512,
    ) -> None:
        try:
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sounddevice is required for AudioFeedback. "
                "Install it with: pip install sounddevice"
            ) from exc

        self.min_freq = min_freq
        self.max_freq = max_freq
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self._phase = 0.0
        self._freq = min_freq
        self._running = False
        self._lock = threading.Lock()

        import sounddevice as sd  # type: ignore

        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=chunk_size,
            callback=self._audio_callback,
        )

    def set_activation(self, activation: float) -> None:
        """Update the tone frequency from *activation* ∈ [0, 1]."""
        freq = self.min_freq + np.clip(activation, 0, 1) * (self.max_freq - self.min_freq)
        with self._lock:
            self._freq = float(freq)

    def _audio_callback(self, outdata, frames, _time, status):
        with self._lock:
            freq = self._freq
        t = (np.arange(frames) + self._phase) / self.sample_rate
        outdata[:, 0] = 0.3 * np.sin(2 * np.pi * freq * t).astype(np.float32)
        self._phase += frames

    def start(self) -> None:
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        self._stream.stop()
        self._running = False
