# BCI Real-Time EMG System

Real-time Brain-Computer Interface pipeline for multi-channel surface EMG signals. Reads raw EMG, isolates motor unit activity, decodes volitional intent, and closes the loop with perceptive (visual / tactile / audio) feedback.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│ Process A – Acquisition                                             │
│   Hardware reader ──► RingBuffer                                    │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ raw_q  (multiprocessing.Queue)
┌───────────────────────────▼─────────────────────────────────────────┐
│ Process B – DSP + Inference                                         │
│   Bandpass + Notch + CAR  ──► TKEO / features ──► Model inference  │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ result_q
┌───────────────────────────▼─────────────────────────────────────────┐
│ Process C – Feedback                                                │
│   Visual dashboard  |  Serial/vibrotactile  |  Auditory tone        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
BCI_EMG/
├── acquisition/
│   ├── buffer.py          # Thread-safe circular ring buffer
│   └── reader.py          # SerialEMGReader / BrainFlowReader / SyntheticReader
├── processing/
│   ├── filters.py         # Causal bandpass + notch + CAR filters
│   └── features.py        # TKEO, RMS envelope, feature vector, MUAP decomposition
├── control/
│   ├── mapper.py          # GestureClassifier (LDA/SVM) & ProportionalRegressor
│   └── train_offline.py   # Offline training script
├── feedback/
│   └── feedback.py        # VisualFeedback / TactileFeedback / AudioFeedback
├── validation/
│   └── metrics.py         # Offline replay, latency benchmark, metric plots
├── utils/
│   └── recorder.py        # HDF5 session recorder
├── pipeline.py            # Multiprocess BCI pipeline orchestrator
├── main.py                # CLI entry point
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r BCI_EMG/requirements.txt
# Optional hardware/audio:
pip install pyserial brainflow sounddevice
```

### 2. Run with synthetic data (no hardware needed)

```bash
python -m BCI_EMG.main --synthetic --n_channels 4 --sample_rate 1000
```

Add `--record session.h5` to save the session for offline analysis.

### 3. Run with real serial hardware

```bash
python -m BCI_EMG.main \
    --serial_port /dev/ttyUSB0 \
    --n_channels 4 \
    --sample_rate 1000 \
    --notch_freq 60          # 60 Hz if in the Americas
```

### 4. Train a gesture classifier (offline)

```bash
python -m BCI_EMG.control.train_offline \
    --data session.h5 \
    --task gesture \
    --method lda \
    --model_out models/gesture_lda.pkl
```

### 5. Run with a pre-trained model + all feedback modalities

```bash
python -m BCI_EMG.main \
    --model models/gesture_lda.pkl \
    --task gesture \
    --tactile --tactile_port /dev/ttyUSB1 \
    --audio \
    --latency_log latency.csv
```

---

## Modules

### `acquisition/buffer.py` – `RingBuffer`

Thread-safe circular buffer backed by `collections.deque`.  
`push(sample)` / `push_chunk(chunk)` on the producer thread;  
`read()` on the consumer returns a `(capacity, n_channels)` array.

### `acquisition/reader.py`

| Class | Description |
|---|---|
| `SerialEMGReader` | Serial/USB, custom ADS1299 / BioAmp board |
| `BrainFlowReader` | OpenBCI, Muse, Ganglion via BrainFlow SDK |
| `SyntheticReader` | Band-limited noise + sinusoidal envelope |

### `processing/filters.py` – `EMGPreprocessor`

Causal IIR pipeline (maintains filter state between chunks):
- 4th-order Butterworth bandpass (20–500 Hz)
- Notch filter (50 or 60 Hz)
- Common Average Reference (CAR)

### `processing/features.py`

| Function / Class | Description |
|---|---|
| `tkeo(signal)` | Teager-Kaiser Energy Operator |
| `smooth_tkeo(signal, fs)` | TKEO + low-pass smoother |
| `rms_envelope(signal, window)` | Sliding-window RMS |
| `extract_features(window)` | RMS, MAV, ZC, SSC, WL per channel |
| `MUAPDecomposer` | FastICA-based motor-unit decomposition |

### `control/mapper.py`

| Class | Description |
|---|---|
| `GestureClassifier` | LDA or SVM for discrete gestures |
| `ProportionalRegressor` | RidgeCV for continuous activation |

Both support `fit / predict / save / load`.

### `feedback/feedback.py`

| Class | Description |
|---|---|
| `VisualFeedback` | Rolling EMG + activation bar (matplotlib) |
| `TactileFeedback` | PWM byte over serial to Arduino vibration motor |
| `AudioFeedback` | Continuous tone modulated by activation (sounddevice) |

### `validation/metrics.py`

- `offline_replay()` – replay HDF5 session → accuracy or R²  
- `plot_latency()` – histogram and time series from latency CSV  
- `plot_confusion_matrix()` – normalised confusion matrix  
- `plot_proportional_results()` – scatter and time series for regression

---

## Signal Processing Notes

- **Window length**: 200 ms with 50% overlap → 10 Hz feature update rate (100 ms effective latency)
- **TKEO** enhances MUAPs because it weights instantaneous amplitude *and* frequency, suppressing slow movement artefacts
- **CAR** removes electrode-shared interference; use differential re-referencing instead for bipolar setups
- Filter state is preserved across chunks so the pipeline is fully causal

---

## Hardware Integration

### Custom ADS1299 / Arduino board

Set `SYNC_BYTE = 0xA0` in the firmware to match `SerialEMGReader`.  
Packet layout: `[0xA0][ch0_f32][ch1_f32]…[chN_f32]` (little-endian floats).

### Arduino feedback (vibrotactile)

```cpp
// Simple Arduino sketch for vibrotactile feedback
int motorPin = 9;
void setup() { Serial.begin(115200); pinMode(motorPin, OUTPUT); }
void loop() {
  if (Serial.available()) analogWrite(motorPin, Serial.read());
}
```

### BrainFlow (OpenBCI / Muse)

```python
from brainflow.board_shim import BoardIds
from BCI_EMG.acquisition.reader import BrainFlowReader
from BCI_EMG.acquisition.buffer import RingBuffer

buf = RingBuffer(n_channels=8, capacity=200)
reader = BrainFlowReader(
    board_id=BoardIds.CYTON_BOARD.value,
    buffer=buf,
    serial_port="/dev/ttyUSB0",
)
reader.start()
```
