"""
Entry point for the BCI real-time pipeline.

Examples
--------
Run with synthetic data (no hardware required):

    python -m BCI_EMG.main

Run with a pre-trained gesture classifier and record the session:

    python -m BCI_EMG.main \
        --model models/gesture_lda.pkl \
        --task gesture \
        --n_channels 4 \
        --sample_rate 1000 \
        --record session.h5 \
        --latency_log latency.csv
"""

from __future__ import annotations

import argparse

from .pipeline import BCIPipeline, PipelineConfig


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(
        description="BCI Real-Time EMG Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n_channels", type=int, default=4)
    parser.add_argument("--sample_rate", type=int, default=1000)
    parser.add_argument("--window_ms", type=int, default=200)
    parser.add_argument("--overlap_pct", type=float, default=0.5)
    parser.add_argument("--bandpass_low", type=float, default=20.0)
    parser.add_argument("--bandpass_high", type=float, default=500.0)
    parser.add_argument("--notch_freq", type=float, default=50.0)
    parser.add_argument("--model", dest="model_path", default=None)
    parser.add_argument("--task", choices=["gesture", "proportional"], default="proportional")
    parser.add_argument("--no_visual", action="store_true")
    parser.add_argument("--tactile", action="store_true")
    parser.add_argument("--tactile_port", default="/dev/ttyUSB0")
    parser.add_argument("--audio", action="store_true")
    parser.add_argument("--synthetic", action="store_true", default=True)
    parser.add_argument("--serial_port", default="/dev/ttyUSB0")
    parser.add_argument("--record", dest="record_path", default=None)
    parser.add_argument("--latency_log", dest="latency_log_path", default=None)

    args = parser.parse_args()
    return PipelineConfig(
        n_channels=args.n_channels,
        sample_rate=args.sample_rate,
        window_ms=args.window_ms,
        overlap_pct=args.overlap_pct,
        bandpass_low=args.bandpass_low,
        bandpass_high=args.bandpass_high,
        notch_freq=args.notch_freq,
        model_path=args.model_path,
        task=args.task,
        enable_visual=not args.no_visual,
        enable_tactile=args.tactile,
        tactile_port=args.tactile_port,
        enable_audio=args.audio,
        use_synthetic=args.synthetic,
        serial_port=args.serial_port,
        record_path=args.record_path,
        latency_log_path=args.latency_log_path,
    )


def main() -> None:
    config = parse_args()
    pipeline = BCIPipeline(config)
    pipeline.run()


if __name__ == "__main__":
    main()
