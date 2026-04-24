#!/usr/bin/env python3
"""Monitor timing across a YARP audio pipeline.

This script subscribes to one YARP output port per pipeline stage and prints
message timestamps plus inter-stage deltas.

Configuration is loaded from JSON file:
- default: yarp_pipeline_timing_config.json (same folder as this script)
- override path with AUDIO_PIPELINE_DEBUGGER_CONFIG environment variable

Pipeline stages (default labels):
Mic sink -> VAD -> speechTranscriber -> LLM -> synthesizer -> speaker

Notes:
- It expects messages that can be read as `yarp.Bottle`.
- Timing source is configurable: local reception time or YARP envelope stamp.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yarp
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Could not import yarp Python bindings. Ensure YARP is installed and "
        "available in this Python environment."
    ) from exc

#"mic": "/audioRecorder_nws/audio:o",

DEFAULT_STAGE_ORDER = [
    "mic",
    "vad",
    "transcriber",
    "llm",
    "synth",
    "speaker",
]

DEFAULT_STAGE_LABELS = {
    "mic": "Mic source",
    "vad": "VAD",
    "transcriber": "speechTranscriber",
    "llm": "LLM",
    "synth": "synthesizer",
    "speaker": "speaker",
}

DEFAULT_CONFIG_PATH = Path(__file__).with_name("yarp_pipeline_timing_config.json")


@dataclass
class StageState:
    key: str
    remote_port: str
    local_port: str
    port: yarp.BufferedPortBottle
    msg_count: int = 0
    last_tx_time: Optional[float] = None
    last_rx_monotonic: Optional[float] = None
    last_stamp_count: Optional[int] = None


class PipelineTimingMonitor:
    def __init__(
        self,
        stage_order: List[str],
        stage_labels: Dict[str, str],
        port_map: Dict[str, str],
        poll_s: float,
        use_connect: bool,
        time_source: str,
        fallback_to_local_on_missing_stamp: bool,
    ) -> None:
        self.stage_order = stage_order
        self.stage_labels = stage_labels
        self.poll_s = poll_s
        self.use_connect = use_connect
        self.time_source = time_source
        self.fallback_to_local_on_missing_stamp = fallback_to_local_on_missing_stamp
        self.running = True
        self.states: Dict[str, StageState] = {}

        session = int(time.time())
        for idx, key in enumerate(self.stage_order):
            remote = port_map[key]
            local = f"/audio_pipeline_debugger/{key}:i_{session}_{idx}"
            p = yarp.BufferedPortBottle()
            if not p.open(local):
                raise RuntimeError(f"Failed to open local input port: {local}")

            self.states[key] = StageState(
                key=key,
                remote_port=remote,
                local_port=local,
                port=p,
            )

            if self.use_connect:
                ok = yarp.Network.connect(remote, local)
                if ok:
                    print(f"[connect] {remote} -> {local}")
                else:
                    print(
                        f"[connect-warning] Could not connect {remote} -> {local}. "
                        "If already connected externally, this may be fine.",
                        file=sys.stderr,
                    )

    def close(self) -> None:
        for key in self.stage_order:
            state = self.states.get(key)
            if state is None:
                continue
            try:
                if self.use_connect:
                    yarp.Network.disconnect(state.remote_port, state.local_port)
            finally:
                state.port.close()

    def handle_signal(self, *_args) -> None:
        self.running = False

    def run(self) -> None:
        print("\nListening for messages. Press Ctrl+C to stop.\n")
        self._print_header()

        while self.running:
            changed = False

            for key in self.stage_order:
                state = self.states[key]
                bottle = state.port.read(False)  # non-blocking
                if bottle is None:
                    #print(f"unable to read key {key} from port {state.port.getName()}")
                    continue

                rx_now_monotonic = time.monotonic()
                rx_now_epoch = time.time()
                tx_time, stamp_count = self._extract_stamp(state.port)

                sample_time = self._select_sample_time(
                    rx_now_epoch=rx_now_epoch,
                    stamp_time=tx_time,
                )
                if sample_time is None:
                    # Message stamp requested but missing and fallback disabled.
                    continue

                state.msg_count += 1
                state.last_rx_monotonic = rx_now_monotonic
                state.last_tx_time = sample_time
                state.last_stamp_count = stamp_count
                changed = True

            if changed:
                self._print_snapshot()
            else:
                time.sleep(self.poll_s)

    @staticmethod
    def _extract_stamp(port: yarp.BufferedPortBottle) -> Tuple[Optional[float], Optional[int]]:
        stamp = yarp.Stamp()
        got = port.getEnvelope(stamp)
        if not got:
            return None, None

        tx_time = stamp.getTime()
        count = stamp.getCount()
        return float(tx_time), int(count)

    def _select_sample_time(self, rx_now_epoch: float, stamp_time: Optional[float]) -> Optional[float]:
        if self.time_source == "local":
            return rx_now_epoch

        # message_stamp mode
        if stamp_time is not None:
            return stamp_time

        if self.fallback_to_local_on_missing_stamp:
            return rx_now_epoch

        return None

    def _print_header(self) -> None:
        names = " | ".join([f"{self.stage_labels[k]:>17}" for k in self.stage_order])
        print(names)
        print("-" * len(names))

    def _print_snapshot(self) -> None:
        txs = [self.states[k].last_tx_time for k in self.stage_order]
        counts = [self.states[k].msg_count for k in self.stage_order]

        tx_str = " | ".join([
            f"{(f'{t:.6f}' if t is not None else '---'):>17}" for t in txs
        ])
        cnt_str = " | ".join([f"#{c:<16}" for c in counts])
        print(tx_str)
        print(cnt_str)

        # Adjacent deltas (stage_i - stage_(i-1)) in ms when both available.
        adj = []
        for i in range(1, len(self.stage_order)):
            a = txs[i - 1]
            b = txs[i]
            label = f"{self.stage_order[i-1]}->{self.stage_order[i]}"
            if a is None or b is None:
                adj.append(f"{label}: ---")
            else:
                adj.append(f"{label}: {abs((b - a) * 1000.0):.2f} ms")

        total = "---"
        if txs[0] is not None and txs[-1] is not None:
            total = f"{abs((txs[-1] - txs[0]) * 1000.0):.2f} ms"

        print("Δadj  " + (" | ".join(adj) if adj else "N/A (single stage)"))
        print(f"Δtotal {self.stage_order[0]}->{self.stage_order[-1]}: {total}")
        print()


def _required_string(cfg: dict, key: str) -> str:
    value = cfg.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid string config key: '{key}'")
    return value


def _resolve_stage_order(ports: Dict[str, str], data: dict) -> List[str]:
    configured_order = data.get("stage_order")
    if configured_order is None:
        default_present = [s for s in DEFAULT_STAGE_ORDER if s in ports]
        extras = [s for s in ports.keys() if s not in DEFAULT_STAGE_ORDER]
        stage_order = default_present + extras
    else:
        if not isinstance(configured_order, list) or not configured_order:
            raise ValueError("Config key 'stage_order' must be a non-empty list when provided")
        if not all(isinstance(s, str) and s.strip() for s in configured_order):
            raise ValueError("All entries in 'stage_order' must be non-empty strings")
        stage_order = configured_order

    missing = [s for s in stage_order if s not in ports]
    if missing:
        raise ValueError(
            f"Stages listed in 'stage_order' but missing in 'ports': {missing}"
        )

    if len(stage_order) < 2:
        raise ValueError("At least 2 stages are required to compute pipeline deltas")

    return stage_order


def _resolve_stage_labels(stage_order: List[str], data: dict) -> Dict[str, str]:
    labels_cfg = data.get("stage_labels", {})
    if not isinstance(labels_cfg, dict):
        raise ValueError("Config key 'stage_labels' must be an object")

    labels: Dict[str, str] = {}
    for stage in stage_order:
        candidate = labels_cfg.get(stage, DEFAULT_STAGE_LABELS.get(stage, stage))
        if not isinstance(candidate, str) or not candidate.strip():
            raise ValueError(f"Invalid label for stage '{stage}' in 'stage_labels'")
        labels[stage] = candidate
    return labels


def load_config() -> Tuple[List[str], Dict[str, str], Dict[str, str], float, bool, str, bool, Path]:
    config_path = Path(
        os.environ.get("AUDIO_PIPELINE_DEBUGGER_CONFIG", str(DEFAULT_CONFIG_PATH))
    )

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            "Create it from yarp_pipeline_timing_config.json and set your YARP ports.\n"
            "Optionally set AUDIO_PIPELINE_DEBUGGER_CONFIG to another file path."
        )

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in config file {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Config root must be a JSON object")

    ports = data.get("ports")
    if not isinstance(ports, dict):
        raise ValueError("Config key 'ports' must be an object")

    if not ports:
        raise ValueError("Config key 'ports' must contain at least one stage")

    port_map = {}
    for key, value in ports.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("All keys in 'ports' must be non-empty strings")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Port value for stage '{key}' must be a non-empty string")
        port_map[key] = value

    stage_order = _resolve_stage_order(port_map, data)
    stage_labels = _resolve_stage_labels(stage_order, data)

    poll_ms = data.get("poll_ms", 5.0)
    if not isinstance(poll_ms, (int, float)):
        raise ValueError("Config key 'poll_ms' must be numeric")

    auto_connect = data.get("auto_connect", True)
    if not isinstance(auto_connect, bool):
        raise ValueError("Config key 'auto_connect' must be boolean")

    time_source = data.get("time_source", "local")
    if not isinstance(time_source, str) or time_source not in {"local", "message_stamp"}:
        raise ValueError("Config key 'time_source' must be 'local' or 'message_stamp'")

    fallback_to_local_on_missing_stamp = data.get("fallback_to_local_on_missing_stamp", True)
    if not isinstance(fallback_to_local_on_missing_stamp, bool):
        raise ValueError("Config key 'fallback_to_local_on_missing_stamp' must be boolean")

    return (
        stage_order,
        stage_labels,
        port_map,
        float(poll_ms),
        auto_connect,
        time_source,
        fallback_to_local_on_missing_stamp,
        config_path,
    )


def main() -> int:
    try:
        (
            stage_order,
            stage_labels,
            port_map,
            poll_ms,
            auto_connect,
            time_source,
            fallback_to_local_on_missing_stamp,
            config_path,
        ) = load_config()
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    print(f"Using config: {config_path}")
    print(f"Configured stages: {' -> '.join(stage_order)}")
    print(f"Time source: {time_source}")

    yarp.Network.init()
    if not yarp.Network.checkNetwork():
        print("YARP server is not reachable. Is yarpserver running?", file=sys.stderr)
        yarp.Network.fini()
        return 2

    monitor: Optional[PipelineTimingMonitor] = None
    try:
        monitor = PipelineTimingMonitor(
            stage_order=stage_order,
            stage_labels=stage_labels,
            port_map=port_map,
            poll_s=max(poll_ms, 0.1) / 1000.0,
            use_connect=auto_connect,
            time_source=time_source,
            fallback_to_local_on_missing_stamp=fallback_to_local_on_missing_stamp,
        )

        signal.signal(signal.SIGINT, monitor.handle_signal)
        signal.signal(signal.SIGTERM, monitor.handle_signal)

        monitor.run()
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if monitor is not None:
            monitor.close()
        yarp.Network.fini()


if __name__ == "__main__":
    raise SystemExit(main())
