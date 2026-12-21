"""Authorized native ceiling stages; no incumbent, training or registry writes."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import threading
import time

from chess_trainer.pointer_file import write_json_atomic
from chess_trainer.run_status import RunStatus

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/research/chess_native_reference/ceiling"
OUT = ROOT / "artifacts/native_ceiling"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_manifest(path):
    from chess_trainer.chess_native_ceiling_host import validate_execution_manifest
    validated = validate_execution_manifest(path)
    return {"manifest_sha256": validated["manifest_sha256"], "authorization_sha256":
            digest(DOCS / "execution_authorization.json")}


class NativeClient:
    """One request, no retries, no fallback; retain native-only latency."""
    def __init__(self, host, port, admission):
        self.host, self.port, self.admission = host, port, admission

    def request(self, payload):
        with socket.create_connection((self.host, self.port), timeout=30) as sock:
            sock.settimeout(30)
            sock.sendall(json.dumps(payload).encode() + b"\n")
            with sock.makefile("rb") as stream:
                raw = stream.readline(2_000_000)
            response = json.loads(raw)
        if response.get("error"):
            raise RuntimeError("native service rejected request: " + str(response["error"]))
        return response

    def __call__(self, board):
        self.admission()
        fen = board.fen(en_passant="fen")
        history = [move.uci() for move in board.move_stack]
        response = self.request({"fen": fen, "uci_history": history})
        if response.get("fen") != fen or response.get("uci_history") != history:
            raise RuntimeError("native service history mismatch")
        if "native_seconds" not in response:
            raise RuntimeError("native-only latency evidence missing")
        response["native_latency_seconds"] = response["native_seconds"]
        return response


def stage(mode, manifest, *, host="127.0.0.1", port=8765):
    from chess_trainer.chess_native_ceiling_games import run_calibration, run_candidate
    from chess_trainer.chess_native_ceiling_store import put_bytes

    identity = verify_manifest(manifest)
    OUT.mkdir(parents=True, exist_ok=True)
    run_id = "native-ceiling-" + mode
    writer = RunStatus(run_id, kind="eval", phase=mode,
                       total_steps=704 if mode == "calibration" else 512)
    start_path = OUT / f"{mode}.deadline.json"
    if not start_path.exists():
        write_json_atomic(str(start_path), {"started_at": time.time()})
    started = json.loads(start_path.read_text())["started_at"]
    lock = threading.Lock()
    stopped = threading.Event()
    done = 0

    def admission(*_):
        if stopped.is_set():
            raise RuntimeError("another game failed; stop new work")
        arm = os.environ.get("LANE_ARM_FILE")
        if arm and not Path(arm).exists():
            raise RuntimeError("arm removed; stop requested")
        if time.time() - started > 6 * 3600 and mode == "calibration":
            raise TimeoutError("calibration reached six-hour boundary")
        if mode == "candidate":
            from chess_trainer.chess_native_ceiling_host import authoritative_admission
            authoritative_admission()

    def sealed(record, path, _digest):
        nonlocal done
        receipt = put_bytes(Path(path).read_bytes(), "native-ceiling/" + mode)
        write_json_atomic(str(Path(path).with_suffix(".receipt.json")), receipt)
        with lock:
            done += 1
            writer.update(step=done, metrics={"sealed_new_games": done}, force=True)
            if done % 16 == 0:
                print(json.dumps({"phase": mode, "new_sealed": done,
                                  "elapsed_seconds": round(time.time() - started)}), flush=True)

    def heartbeat():
        while not stopped.wait(30):
            with lock:
                writer.update(phase=mode, force=True)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        if mode == "calibration":
            result = run_calibration(OUT / mode, identity, on_game_sealed=sealed,
                                     deadline_hook=admission, admission_hook=admission)
        else:
            from chess_trainer.chess_native_ceiling_host import validate_calibration_gate
            binding = json.loads(Path(manifest).read_text())
            gate_cal = validate_calibration_gate(binding)
            if digest(OUT / "calibration/completion.json") != gate_cal["calibration_completion_sha256"]:
                raise RuntimeError("calibration evidence changed after admission")
            admission()
            client = NativeClient(host, port, admission)
            attestation = client.request({"op": "attest"})
            gate_path = OUT / "gpu_gate.json"
            gate = json.loads(gate_path.read_text())
            if (not gate.get("passed") or not gate.get("rating_allowed")
                    or attestation.get("gate_hash") != gate.get("gate_hash")
                    or attestation.get("gate_file_sha256") != digest(gate_path)
                    or attestation.get("instrument_sha256")
                    != digest(ROOT / "chess_trainer/chess_native_ceiling_policy.py")):
                raise RuntimeError("broader native policy gate not passed")
            write_json_atomic(str(OUT / "candidate_attestation.json"), attestation)
            result = run_candidate(OUT / mode, {**identity, "attestation": attestation},
                                   candidate=client, on_game_sealed=sealed,
                                   deadline_hook=admission, admission_hook=admission)
        write_json_atomic(str(OUT / f"{mode}.complete.json"), result)
        receipt = put_bytes(json.dumps(result, sort_keys=True).encode(),
                            "native-ceiling/" + mode + "/completion")
        write_json_atomic(str(OUT / f"{mode}.complete.receipt.json"), receipt)
        writer.finish(**{"result": "complete"})
        return result
    except BaseException as exc:
        stopped.set()
        writer.fail(str(exc))
        raise
    finally:
        stopped.set()
        thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["calibration", "candidate"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    stage(args.mode, args.manifest, host=args.host, port=args.port)


if __name__ == "__main__":
    main()