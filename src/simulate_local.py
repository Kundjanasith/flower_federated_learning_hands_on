"""Single-machine Flower demo launcher.

This script starts one Flower server process and several Flower client processes
on the same computer. It intentionally uses separate OS processes instead of
Python threads because Flower/gRPC registers signal handlers, and Python allows
signal handlers only in the main thread.

Example:
    python src/simulate_local.py --num-clients 3 --num-rounds 3
    python src/simulate_local.py --num-clients 3 --num-rounds 3 --non-iid
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import List


def run_process(cmd: List[str]) -> subprocess.Popen:
    """Start a child process and stream output to the terminal."""
    print("\n$ " + " ".join(cmd), flush=True)
    return subprocess.Popen(cmd)


def terminate_processes(processes: List[subprocess.Popen]) -> None:
    """Terminate all child processes cleanly."""
    for p in processes:
        if p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass

    time.sleep(2)

    for p in processes:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--non-iid", action="store_true")
    parser.add_argument(
        "--startup-wait",
        type=float,
        default=5.0,
        help="Seconds to wait for the server before starting clients.",
    )
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    python = sys.executable
    server_address = f"127.0.0.1:{args.port}"

    processes: List[subprocess.Popen] = []

    server_cmd = [
        python,
        str(src_dir / "server.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--num-rounds",
        str(args.num_rounds),
        "--min-clients",
        str(args.num_clients),
    ]

    try:
        server_proc = run_process(server_cmd)
        processes.append(server_proc)

        print(f"\nWaiting {args.startup_wait} seconds for the server to start...", flush=True)
        time.sleep(args.startup_wait)

        for cid in range(args.num_clients):
            client_cmd = [
                python,
                str(src_dir / "client.py"),
                "--server-address",
                server_address,
                "--client-id",
                str(cid),
                "--num-clients",
                str(args.num_clients),
                "--batch-size",
                str(args.batch_size),
            ]
            if args.non_iid:
                client_cmd.append("--non-iid")
            processes.append(run_process(client_cmd))

        # Wait until all clients finish. The server usually exits after completing rounds.
        for p in processes[1:]:
            p.wait()

        # Give server a moment to exit by itself, then terminate if needed.
        time.sleep(2)
        if server_proc.poll() is None:
            server_proc.terminate()

    except KeyboardInterrupt:
        print("\nInterrupted. Stopping server and clients...", flush=True)
    finally:
        terminate_processes(processes)


if __name__ == "__main__":
    main()
