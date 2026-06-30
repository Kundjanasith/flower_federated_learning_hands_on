"""Single-machine Flower simulation.

This is the easiest first demo for a classroom because it does not require multiple machines.

Example:
    python src/simulate_local.py --num-clients 3 --num-rounds 3
"""

import argparse
import threading
import time
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
from flwr.common import Metrics

from client import MnistFlowerClient


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    total_examples = sum(num_examples for num_examples, _ in metrics)
    weighted_accuracy = sum(num_examples * m.get("accuracy", 0.0) for num_examples, m in metrics) / total_examples
    return {"accuracy": weighted_accuracy}


def start_server(num_rounds: int, min_clients: int, port: int) -> None:
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    fl.server.start_server(
        server_address=f"127.0.0.1:{port}",
        config=fl.server.ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
    )


def start_client(client_id: int, num_clients: int, port: int, non_iid: bool, batch_size: int) -> None:
    client = MnistFlowerClient(
        client_id=client_id,
        num_clients=num_clients,
        iid=not non_iid,
        batch_size=batch_size,
    )
    fl.client.start_numpy_client(server_address=f"127.0.0.1:{port}", client=client)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clients", type=int, default=3)
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--non-iid", action="store_true")
    args = parser.parse_args()

    server_thread = threading.Thread(
        target=start_server,
        args=(args.num_rounds, args.num_clients, args.port),
        daemon=True,
    )
    server_thread.start()
    time.sleep(3)

    client_threads = []
    for cid in range(args.num_clients):
        t = threading.Thread(
            target=start_client,
            args=(cid, args.num_clients, args.port, args.non_iid, args.batch_size),
            daemon=True,
        )
        t.start()
        client_threads.append(t)

    for t in client_threads:
        t.join()


if __name__ == "__main__":
    main()
