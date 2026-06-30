"""Flower server for multi-host federated learning.

Example:
    python src/server.py --host 0.0.0.0 --port 8080 --num-rounds 5 --min-clients 2
"""

import argparse
from typing import List, Tuple

import flwr as fl
from flwr.common import Metrics


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Aggregate client evaluation accuracy by number of examples."""
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {"accuracy": 0.0}
    weighted_accuracy = sum(num_examples * m.get("accuracy", 0.0) for num_examples, m in metrics) / total_examples
    return {"accuracy": weighted_accuracy}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num-rounds", type=int, default=3)
    parser.add_argument("--min-clients", type=int, default=2)
    args = parser.parse_args()

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=args.min_clients,
        min_available_clients=args.min_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    address = f"{args.host}:{args.port}"
    print(f"Starting Flower server on {address}")
    print("Clients should connect to SERVER_LAN_IP:%d" % args.port)

    fl.server.start_server(
        server_address=address,
        config=fl.server.ServerConfig(num_rounds=args.num_rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
