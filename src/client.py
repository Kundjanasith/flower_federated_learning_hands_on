"""Flower client for multi-host federated learning.

Example:
    python src/client.py --server-address 192.168.1.10:8080 --client-id 0 --num-clients 2
"""

import argparse
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np

from model_utils import (
    SimpleCNN,
    evaluate,
    get_device,
    get_parameters,
    load_partition,
    set_parameters,
    train_one_epoch,
)


class MnistFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id: int, num_clients: int, iid: bool, batch_size: int) -> None:
        self.client_id = client_id
        self.device = get_device()
        self.model = SimpleCNN().to(self.device)
        self.train_loader, self.test_loader = load_partition(
            client_id=client_id,
            num_clients=num_clients,
            batch_size=batch_size,
            iid=iid,
        )
        print(f"Client {client_id} using device: {self.device}")
        print(f"Client {client_id} train samples: {len(self.train_loader.dataset)}")

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        return get_parameters(self.model)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        set_parameters(self.model, parameters)
        loss = train_one_epoch(self.model, self.train_loader, self.device)
        return get_parameters(self.model), len(self.train_loader.dataset), {"train_loss": float(loss)}

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        set_parameters(self.model, parameters)
        loss, accuracy = evaluate(self.model, self.test_loader, self.device)
        return float(loss), len(self.test_loader.dataset), {"accuracy": float(accuracy)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-address", type=str, required=True, help="Example: 192.168.1.10:8080")
    parser.add_argument("--client-id", type=int, required=True, help="Client ID, e.g. 0, 1, 2")
    parser.add_argument("--num-clients", type=int, required=True, help="Total number of clients")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--non-iid", action="store_true", help="Use label-skewed non-IID partition")
    args = parser.parse_args()

    client = MnistFlowerClient(
        client_id=args.client_id,
        num_clients=args.num_clients,
        iid=not args.non_iid,
        batch_size=args.batch_size,
    )

    fl.client.start_client(server_address=args.server_address, client=client.to_client())


if __name__ == "__main__":
    main()
