"""Shared utilities for the Flower federated learning hands-on lab."""

from collections import OrderedDict
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class SimpleCNN(nn.Module):
    """Small CNN for MNIST classification."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as a list of NumPy arrays for Flower."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Load Flower parameters into a PyTorch model."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def train_one_epoch(model: nn.Module, train_loader: DataLoader, device: torch.device) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    total_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)

    return total_loss / len(train_loader.dataset)


def evaluate(model: nn.Module, test_loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()

    accuracy = correct / len(test_loader.dataset)
    average_loss = total_loss / len(test_loader.dataset)
    return average_loss, accuracy


def load_partition(
    client_id: int,
    num_clients: int,
    batch_size: int = 32,
    iid: bool = True,
    max_train_samples: int = 12000,
    max_test_samples: int = 2000,
) -> Tuple[DataLoader, DataLoader]:
    """Load an MNIST partition for one client.

    Args:
        client_id: Client index, e.g. 0, 1, 2.
        num_clients: Total number of clients.
        batch_size: Mini-batch size.
        iid: If True, split sequentially after shuffling-like balanced order from MNIST.
             If False, sort by label before splitting to create label-skewed partitions.
        max_train_samples: Small subset size for fast classroom demos.
        max_test_samples: Small subset size for fast classroom demos.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_indices = list(range(min(max_train_samples, len(train_dataset))))
    test_indices = list(range(min(max_test_samples, len(test_dataset))))

    if not iid:
        train_indices = sorted(train_indices, key=lambda idx: train_dataset.targets[idx].item())

    # Split indices among clients
    train_partition = np.array_split(train_indices, num_clients)[client_id].tolist()
    test_partition = test_indices

    train_loader = DataLoader(Subset(train_dataset, train_partition), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(Subset(test_dataset, test_partition), batch_size=batch_size, shuffle=False)
    return train_loader, test_loader
