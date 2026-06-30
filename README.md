# Federated Learning Hands-on with Flower

This source-code package is designed for an introductory federated learning lab using the Flower framework.
It includes a Jupyter notebook, standalone Python scripts, and multi-host IP configuration examples.

## 1. Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

## 2. Run the Jupyter Notebook

```bash
jupyter notebook notebooks/federated_learning_flower_ip_hands_on.ipynb
```

## 3. Single-Machine Federated Learning Simulation

This starts a Flower server in a background thread and launches multiple clients on the same machine.

```bash
python src/simulate_local.py --num-clients 3 --num-rounds 3
```

## 4. Multi-Host Communication via IP

### Server machine

Find the server IP address:

```bash
# macOS/Linux
ifconfig
# or
ip addr
```

Start the Flower server:

```bash
python src/server.py --host 0.0.0.0 --port 8081 --num-rounds 5 --min-clients 2
```

The server listens on all network interfaces using `0.0.0.0`. Clients connect using the server's LAN IP address.

### Client machine 1

```bash
python src/client.py --server-address 192.168.1.10:8081 --client-id 0 --num-clients 2
```

### Client machine 2

```bash
python src/client.py --server-address 192.168.1.10:8081 --client-id 1 --num-clients 2
```

Replace `192.168.1.10` with the real IP address of the server machine.

## 5. Firewall Checklist

- Make sure all machines are on the same network.
- Allow inbound TCP traffic on port `8080` on the server machine.
- Test connectivity from a client:

```bash
ping 192.168.1.10
nc -vz 192.168.1.10 8080
```

## 6. Important Teaching Notes

- In centralized learning, all data is collected on one machine.
- In federated learning, each client keeps its local data and only shares model updates.
- The server aggregates updates using FedAvg.
- Non-IID data means each client may have different label distributions, which usually makes FL harder.

## 7. Current Flower Deployment Style

For production-style deployment, recent Flower versions recommend using `ServerApp`, `ClientApp`, `SuperLink`, and `SuperNode`.
For classroom teaching, the direct server/client scripts in this package are simpler and make IP-based communication easier to observe.
