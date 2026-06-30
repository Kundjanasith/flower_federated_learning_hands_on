"""Small network connectivity helper for the Flower hands-on lab.

Example:
    python src/network_test.py --server-ip 192.168.1.10 --port 8080
"""

import argparse
import socket


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-ip", type=str, required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(args.timeout)
    try:
        sock.connect((args.server_ip, args.port))
        print(f"SUCCESS: Can connect to {args.server_ip}:{args.port}")
    except OSError as exc:
        print(f"FAILED: Cannot connect to {args.server_ip}:{args.port}")
        print(f"Reason: {exc}")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
