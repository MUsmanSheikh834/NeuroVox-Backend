"""Standalone CLI entrypoint for Federated Multi-Hospital Simulation (FedAvg / FedProx)."""

from __future__ import annotations

import argparse
import json

from app.ml.federated_engine import simulate_federated_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NeuroVox Federated Multi-Hospital Simulation")
    parser.add_argument("--algorithm", choices=["fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--partition", choices=["non-iid", "iid"], default="non-iid")
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()

    report = simulate_federated_training(
        algorithm=args.algorithm,
        partition=args.partition,
        num_clients=args.clients,
        rounds=args.rounds,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
