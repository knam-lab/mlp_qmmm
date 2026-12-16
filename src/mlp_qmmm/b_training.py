#!/usr/bin/env python3
"""Dense/static QM/MM trainer. Homogeneous QM composition and atom order."""
from __future__ import annotations
from mlp_qmmm._training.engine import train, cli
from mlp_qmmm.core.data import collate_static


def run(cfg: dict):
    return train(cfg, flex=False, collate_fn=collate_static)


def main():
    cli(run, flex=False)


if __name__ == "__main__":
    main()
