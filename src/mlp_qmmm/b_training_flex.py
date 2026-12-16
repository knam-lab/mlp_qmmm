#!/usr/bin/env python3
"""Packed QM/MM trainer. Heterogeneous QM and MM region sizes."""
from __future__ import annotations
from mlp_qmmm._training.engine import train, cli
from mlp_qmmm.core.data import collate_flex


def run(cfg: dict):
    return train(cfg, flex=True, collate_fn=collate_flex)


def main():
    cli(run, flex=True)


if __name__ == "__main__":
    main()
