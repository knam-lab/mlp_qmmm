#!/usr/bin/env bash
# Run from the extracted repository root after installing the wheel.
set -eu
test ! -e demo42 || { echo 'Use a fresh demo42 path' >&2; exit 1; }
python examples/make_demo.py --architecture eie-egnn-v04 --directory demo42
mlp-qmmm profile examples/agent/profile.yaml -o demo42/profile.json
mlp-qmmm recommend examples/agent/profile.yaml -o demo42/recommended.yaml
mlp-qmmm train demo42/config.yaml -o demo42/trained.json
mlp-qmmm predict examples/agent/probe.yaml -o demo42/prediction.json
mlp-qmmm validate examples/agent/probe.yaml -o demo42/validation.json
mlp-qmmm diagnose examples/agent/probe.yaml -o demo42/diagnosis.json
