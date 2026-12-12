#!/usr/bin/env bash
set -e

echo "Initializing City Pulse Booking workspace..."
mkdir -p data scripts reports

if [ ! -d ".venv" ]; then
    python3 -m venv .venv
    echo "Virtual environment created at .venv"
fi

source .venv/bin/activate
pip install --upgrade pip
pip install -r requirement.txt

echo "Setup complete! Activate via: source .venv/bin/activate"
