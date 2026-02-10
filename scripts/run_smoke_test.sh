#!/bin/bash
# Run smoke tests to verify the installation

set -e

echo "========================================"
echo "Running GPT-2 PEFT Smoke Tests"
echo "========================================"
echo ""

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate || source venv/Scripts/activate
fi

# Run tests
echo "Running pytest..."
python -m pytest tests/test_smoke_train.py -v

echo ""
echo "========================================"
echo "Smoke tests completed!"
echo "========================================"