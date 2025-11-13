#!/bin/bash
# Fix vLLM coverage/numba compatibility issue
# This script downgrades coverage to a compatible version

echo "Fixing vLLM + numba + coverage compatibility issue..."

# Downgrade coverage to a version compatible with numba
pip install "coverage<7.6" --upgrade

echo "Fix applied. You can now run your evaluation."
echo ""
echo "To verify the fix:"
echo "  python -c 'from numba import jit; print(\"Success!\")'"
