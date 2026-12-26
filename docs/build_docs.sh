#!/bin/bash
set -eo pipefail
set -x
echo "Building FlashInfer documentation..."

# Install flashinfer package first
echo "Installing FlashInfer package..."
pip install -e ..

make clean
# Sphinx 8.1 uses one process to resolve references and the rest to write HTML.
FLASHINFER_SPHINX_WRITE_JOBS="${SPHINX_JOBS:-3}" make SPHINXOPTS='-T -v' html

# Add RunLLM widget to generated HTML files
echo "Adding RunLLM widget to documentation..."
python3 wrap_run_llm.py

echo "Documentation build complete!"
