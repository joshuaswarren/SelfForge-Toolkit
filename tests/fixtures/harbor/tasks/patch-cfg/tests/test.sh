#!/bin/bash
set -u
mkdir -p /logs/verifier
python3 /tests/verify.py 2>&1 | tee /logs/verifier/verifier.log
exit 0
