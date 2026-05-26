#!/bin/bash

set -euo pipefail

SIC_USER="dsbwl26_team013"
REMOTE="${SIC_USER}@conduit.hpc.uni-saarland.de"
REMOTE_BASE="~/data-science"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

echo "================================================"
echo " Cluster Code Update"
echo " Local  : $REPO_ROOT"
echo " Remote : $REMOTE:$REMOTE_BASE"
echo " Time   : $(date)"
echo "================================================"
echo ""

# Upload source files
echo "Uploading code"

# Create the remote directory in case it does not exist yet
ssh "${REMOTE}" "mkdir -p ${REMOTE_BASE}/code"

# Copy each .py file individually to skip __pycache__ and .pyc files
for f in "${REPO_ROOT}"/code/*.py; do
    echo "  -> $(basename "$f")"
    scp "$f" "${REMOTE}:${REMOTE_BASE}/code/"
done

echo ""

# Upload cluster scripts
echo "Uploading cluster scripts"

ssh "${REMOTE}" "mkdir -p ${REMOTE_BASE}/cluster"

for f in "${REPO_ROOT}"/cluster/*.sh "${REPO_ROOT}"/cluster/*.sub; do
    [ -f "$f" ] || continue   # skip if glob matches nothing
    echo "  -> $(basename "$f")"
    scp "$f" "${REMOTE}:${REMOTE_BASE}/cluster/"
done

# Make shell scripts executable
ssh "${REMOTE}" "chmod +x ${REMOTE_BASE}/cluster/*.sh"

echo ""
echo "================================================"
echo " Done! Next steps:"
echo "   ssh ${REMOTE}"
echo "   condor_submit ~/data-science/cluster/train_lstm_ae.sub"
echo "================================================"
