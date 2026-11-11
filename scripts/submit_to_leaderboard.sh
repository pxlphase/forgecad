#!/usr/bin/env bash
# ForgeCAD Studio v3.0 - Sphere Forge #1 Leaderboard Submission Script
#
# Usage:
#   ./scripts/submit_to_leaderboard.sh
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "============================================================"
echo "Sphere Forge #1: Live Leaderboard Submission Pipeline"
echo "============================================================"

# 1. Verify Submission Format
echo "[1/4] Running format validation tests..."
if [ -d ".venv" ]; then
    PYTHON=".venv/bin/python"
    PYTEST=".venv/bin/pytest"
else
    PYTHON="python3"
    PYTEST="pytest"
fi

$PYTEST tests/test_submission_format.py -v

# 2. Package and Verify Single Solids
echo "[2/4] Verifying single solids and creating ZIP deliverable..."
$PYTHON scripts/package_submission.py

# 3. Check for CI push requirements
echo "[3/4] Checking AWS & Competition credentials..."
if [ -f "artifacts/submission_outputs.zip" ]; then
    echo "[+] Deliverables packaged: artifacts/submission_outputs.zip"
fi

# Load team variables / secrets if available
if compgen -G "*.vars.env" >/dev/null; then
    VARS_FILE=$(compgen -G "*.vars.env" | head -n1)
    echo "[+] Sourcing $VARS_FILE"
    set -a; source "$VARS_FILE"; set +a
fi
if compgen -G "*.secrets.env" >/dev/null; then
    SECRETS_FILE=$(compgen -G "*.secrets.env" | head -n1)
    echo "[+] Sourcing $SECRETS_FILE"
    set -a; source "$SECRETS_FILE"; set +a
fi

if [[ -n "${AWS_REGION:-}" && -n "${ECR_REPOSITORY_URI:-}" && -n "${S3_SUBMISSION_URI:-}" ]]; then
    echo "[4/4] Triggering automated live submission to AWS ECR & S3..."
    bash .ci/push.sh
    echo "============================================================"
    echo "[+] SUBMISSION SUCCESSFUL! Check the live leaderboard in ~30s."
    echo "============================================================"
else
    echo "[4/4] AWS submission credentials (AWS_REGION, ECR_REPOSITORY_URI, S3_SUBMISSION_URI) not in environment."
    echo ""
    echo "To submit to the live leaderboard:"
    echo "1. Run with your team's variables loaded:"
    echo "   set -a; source <team>.vars.env; source <team>.secrets.env; set +a"
    echo "   ./scripts/submit_to_leaderboard.sh"
    echo ""
    echo "2. Or commit and push your branch to GitHub Actions:"
    echo "   git add artifacts/outputs/*.stp src/ scripts/"
    echo "   git commit -m 'feat: ForgeCAD Studio v3.0 submission outputs'"
    echo "   git push origin amin"
    echo "============================================================"
fi
