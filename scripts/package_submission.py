#!/usr/bin/env python3
"""Sphere Forge Hackathon Submission Packager (`scripts/package_submission.py`).

Verifies all 9 STEP files, checks single-solid validity, computes checksums,
and creates a clean ZIP archive ready for leaderboard submission.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import zipfile

import cadquery as cq
from OCP.BRepCheck import BRepCheck_Analyzer

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "artifacts" / "outputs"
ZIP_PATH = REPO_ROOT / "artifacts" / "submission_outputs.zip"


def verify_and_package() -> bool:
    print("=" * 60)
    print("Sphere Forge #1: Validating Submission Deliverables")
    print("=" * 60)

    all_valid = True
    manifest = []

    for i in range(1, 10):
        step_file = OUTPUTS_DIR / f"test_case_{i}.stp"
        if not step_file.is_file():
            print(f"[-] Missing: {step_file.name}")
            all_valid = False
            continue

        size_kb = step_file.stat().st_size / 1024.0
        h = hashlib.sha256(step_file.read_bytes()).hexdigest()[:12]

        try:
            shape = cq.importers.importStep(str(step_file)).val()
            solids = len(shape.Solids())
            is_valid = BRepCheck_Analyzer(shape.wrapped).IsValid()
            bb = shape.BoundingBox()
            bbox_str = f"({bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f}) mm"

            status = "PASS" if (solids == 1 and is_valid) else "FAIL"
            print(f"[{status}] {step_file.name:16} | Solids: {solids} | Valid: {is_valid} | Size: {size_kb:6.1f} KB | BBox: {bbox_str} | SHA: {h}")

            if solids != 1 or not is_valid:
                all_valid = False
            manifest.append(step_file)
        except Exception as e:
            print(f"[FAIL] {step_file.name:16} | Exception: {e}")
            all_valid = False

    if not all_valid:
        print("\n[!] Validation FAILED. Cannot package submission.")
        return False

    print("\n[+] Creating submission ZIP package...")
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in manifest:
            zf.write(f, arcname=f.name)

    print(f"[+] Successfully created: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB)")
    print("[+] All 9 parts verified: Single solid deliverable guarantee met.")
    return True


if __name__ == "__main__":
    success = verify_and_package()
    sys.exit(0 if success else 1)
