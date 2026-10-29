"""Run every validation in sequence and print a consolidated summary.

Regenerates all headline numbers: Gard 2019 spatial CV + ablation, GGGOD CV +
cross-dataset transfer, GEOROC external inference, model comparison, and the
OZCHEM + Chappell-1999 gold-standard tests. Assumes the processed CSVs exist
(run scripts/download_gard2019.py and scripts/validate_gggod.py once first).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = [
    ("Gard 2019 (physics + spatial CV + ablation)", "validate_gard2019.py"),
    ("GGGOD (CV + cross-dataset transfer)", "validate_gggod.py"),
    ("GEOROC (external inference)", "validate_georoc.py"),
    ("Model comparison (XGB vs ensemble)", "compare_models.py"),
    ("OZCHEM + Chappell-1999 GOLD standard", "validate_ozchem_gold.py"),
]


def main() -> None:
    for title, script in SCRIPTS:
        path = ROOT / "scripts" / script
        if not path.exists():
            print(f"\n### SKIP {title} (missing {script})")
            continue
        print(f"\n{'#'*70}\n# {title}\n{'#'*70}")
        r = subprocess.run([sys.executable, str(path)], capture_output=True, text=True)
        # Print stdout only (validation scripts already summarise their results).
        print(r.stdout[-4000:] if r.stdout else "(no output)")
        if r.returncode != 0 and r.stderr:
            print("[stderr tail]", r.stderr[-500:])
    print("\nAll validations complete.")


if __name__ == "__main__":
    main()
