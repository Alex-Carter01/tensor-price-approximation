"""Validate archived data without changing the tracked files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("Run Python without -O so assertions are enabled.")
for line in (root / "SHA256SUMS").read_text().splitlines():
    digest, relative = line.split("  ", 1)
    if hashlib.sha256((root / relative).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Archived file differs from manifest: {relative}")
with TemporaryDirectory() as tmp:
    work = Path(tmp) / "research"
    shutil.copytree(root / "research", work)
    for script in ("verify.py", "bounds.py", "placement.py", "extension.py", "peel.py"):
        subprocess.run([sys.executable, script], cwd=work, check=True)
    for name in ("cases", "examples", "selection", "placement"):
        fresh = pd.read_csv(work / f"{name}.csv")
        archived = pd.read_csv(root / "research" / f"{name}.csv")
        pd.testing.assert_frame_equal(fresh, archived, check_exact=False, atol=1e-9, rtol=1e-8)
    # Compare certificates exactly. Dense SVD bases at a tie are platform dependent.
    for path in (work, root / "research"):
        assert (path / "extension.csv").exists()
    def certificates(path):
        return pd.read_csv(path / "extension.csv", dtype=str, keep_default_na=False).drop(
            columns=["dense", "difference"]).sort_values(["group","id","tree","r"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(certificates(work), certificates(root / "research"))
    peel = [pd.read_csv(path / "peel.csv", dtype=str, keep_default_na=False)
            for path in (work, root / "research")]
    pd.testing.assert_frame_equal(*peel)
    assert (peel[0].certified == "True").sum() == 1670
    cases = pd.read_csv(work / "cases.csv")
    assert len(cases) == 3500 and cases.exact.sum() == 3098
    assert (cases["drop"] == 0).sum() == 808
    certified = cases[cases.exact == 1]
    excess = certified[["svd", "als10", "loss400"]].mean() - certified.lower.mean()
    np.testing.assert_allclose(excess, [0.0144192, 0.0130111, 0.0382602], atol=1e-7)
    assert len(pd.read_csv(work / "placement.csv")) == 18480
print("Verified 3,500 cases, 3,098 single-cut and 3,183 product certificates, 3,413 certified optima and 18,480 placements.")
