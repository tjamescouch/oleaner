from pathlib import Path
import shutil
import subprocess
import pytest

from annealer.anneal import check_invariants
from annealer.config import Config
from annealer.proof import LeanFile

NS_DIR = Path(__file__).resolve().parent.parent / "examples" / "navier_stokes"


def test_navier_stokes_roundtrip_and_invariants():
    cfg = Config.load(None)
    for p in sorted(NS_DIR.glob("*.lean")):
        src = p.read_text()
        assert "sorry" not in src
        parsed = LeanFile.parse(src)
        assert parsed.render() == src

    b2 = LeanFile.parse((NS_DIR / "NavierStokes2D_Enstrophy.lean").read_text())
    a2 = LeanFile.parse((NS_DIR / "NavierStokes2D_Enstrophy_annealed.lean").read_text())
    assert check_invariants(b2, a2, "navier_stokes_2d_enstrophy_balance", cfg) is None

    b3 = LeanFile.parse((NS_DIR / "NavierStokes3D_BKM_bloated.lean").read_text())
    a3 = LeanFile.parse((NS_DIR / "NavierStokes3D_BKM_annealed.lean").read_text())
    assert check_invariants(b3, a3, "navier_stokes_3d_bkm_no_blowup", cfg) is None


@pytest.mark.skipif(shutil.which("lean") is None and not (Path.home() / ".elan/bin/lean").exists(), reason="lean not installed")
def test_navier_stokes_lean4_kernel():
    lean_bin = shutil.which("lean") or str(Path.home() / ".elan/bin/lean")
    for name in ("NavierStokes2D_Enstrophy_annealed.lean", "NavierStokes3D_BKM_annealed.lean"):
        res = subprocess.run([lean_bin, str(NS_DIR / name)], capture_output=True, text=True, timeout=30)
        assert res.returncode == 0, res.stderr or res.stdout
