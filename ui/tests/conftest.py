import sys
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(UI))

from gpufv_ui.config import load_config  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def fix() -> Path:
    return FIX


@pytest.fixture
def cfg(tmp_path):
    c = load_config(UI / "config.toml")
    # tests never touch the real roots
    c.data["roots"]["cases"] = [{"path": str(tmp_path / "runs"), "label": "runs"},
                                {"path": str(tmp_path / "ref"), "label": "ref", "readonly": True}]
    c.data["roots"]["new_runs_dir"] = str(tmp_path / "runs")
    c.data["protection"]["readonly_paths"] = [str(tmp_path / "protected")]
    c.data["reference"]["case"] = str(tmp_path / "ref" / "refcase")
    return c


def make_case(root: Path, name: str = "case", fix: Path = FIX, times: tuple[str, ...] = ("0",)) -> Path:
    d = root / name
    (d / "system").mkdir(parents=True)
    (d / "constant").mkdir()
    for f in ("controlDict", "fvSolution", "blockMeshDict"):
        (d / "system" / f).write_bytes((fix / f).read_bytes())
    (d / "constant" / "physicalProperties.phase1").write_bytes((fix / "physicalProperties.phase1").read_bytes())
    for t in times:
        (d / t).mkdir()
        (d / t / "Temperature").write_text("FoamFile{format ascii;class volScalarField;}\n"
                                           "internalField uniform 300;\nboundaryField{}\n")
    return d
