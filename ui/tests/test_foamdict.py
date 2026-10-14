import pytest

from gpufv_ui.adapter.foamdict import DictEditError, FoamDict, entry_comments, parse_entries


def load(fix, name):
    return FoamDict.from_file(fix / name)


def changed_lines(d: FoamDict) -> list[tuple[str, str]]:
    a = d.original.split("\n")
    b = d.text.split("\n")
    assert len(a) == len(b), "a value edit must not add or remove lines"
    return [(x, y) for x, y in zip(a, b) if x != y]


def test_reads_values(fix):
    d = load(fix, "fvSolution")
    assert d.get("solvers/p_rgh/tolerance") == "1e-12"
    assert d.get("solvers/p_rgh/solver") == "GAMG"
    assert d.get("MELTING/HS_velocity") == "0.04166666"
    assert d.get("MELTING/HS_lg") == "0.001"
    assert d.get("MELTING/focY") == "0.0165"
    assert d.get("PIMPLE/nCorrectors") == "3"
    # commented-out entries are not entries
    assert d.find("solvers/alpha.phase1.*/scAlpha") is None


def test_regex_key_and_macro_inheritance(fix):
    d = load(fix, "fvSolution")
    # "alpha.phase1.*" is matched like OpenFOAM does
    assert d.get("solvers/alpha.phase1/tolerance") == "1e-12"
    assert d.get("solvers/alpha.phase1/nAlphaSubCycles") == "3"
    # p_rghFinal { $p_rgh; relTol 0; }: tolerance comes from p_rgh
    lk = d.lookup("solvers/p_rghFinal/tolerance")
    assert lk is not None and lk.value == "1e-12" and lk.inherited_from == "$p_rgh"
    assert d.lookup("solvers/p_rghFinal/relTol").inherited_from is None
    assert d.get("solvers/TemperatureFinal/solver") == "PBiCGStab"


def test_set_preserves_every_other_byte(fix):
    d = load(fix, "fvSolution")
    d.set("MELTING/HS_velocity", "0.0416666667")
    assert changed_lines(d) == [("HS_velocity 0.04166666;", "HS_velocity 0.0416666667;")]
    d.set("MELTING/HS_lg", "0.002")
    # the trailing comment survives
    assert ("HS_lg 0.001;//0.0025;", "HS_lg 0.002;//0.0025;") in changed_lines(d)
    d.set("MELTING/Y_R", "0.25")
    assert "Y_R 0.25;//0.05; //Y_R->0 HS -> wider" in d.text
    d.set("MELTING/focY", "0.017")
    assert "focY\t0.017; //-0.08;//" in d.text


def test_fast_preset_equals_the_r05t9_sed_edit(fix):
    """build/full_r05t9.sh changed exactly two lines of p_rgh."""
    d = load(fix, "fvSolution")
    d.set("solvers/p_rgh/relTol", "0.05")
    d.set("solvers/p_rgh/tolerance", "1e-9")
    d.set("solvers/p_rghFinal/relTol", "0")      # already 0: no change
    assert changed_lines(d) == [
        ("        tolerance       1e-12;", "        tolerance       1e-9;"),
        ("        relTol          0;", "        relTol          0.05;"),
    ]
    # the edit happened inside p_rgh, not in the other solvers
    assert d.get("solvers/Temperature/tolerance") == "1e-12"
    assert d.get("solvers/p_rghFinal/tolerance") == "1e-9"   # inherited
    diff = d.diff("system/fvSolution").split("\n")
    assert len([x for x in diff if x.startswith("-") and not x.startswith("---")]) == 2
    assert len([x for x in diff if x.startswith("+") and not x.startswith("+++")]) == 2


def test_insert_missing_entry_into_its_block_only(fix):
    d = load(fix, "fvSolution")
    d.set("solvers/p_rghFinal/tolerance", "1e-10")
    assert d.get("solvers/p_rghFinal/tolerance") == "1e-10"
    assert d.lookup("solvers/p_rghFinal/tolerance").inherited_from is None
    assert d.get("solvers/p_rgh/tolerance") == "1e-12"
    added = [ln for ln in d.text.split("\n") if ln not in d.original.split("\n")]
    assert added == ["        tolerance       1e-10;"]


def test_controldict_edits(fix):
    d = load(fix, "controlDict")
    assert d.get("endTime") == "0.12"
    assert d.get("writeInterval") == "1.0e-3"
    d.set("endTime", "0.06")
    d.set("writeInterval", "5e-3")
    assert changed_lines(d) == [
        ("endTime         0.12;  // the beam leaves the domain", "endTime         0.06;  // the beam leaves the domain"),
        ("writeInterval   1.0e-3;", "writeInterval   5e-3;"),
    ]


def test_rejects_unsafe_values(fix):
    d = load(fix, "fvSolution")
    for bad in ["1; evil 2", "{", "", "1 // x", "1\n2"]:
        with pytest.raises(DictEditError):
            d.set("MELTING/HS_Q", bad)
    with pytest.raises(DictEditError):
        d.set("solvers/p_rgh", "1")          # a block
    with pytest.raises(DictEditError):
        d.set("NOSUCHBLOCK/x", "1")


def test_keys_with_parentheses_and_odd_input():
    text = """
divSchemes
{
    default         none;
    div(rhoPhi,U)   Gauss linear;
    "div\\(phi,alpha.*\\)"  Gauss vanLeer;
}
#include "something"
list ( (1 2 3) (4 5 6) );
broken {
"""
    d = FoamDict(text)
    assert d.get("divSchemes/div(rhoPhi,U)") == "Gauss linear"
    assert d.get("divSchemes/div(phi,alpha.phase1)") == "Gauss vanLeer"
    assert d.get("list") == "( (1 2 3) (4 5 6) )"
    # garbage never raises
    parse_entries("}}}; ; {{ \"unterminated")


def test_save_is_atomic_and_exact(fix, tmp_path):
    p = tmp_path / "fvSolution"
    p.write_bytes((fix / "fvSolution").read_bytes())
    d = FoamDict.from_file(p)
    d.set("MELTING/HS_Q", "750.0")
    d.save()
    a = (fix / "fvSolution").read_bytes()
    b = p.read_bytes()
    assert b == a.replace(b"HS_Q 700.0;", b"HS_Q 750.0;")
    assert not d.changed


def test_entry_comments(fix):
    c = entry_comments((fix / "physicalProperties.phase1").read_text())
    assert c["Tsolidus"] == "Solidus temperature [K]"
    assert c["cp"].startswith("Liquid specific heat capacity")
