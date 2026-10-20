"""Setup > Materials, metal B: the files 'Add metal B' stages (NEW_FILE),
'Remove metal B' (DELETE_FILE with backup), the add -> remove round trip and
the page's column layout with and without metal B."""

import shutil
from pathlib import Path

import pytest

from conftest import FIX, make_case
from gpufv_ui.adapter import launcher as la
from gpufv_ui.adapter import metalb
from gpufv_ui.adapter.foamdict import DELETE_FILE, NEW_FILE, DeletedFile, DictEditError, FoamDict
from gpufv_ui.web import actions
from gpufv_ui.web.context import Ctx
from gpufv_ui.web.views_materials import MaterialsPage


def _case(tmp_path: Path, name: str = "mb") -> Path:
    c = make_case(tmp_path, name)
    shutil.copytree(FIX / "initial", c / "initial")
    (c / "constant" / "phaseProperties").write_bytes((FIX / "phaseProperties").read_bytes())
    (c / "constant" / "physicalProperties.phase2").write_bytes((FIX / "physicalProperties.phase2").read_bytes())
    (c / "0" / "alpha.phase1").write_bytes((FIX / "initial" / "alpha.phase1").read_bytes())
    return c


def _tree(case: Path) -> dict[str, bytes]:
    return {str(p.relative_to(case)): p.read_bytes() for p in sorted(case.rglob("*"))
            if p.is_file() and ".gpufv-ui" not in p.parts}


def _backup(case: Path, rel: str) -> list[Path]:
    return sorted((case / ".gpufv-ui" / "backups").glob(rel.replace("/", "_") + ".*"))


# -- templates -------------------------------------------------------------------

def test_templates(tmp_path, cfg):
    case = _case(tmp_path)
    st = metalb.stage_new(case, cfg)
    assert set(st.files) == {metalb.PROPS, f"initial/{metalb.ALPHA}", f"0/{metalb.ALPHA}"}
    props = FoamDict(st.files[metalb.PROPS])
    for k in metalb.REQUIRED:
        assert props.get(k) is not None, k                       # the fixture's metal A has every required entry
    assert props.get("rho") == "4500" and props.get("cpsolid") == "520.0"
    a = st.files[f"0/{metalb.ALPHA}"]
    assert "alpha.metalB" in a and "alpha.phase1" not in a and "uniform 1" not in a
    assert FoamDict(a).get("boundaryField/atmosphere/type") is not None or "boundaryField" in a


def test_stage_new_skips_existing(tmp_path, cfg):
    case = _case(tmp_path)
    (case / metalb.PROPS).write_text("rho 1;\n")
    (case / "0" / metalb.ALPHA).write_text("x")
    st = metalb.stage_new(case, cfg)
    assert metalb.PROPS not in st.files and f"0/{metalb.ALPHA}" not in st.files


# -- NEW_FILE / DELETE_FILE ------------------------------------------------------------

def test_new_file_apply(tmp_path, cfg):
    case = _case(tmp_path)
    st = metalb.stage_new(case, cfg)
    edits = [la.Edit(f, NEW_FILE, t) for f, t in st.files.items()] + [la.Edit(metalb.PROPS, "rho", "7850")]
    docs = la.apply_edits(case, edits, save=False)
    assert not (case / metalb.PROPS).exists()                   # a preview writes nothing
    assert docs[metalb.PROPS].get("rho") == "7850"              # line edits go on top of the new text
    la.apply_edits(case, edits)
    assert (case / metalb.PROPS).read_text().count("7850") == 1
    with pytest.raises(DictEditError, match="already exists"):
        la.apply_edits(case, [la.Edit(metalb.PROPS, NEW_FILE, "x")])


def test_delete_file_apply_and_refusals(tmp_path):
    case = _case(tmp_path)
    f = "constant/physicalProperties.phase2"
    keep = (case / f).read_bytes()
    docs = la.apply_edits(case, [la.Edit(f, DELETE_FILE, "")], save=False)
    d = docs[f]
    assert isinstance(d, DeletedFile) and d.changed
    assert d.diff(f).startswith(f"--- a/{f}\n+++ /dev/null\n") and "-FoamFile" in d.diff(f)
    assert (case / f).read_bytes() == keep                      # save=False: still there
    la.apply_edits(case, [la.Edit(f, DELETE_FILE, "")])
    assert not (case / f).exists()
    with pytest.raises(DictEditError, match="does not exist"):
        la.apply_edits(case, [la.Edit(f, DELETE_FILE, "")])
    assert la.apply_edits(case, [la.Edit(f, DELETE_FILE, "")], skip_missing=True) == {}
    g = "constant/phaseProperties"
    with pytest.raises(DictEditError, match="takes no other edit"):
        la.apply_edits(case, [la.Edit(g, DELETE_FILE, ""), la.Edit(g, "sigma", "2")])
    with pytest.raises(DictEditError, match="outside the case"):
        la.apply_edits(case, [la.Edit("../outside", DELETE_FILE, "")])
    assert (case / g).exists()


def test_delete_binary_file_is_shown_not_parsed(tmp_path):
    p = tmp_path / "alpha"
    p.write_bytes(b"FoamFile{format binary;}\nx nonuniform List<scalar> 2(\x00\x01\x02\x03\x04\x05\x06\x07"
                  b"\x08\x09\x0a\x0b\x0c\x0d\x0e\x0f)\n")
    d = DeletedFile(p)
    assert d.binary and "binary data" in d.diff("alpha")
    d.save()
    assert not p.exists()


def test_pending_text():
    assert actions.pending_text(metalb.PROPS, DELETE_FILE, "") == f"{metalb.PROPS} (delete file)"
    assert actions.pending_text(metalb.PROPS, DELETE_FILE, "", short=True) == "physicalProperties.metalB (delete file)"
    assert actions.pending_text(metalb.PROPS, NEW_FILE, "x", short=True) == "physicalProperties.metalB (new file)"


# -- add / remove --------------------------------------------------------------------------

def test_add_then_remove_staged_is_a_noop(tmp_path, cfg):
    case = _case(tmp_path)
    before = _tree(case)
    pending: dict = {}
    metalb.add(case, cfg, pending)
    assert metalb.is_on(case, pending) and (metalb.PROPS, NEW_FILE) in pending
    pending[(metalb.PROPS, "rho")] = "7850"                      # a typed value goes away with the file
    metalb.remove(case, pending)
    assert pending == {} and not metalb.is_on(case, pending)
    assert _tree(case) == before


def test_add_save_remove_save_round_trip(tmp_path, cfg):
    case = _case(tmp_path)
    before = _tree(case)
    pending: dict = {}
    metalb.add(case, cfg, pending)
    la.apply_edits(case, [la.Edit(f, p, v) for (f, p), v in pending.items()])
    assert (case / metalb.PROPS).exists() and (case / "0" / metalb.ALPHA).exists()
    assert metalb.alpha_files(case) == [f"initial/{metalb.ALPHA}", f"0/{metalb.ALPHA}"]
    pending = {}
    assert metalb.is_on(case, pending)
    staged = metalb.remove(case, pending)
    assert sorted(staged) == sorted([metalb.PROPS, f"initial/{metalb.ALPHA}", f"0/{metalb.ALPHA}"])
    assert not metalb.is_on(case, pending) and metalb.pending_deleted(pending) == set(staged)
    # an undo (Add while the removal is staged) leaves nothing pending
    metalb.add(case, cfg, pending)
    assert pending == {} and metalb.is_on(case, pending)
    metalb.remove(case, pending)
    la.apply_edits(case, [la.Edit(f, p, v) for (f, p), v in pending.items()])
    assert _tree(case) == before                                 # byte-identical to the start


def test_remove_keeps_alpha_when_asked(tmp_path, cfg):
    case = _case(tmp_path)
    pending: dict = {}
    metalb.add(case, cfg, pending)
    la.apply_edits(case, [la.Edit(f, p, v) for (f, p), v in pending.items()])
    pending = {}
    assert metalb.remove(case, pending, delete_alpha=False) == [metalb.PROPS]
    d = metalb.alpha_without_props(case, set(), props_removed=True, deleted=metalb.pending_deleted(pending))
    assert d is not None and "0/alpha.metalB" in d.help
    both = metalb.alpha_without_props(case, set(), props_removed=True,
                                      deleted={f"initial/{metalb.ALPHA}", f"0/{metalb.ALPHA}"})
    assert both is None


def test_new_run_skips_what_the_copy_lacks(tmp_path, cfg):
    case = _case(tmp_path, "src")
    pending: dict = {}
    metalb.add(case, cfg, pending)
    la.apply_edits(case, [la.Edit(f, p, v) for (f, p), v in pending.items()])
    (case / "0.001").mkdir()
    (case / "0.001" / "Temperature").write_text("x")
    (case / "0.001" / metalb.ALPHA).write_text("x")
    pending = {}
    metalb.remove(case, pending)                                 # deletes in initial/ and 0.001/
    assert (f"0.001/{metalb.ALPHA}", DELETE_FILE) in pending
    edits = [la.Edit(f, p, v) for (f, p), v in pending.items()]
    dest = tmp_path / "runs" / "copy"
    la.create_run(case, dest, cfg, start_time="0", edits=edits)  # 0.001/ is not copied: its deletion is skipped
    assert not (dest / metalb.PROPS).exists() and not (dest / "initial" / metalb.ALPHA).exists()
    assert (case / metalb.PROPS).exists()                        # the source is untouched


# -- the page ------------------------------------------------------------------------------------

def _page(cfg, case, pending=None) -> MaterialsPage:
    return MaterialsPage(Ctx(state=None, cfg=cfg, case=case, pending=pending if pending is not None else {}))


def test_page_without_and_with_metal_b(tmp_path, cfg):
    case = _case(tmp_path)
    p = _page(cfg, case)
    assert not p.b_on and len(p.phase_rels) == 2 and p.labels[0].startswith("Phase 1 (metal)")
    pending: dict = {}
    metalb.add(case, cfg, pending)
    p = _page(cfg, case, pending)                                # staged: read from the pending text
    assert p.b_on and p.phase_rels[1] == metalb.PROPS and p.labels[:2] == ["Phase 1 (metal A)", "Metal B"]
    assert p.src[metalb.PROPS].doc is not None and p.value(metalb.PROPS, "rho") == 4500.0
    pending[(metalb.PROPS, "rho")] = "7850"
    assert _page(cfg, case, pending).value(metalb.PROPS, "rho") == 7850.0
    la.apply_edits(case, [la.Edit(f, q, v) for (f, q), v in pending.items()])
    p = _page(cfg, case)                                         # on disk
    assert p.b_on and p.value(metalb.PROPS, "rho") == 7850.0
    p = _page(cfg, case, {(metalb.PROPS, DELETE_FILE): ""})      # removal staged
    assert not p.b_on and len(p.phase_rels) == 2


# -- the saving path (actions.review_and_save needs the UI: its backup rule is mirrored here) --------

def test_delete_backup_before_unlink(tmp_path):
    """review_and_save copies every changed file that exists, then calls save()."""
    case = _case(tmp_path)
    f = "constant/physicalProperties.phase2"
    docs = la.apply_edits(case, [la.Edit(f, DELETE_FILE, "")], save=False)
    bdir = case / ".gpufv-ui" / "backups"
    bdir.mkdir(parents=True)
    for rel, d in docs.items():
        if d.changed and (case / rel).exists():
            shutil.copy2(case / rel, bdir / f"{rel.replace('/', '_')}.stamp")
        d.save()
    assert not (case / f).exists()
    assert (bdir / "constant_physicalProperties.phase2.stamp").read_bytes() == (FIX / "physicalProperties.phase2").read_bytes()
