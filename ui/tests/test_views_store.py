"""Saved views: json store per case, read-only fallback, rename / delete, names."""

import json
import os

import numpy as np
import pytest

from gpufv_ui.adapter.views_store import ViewError, ViewStore, clean_name, jsonable

VIEW = {"kind": "2d", "field": "Temperature", "plane": "zy", "index": np.int64(3), "range": (300.0, np.float64(2400.0)),
        "zoom": {"x": [10, 50], "y": [0, 100], "plane": "zy"}, "sel": None, "play": {"fps": 12, "loop": True}}


def store(tmp_path, **kw):
    case = tmp_path / "case"
    case.mkdir(exist_ok=True)
    return ViewStore(case, runtime_dir=tmp_path / "rt", **kw)


def test_clean_name():
    assert clean_name("  hot   pool ") == "hot pool"
    for bad in ("", "   ", "a/b", "a&b", "x" * 61, "q?"):
        with pytest.raises(ViewError):
            clean_name(bad)


def test_jsonable():
    v = jsonable({"a": np.float32(1.5), "b": (1, np.int64(2)), "c": float("nan"), "d": np.arange(2), "e": Exception})
    assert v["a"] == 1.5 and v["b"] == [1, 2] and v["c"] is None and v["d"] == [0, 1] and isinstance(v["e"], str)
    json.dumps(v)


def test_save_load_in_case(tmp_path):
    s = store(tmp_path)
    assert s.load() == {} and s.names() == []
    assert s.save("hot pool", VIEW) == "hot pool"
    assert s.path == s.case_path and s.case_path.is_file() and not s.fallback_path.exists()
    got = s.get("hot pool")
    assert got["index"] == 3 and got["range"] == [300.0, 2400.0] and got["play"]["fps"] == 12 and got["saved"]
    assert json.loads(s.case_path.read_text())["version"] == 1
    s.save("hot pool", {**VIEW, "field": "alpha.phase1"})                 # replaces
    assert s.get("hot pool")["field"] == "alpha.phase1" and s.names() == ["hot pool"]
    assert not list(s.case_path.parent.glob(".ui_views.*"))              # no temp files left


def test_readonly_goes_to_fallback_and_merges(tmp_path):
    s = store(tmp_path)
    s.save("in case", VIEW)
    ro = store(tmp_path, readonly=True)
    assert ro.path == ro.fallback_path
    ro.save("elsewhere", VIEW)
    assert ro.fallback_path.is_file() and ro.fallback_path.parent == tmp_path / "rt" / "views"
    assert sorted(ro.load()) == ["elsewhere", "in case"]                  # both files are read
    with pytest.raises(ViewError):                                        # the case's own view cannot be changed
        ro.delete("in case")
    with pytest.raises(ViewError):
        ro.save("in case", VIEW)
    assert ro.delete("elsewhere") and sorted(ro.load()) == ["in case"]
    # the case file was untouched by all this
    assert list(json.loads(s.case_path.read_text())["views"]) == ["in case"]


def test_unwritable_case_dir(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root can write anywhere")
    s = store(tmp_path)
    os.chmod(s.case, 0o555)
    try:
        s.save("v", VIEW)
        assert s.fallback_path.is_file() and not (s.case / "gpuFV").exists()
    finally:
        os.chmod(s.case, 0o755)


def test_rename_delete_and_errors(tmp_path):
    s = store(tmp_path)
    s.save("a", VIEW)
    s.save("b", VIEW)
    assert s.rename("a", "c") == "c" and sorted(s.load()) == ["b", "c"]
    with pytest.raises(ViewError):
        s.rename("c", "b")                                                # exists
    with pytest.raises(ViewError):
        s.rename("zzz", "q")
    assert s.rename("c", "c") == "c"                                      # same name: fine
    assert s.delete("b") and not s.delete("b") and list(s.load()) == ["c"]


def test_broken_file_is_ignored(tmp_path):
    s = store(tmp_path)
    s.case_path.parent.mkdir()
    s.case_path.write_text("{not json")
    assert s.load() == {}
    s.save("ok", VIEW)                                                    # a broken file is replaced
    assert list(s.load()) == ["ok"]
    s.case_path.write_text(json.dumps({"views": {"x": 3, "y": {"field": "T"}}}))
    assert list(s.load()) == ["y"]
