import json
import shutil

from gpufv_ui.adapter import events as ev


def make_session(tmp_path, fix):
    case = tmp_path / "case"
    s = case / "gpuFV" / "runs" / "20261014-112343"
    s.mkdir(parents=True)
    shutil.copy(fix / "events_excerpt.jsonl", s / "events.jsonl")
    shutil.copy(fix / "run.json", s / "run.json")
    return case, s


def test_summary_and_true_average(tmp_path, fix, cfg):
    case, s = make_session(tmp_path, fix)
    assert ev.latest_session(case, cfg) == s
    sm = ev.summarize(s, cfg)
    assert sm is not None
    assert sm.run_id == "20261014-112343"
    assert sm.end_time == 0.12
    assert sm.first_step is not None and sm.last_step is not None
    assert sm.last_step.steps_done > sm.first_step.steps_done
    lines = [json.loads(x) for x in (fix / "events_excerpt.jsonl").read_text().splitlines()]
    steps = [e for e in lines if e["type"] == "step"]
    want = (steps[-1]["wall_time"] - steps[0]["wall_time"]) / (steps[-1]["steps_done"] - steps[0]["steps_done"])
    assert abs(sm.avg_seconds_per_step - want) < 1e-12
    assert 0.01 < sm.avg_seconds_per_step < 10


def test_manifest_and_sampling(tmp_path, fix, cfg):
    case, s = make_session(tmp_path, fix)
    m = ev.read_manifest(s, cfg)
    assert m["case"]["end_time"] == 0.12 and m["engine"]["git"]
    samples = ev.sample_step_events(ev.events_path(s, cfg), 8)
    assert samples and all(samples[k].time < samples[k + 1].time for k in range(len(samples) - 1))


def test_tolerates_bad_lines_and_missing_files(tmp_path, cfg):
    case = tmp_path / "c"
    s = case / "gpuFV" / "runs" / "x"
    s.mkdir(parents=True)
    (s / "events.jsonl").write_text('not json\n{"type":"step"}\n{"type":"step","time":"bad"}\n'
                                    '{"type":"weird","foo":1}\n[1,2]\n{"type":"step","time":0.5,"steps_done":3}\n')
    sm = ev.summarize(s, cfg)
    assert sm is not None and sm.last_step.time == 0.5 and sm.avg_seconds_per_step is None
    assert ev.read_manifest(s, cfg) is None
    assert ev.summarize(tmp_path / "nothing", cfg) is None
    assert ev.latest_session(tmp_path / "nothing", cfg) is None
