import random

from gpufv_ui.adapter.logparse import (LogParser, LogPatterns, LogTail, read_tail_lines, sample_steps,
                                       scan_markers)


def patterns(cfg) -> LogPatterns:
    p = LogPatterns(cfg.get("log.patterns"), cfg.get("log.header"))
    assert not p.bad
    return p


def parse_all(cfg, text: str) -> tuple[LogParser, list]:
    parser = LogParser(patterns(cfg), first_index=1)
    return parser, parser.feed(text.split("\n"))


def test_parses_the_excerpt(cfg, fix):
    text = (fix / "log_excerpt.log").read_text()
    parser, steps = parse_all(cfg, text)
    assert len(steps) == 31
    assert parser.header["pid"] == "2284"
    assert parser.header["run_id"] == "20261014-112343"
    assert "RTX 2000" in parser.header["gpu"]
    assert "single block 45 x 45 x 180" in parser.header["mesh"]
    assert parser.loop_starts == 1
    first, last = steps[0], steps[-1]
    assert first.time == 1.2e-12 and first.delta_t == 1.2e-12
    # the first step: p_rgh has 3 correctors, alpha 3 sub-cycles
    assert len(first.solves["p_rgh"]) == 3
    assert len(first.solves["alpha.phase1"]) == 3
    assert first.first_initial("p_rgh") == 1.0
    assert last.exec_time is not None and last.co_max is not None and last.ico_max is not None
    assert last.eps_iterations is not None and last.eps_iterations >= 1
    assert last.vol_fraction is not None and 0.6 < last.vol_fraction < 0.7
    assert last.alpha_max == 1.0
    assert last.cont_cumulative is not None
    # wall time per step comes from consecutive ExecutionTime lines
    assert all(s.wall_step is not None and 0 < s.wall_step < 5 for s in steps[2:])
    assert [s.index for s in steps] == list(range(1, 32))
    assert all(steps[k].time < steps[k + 1].time for k in range(len(steps) - 1))


def test_chunking_does_not_change_the_result(cfg, fix):
    text = (fix / "log_excerpt.log").read_text()
    _, whole = parse_all(cfg, text)
    lines = text.split("\n")
    parser = LogParser(patterns(cfg), first_index=1)
    got = []
    rnd = random.Random(1)
    i = 0
    while i < len(lines):
        n = rnd.randint(1, 200)
        got += parser.feed(lines[i:i + n])
        i += n
    assert [(s.time, s.exec_time, len(s.solves.get("Temperature", []))) for s in got] == \
           [(s.time, s.exec_time, len(s.solves.get("Temperature", []))) for s in whole]


def test_tolerates_garbage_and_flags_errors(cfg):
    lines = [
        "random text", "Time = notanumber", "", "\x00\x01 binary junk",
        "Courant Number mean: 0.1 max: 0.2", "deltaT = 1e-7", "Time = 0.001s",
        "GMG:  Solving for p_rgh, Initial residual = 0.5, Final residual = 1e-9, No Iterations 4",
        "Some new gpuFV line we have never seen = 42",
        "--> FOAM FATAL ERROR: something broke",
        "ExecutionTime = 10.5 s  ClockTime = 11 s",
        "--> FOAM Warning : odd",
        "End",
    ]
    parser = LogParser(patterns(cfg))
    steps = parser.feed(lines)
    assert len(steps) == 1 and steps[0].time == 0.001 and steps[0].co_max == 0.2
    assert steps[0].iterations("p_rgh") == 4
    kinds = [f.kind for f in parser.flagged]
    assert kinds == ["error", "warning"]
    assert parser.finished


def test_resume_restarts_execution_time(cfg):
    lines = ["Starting time loop", "Time = 1s", "ExecutionTime = 5 s  ClockTime = 5 s",
             "Time = 2s", "ExecutionTime = 6 s  ClockTime = 6 s",
             "Starting time loop", "Time = 3s", "ExecutionTime = 1 s  ClockTime = 1 s",
             "Time = 4s", "ExecutionTime = 1.5 s  ClockTime = 2 s"]
    parser = LogParser(patterns(cfg))
    s = parser.feed(lines)
    assert [x.segment for x in s] == [1, 1, 2, 2]
    assert s[1].wall_step == 1.0 and s[2].wall_step is None and s[3].wall_step == 0.5


def test_logtail_incremental_and_truncation(tmp_path):
    p = tmp_path / "log"
    p.write_text("a\nb\npart")
    t = LogTail(p, initial_tail_bytes=1000)
    assert t.read_new() == ["a", "b"]
    assert t.read_new() == []
    with open(p, "a") as f:
        f.write("ial\nc\n")
    assert t.read_new() == ["partial", "c"]
    p.write_text("new\n")          # truncated / replaced
    assert t.read_new() == ["new"]
    assert t.resets == 1


def test_logtail_starts_at_a_line_boundary(tmp_path):
    p = tmp_path / "log"
    p.write_text("".join(f"line {k}\n" for k in range(1000)))
    t = LogTail(p, initial_tail_bytes=100)
    lines = t.read_new()
    assert lines[-1] == "line 999"
    assert all(ln.startswith("line ") for ln in lines)
    assert t.start_offset > 0


def test_scan_markers_across_chunk_borders(tmp_path):
    p = tmp_path / "log"
    body = "header\nStarting time loop\n" + "".join(f"Time = {k}s\nx\n" for k in range(1, 501)) \
        + "Starting time loop\n" + "".join(f"Time = {k}s\n" for k in range(501, 701))
    p.write_text(body)
    size = p.stat().st_size
    for chunk in (7, 8, 13, 64, 1 << 20):
        s = scan_markers(p, size, b"\nTime = ", b"\nStarting time loop", chunk=chunk)
        assert s.steps == 700, chunk
        assert [b for _, b in s.loop_offsets] == [0, 500], chunk
    # end in the middle: only markers that end before it
    cut = body.index("Time = 101s")
    s = scan_markers(p, cut, b"\nTime = ", b"\nStarting time loop", chunk=16)
    assert s.steps == 100


def test_sample_steps_and_tail_lines(cfg, fix):
    p = fix / "log_excerpt.log"
    samples = sample_steps(p, 5, patterns(cfg))
    assert samples and all(s.exec_time is not None for s in samples)
    assert all(samples[k].time < samples[k + 1].time for k in range(len(samples) - 1))
    tail = read_tail_lines(p, 10)
    assert len(tail) == 10 and tail[-1].startswith("ExecutionTime")
