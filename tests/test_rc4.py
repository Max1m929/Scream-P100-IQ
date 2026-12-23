#!/usr/bin/env python3
"""CPU-only tests for the RC4 telemetry and thinking-budget prototype."""
import importlib.util
import os
import sys
import threading
import time as real_time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ["RC4_MODEL"]
os.environ["IQ_API_KEY"] = "x" * 32
sys.argv = ["m5n_server.py", "--port", "1", "--model", MODEL, "--engine", "x", "--tok", "x", "--ctx", "196608"]

spec = importlib.util.spec_from_file_location("m5n_server_test", ROOT / "engine-m5n" / "serve" / "m5n_server.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_parts():
    m.CONTROL = {m.EOS, m.T_TOOL_CALLS, m.T_ARGS, m.T_CALL_ID, m.T_THINK, m.T_THINK_END}
    m.token_bytes = lambda i: b"x"
    p = m.Parts()
    seq = [m.T_THINK, 100, 101, m.T_THINK_END, 300, 301, m.EOS]
    for t in seq:
        p.feed(t)
    assert p.telemetry == {"reasoning": 3, "answer": 2, "tool": 0, "control": 2}, p.telemetry
    assert p.reasoning_tokens == 2
    assert sum(p.telemetry.values()) == len(seq)
    p2 = m.Parts()
    seq2 = [m.T_TOOL_CALLS, 300, m.T_ARGS, 301, m.T_THINK_END]
    for t in seq2:
        p2.feed(t)
    assert p2.telemetry == {"reasoning": 0, "answer": 0, "tool": 4, "control": 1}, p2.telemetry
    assert p2.reasoning_tokens == 0 and sum(p2.telemetry.values()) == len(seq2)
    print("test_parts PASS")


def test_budget_parse():
    assert m.reasoning_budget_of({}, 8) is None
    assert m.reasoning_budget_of({"reasoning_budget": 0}, 8) == 0
    assert m.reasoning_budget_of({"reasoning_budget": 7}, 8) == 7
    for bad in (-1, 8, 9, True, "no"):
        try:
            m.reasoning_budget_of({"reasoning_budget": bad}, 8)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)
    print("test_budget_parse PASS")


class FakeEngine:
    def __init__(self, phases, reused, cache=None):
        self.phases = phases
        self.reused = reused
        self.cache = cache
        self.cmds = []
        self.phase = 0
        self.emitted = 0
        self.stop = False
        self.q = []
        self.toks = []
        self.maxes = []

    def send(self, cmd):
        self.cmds.append(cmd)
        if cmd == "STOP":
            self.stop = True
            return
        assert cmd.startswith("GEN "), cmd
        self.phase += 1
        self.emitted = 0
        self.stop = False
        self.maxes.append(int(cmd.split()[1]))
        self.toks = list(self.phases[self.phase - 1])
        if self.cache is None:
            resume = f"RESUME {self.reused[self.phase - 1]} {self.reused[self.phase - 1]} 0 1 10 {int(self.phase == 1)}"
        else:
            resume = "RESUME " + self.cache[self.phase - 1]
        self.q = [resume, "PP 13 13 1.0 1000"]

    def line(self, timeout):
        if self.stop:
            self.stop = False
            return f"DONE {self.emitted} 13 1.0 2.0 cancel 0 0 {self.reused[self.phase - 1]}"
        if self.q:
            return self.q.pop(0)
        if self.toks:
            self.emitted += 1
            return f"T {self.toks.pop(0)}"
        return f"DONE {self.emitted} 13 1.0 2.0 stop 0 0 {self.reused[self.phase - 1]}"


class Handler:
    def __init__(self):
        self.result = None
    def _send(self, code, obj):
        self.result = (code, obj)
    def _gone(self, streaming):
        return False
    def close_connection(self):
        pass


def setup_module(mod, engine):
    mod.STATE.update(ready=True, busy=False, requests=0, n_total=0, n_cache=0, n_done=0, n_decoded=0, t_start=0)
    mod.ENGINE = engine
    mod.LOCK = threading.Lock()
    mod.A.alias = "scream-iq"
    mod.A.ctx = 196608
    mod.CONTROL = {mod.EOS, mod.T_TOOL_CALLS, mod.T_ARGS, mod.T_CALL_ID, mod.T_THINK, mod.T_THINK_END}
    mod.take_images = lambda msgs: (msgs, [])
    mod.render = lambda *a, **k: "PROMPT"
    mod.prompt_ids = lambda text, pics: ([11, 12, 13], None, None)
    mod.token_bytes = lambda i: b"A" if i in (300, 301) else b"x"


def setup(engine):
    setup_module(m, engine)


def test_budget_chat():
    engine = FakeEngine([[m.T_THINK, 100, 101, m.T_THINK_END, 300, 301, m.EOS],
                         [300, 301, m.EOS]], [3, 6])
    setup(engine)
    h = Handler()
    assert m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
                        "temperature": 0, "reasoning_budget": 2}) is None
    code, res = h.result
    assert code == 200, (code, res)
    assert engine.maxes == [8, 5], engine.maxes
    assert engine.cmds[1] == "STOP", engine.cmds
    assert engine.cmds[2].split()[-1] == "11,12,13,34,100,101,35", engine.cmds
    assert res["choices"][0]["finish_reason"] == "stop"
    assert res["choices"][0]["message"]["content"] == "AA"
    assert res["choices"][0]["message"]["reasoning_content"] == "xx"
    assert res["usage"]["completion_tokens"] == 6
    assert res["usage"]["completion_tokens_details"] == {"reasoning": 3, "answer": 2, "tool": 0, "control": 1}
    assert res["timings"]["predicted_n"] == 6
    assert res["timings"]["forced_think_end"] == 1
    assert len(res["timings"]["phases"]) == 2
    assert res["timings"]["phases"][1]["finish"] == "stop"
    print("test_budget_chat PASS")


def test_no_budget_chat():
    engine = FakeEngine([[m.T_THINK, 100, m.T_THINK_END, 300, 301, m.EOS]], [3])
    setup(engine)
    h = Handler()
    m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0})
    code, res = h.result
    assert code == 200, (code, res)
    assert engine.maxes == [8] and len(engine.cmds) == 1
    assert res["usage"]["completion_tokens"] == 6
    assert sum(res["usage"]["completion_tokens_details"].values()) == 6
    assert res["timings"]["reasoning_budget"] is None and res["timings"]["forced_think_end"] == 0
    assert res["timings"]["phases"][0]["finish"] == "stop"
    assert res["timings"]["cache"][0]["restored"] == 3
    assert res["timings"]["cache"][0]["fallback"] is True
    assert res["timings"]["cache"][0]["matched"] == 3
    print("test_no_budget_chat PASS")


def test_zero_budget_chat():
    engine = FakeEngine([[m.T_THINK, 100, 101, m.T_THINK_END, 300, 301, m.EOS],
                         [300, 301, m.EOS]], [3, 4])
    setup(engine)
    h = Handler()
    m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
                 "temperature": 0, "reasoning_budget": 0})
    code, res = h.result
    assert code == 200, (code, res)
    assert engine.maxes == [8, 7], engine.maxes
    assert engine.cmds[2].split()[-1] == "11,12,13,34,35", engine.cmds
    assert res["choices"][0]["message"]["content"] == "AA"
    assert res["timings"]["forced_think_end"] == 1
    assert res["timings"]["tokens"] == {"reasoning": 1, "answer": 2, "tool": 0, "control": 1}
    assert sum(res["timings"]["tokens"].values()) == res["usage"]["completion_tokens"] == 4
    print("test_zero_budget_chat PASS")


class StreamHandler(Handler):
    def __init__(self):
        super().__init__()
        import io
        self.wfile = io.BytesIO()
        self.close_connection = False
        class Conn:
            def settimeout(self, t):
                pass
        self.connection = Conn()
    def send_response(self, code):
        self.code = code
    def send_header(self, k, v):
        pass
    def end_headers(self):
        pass


def test_stream_budget():
    import json
    engine = FakeEngine([[m.T_THINK, 100, 101, m.T_THINK_END, 300, 301, m.EOS],
                         [300, 301, m.EOS]], [3, 6])
    setup(engine)
    h = StreamHandler()
    m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8,
                 "temperature": 0, "reasoning_budget": 2, "stream": True})
    text = h.wfile.getvalue().decode("utf-8")
    events = [json.loads(line[6:]) for line in text.splitlines()
              if line.startswith("data: ") and line[6:] != "[DONE]"]
    assert any(e["choices"][0]["delta"].get("reasoning_content") == "x" for e in events)
    assert any(e["choices"][0]["delta"].get("content") == "A" for e in events)
    final = [e for e in events if "usage" in e][-1]
    assert final["usage"]["completion_tokens_details"] == {"reasoning": 3, "answer": 2, "tool": 0, "control": 1}
    assert final["timings"]["forced_think_end"] == 1
    assert "data: [DONE]" in text
    print("test_stream_budget PASS")


class Clock:
    def __init__(self, step=100.0, start=0.0):
        self.v = start
        self.step = step
    def monotonic(self):
        x = self.v
        self.v += self.step
        return x


def test_cache_and_timing():
    engine = FakeEngine([[m.T_THINK, 100, m.T_THINK_END, 300, 301, m.EOS]], [2], cache=["2 3 2 1 10 0"])
    setup(engine)
    clock = Clock(100.0, 0.0)
    m.time = types.SimpleNamespace(monotonic=clock.monotonic, time=real_time.time)
    h = Handler()
    m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0})
    code, res = h.result
    assert code == 200, (code, res)
    cache = res["timings"]["cache"][0]
    assert cache == {"restored": 2, "matched": 3, "snapshot_pos": 2, "snapshots_left": 1, "held": 10, "fallback": False}, cache
    tm = res["timings"]["token_ms"]
    assert tm == {"first_token": 100000.0, "first_reasoning": 100000.0, "first_visible": 400000.0, "reasoning_end": 300000.0}, tm
    assert res["timings"]["prompt_ms"] == res["timings"]["phases"][0]["prompt_ms"] == 1.0
    assert res["timings"]["predicted_ms"] == res["timings"]["phases"][0]["decode_ms"] == 2.0
    assert res["timings"]["phases"][0]["prompt_n"] == 1 and res["timings"]["phases"][0]["cache_n"] == 2
    engine = FakeEngine([[m.T_THINK, 100, m.T_THINK_END, 300, m.EOS]], [0], cache=["0 3 -1 0 10 1"])
    setup(engine)
    h = Handler()
    m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0})
    code, res = h.result
    assert code == 200, (code, res)
    assert res["timings"]["cache"][0] == {"restored": 0, "matched": 3, "snapshot_pos": -1, "snapshots_left": 0, "held": 10, "fallback": True}
    engine = FakeEngine([[m.T_THINK, 100, m.T_THINK_END, 300, m.EOS]], [3], cache=["3"])
    setup(engine)
    h = Handler()
    m.H.chat(h, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0})
    code, res = h.result
    assert code == 200
    assert res["timings"]["cache"][0] == {"restored": 3}
    m.time = real_time
    print("test_cache_and_timing PASS")


def load_baseline():
    os.environ["IQ_API_KEY"] = "x" * 32
    spec = importlib.util.spec_from_file_location("m5n_server_rc3_baseline", Path(__file__).with_name("m5n_server_rc3.py"))
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    return b


def test_diag_off_matches_rc3():
    global m
    b = load_baseline()
    tokens = [m.T_THINK, 100, 101, m.T_THINK_END, 300, 301, m.EOS]
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0}
    old_diag = m.DIAG
    try:
        m.DIAG = False
        clock = Clock(100.0, 0.0)
        eng1 = FakeEngine([tokens], [2], cache=["2"])
        setup_module(m, eng1)
        m.time = types.SimpleNamespace(monotonic=clock.monotonic, time=real_time.time)
        h1 = Handler()
        m.H.chat(h1, body)
        code1, r1 = h1.result
        clock2 = Clock(100.0, 0.0)
        eng2 = FakeEngine([tokens], [2], cache=["2"])
        setup_module(b, eng2)
        b.time = types.SimpleNamespace(monotonic=clock2.monotonic, time=real_time.time)
        h2 = Handler()
        b.H.chat(h2, body)
        code2, r2 = h2.result
        assert code1 == code2 == 200
        assert eng1.cmds == eng2.cmds, (eng1.cmds, eng2.cmds)
        assert r1["choices"] == r2["choices"]
        assert r1["usage"] == r2["usage"]
        assert r1["timings"] == r2["timings"]
        assert "completion_tokens_details" not in r1["usage"]
        assert "phases" not in r1["timings"] and "token_ms" not in r1["timings"]
        clock3 = Clock(10.0, 0.0)
        eng3 = FakeEngine([tokens], [2], cache=["2"])
        setup_module(m, eng3)
        m.time = types.SimpleNamespace(monotonic=clock3.monotonic, time=real_time.time)
        hs1 = StreamHandler()
        m.H.chat(hs1, {**body, "stream": True})
        clock4 = Clock(10.0, 0.0)
        eng4 = FakeEngine([tokens], [2], cache=["2"])
        setup_module(b, eng4)
        b.time = types.SimpleNamespace(monotonic=clock4.monotonic, time=real_time.time)
        hs2 = StreamHandler()
        b.H.chat(hs2, {**body, "stream": True})
        import json
        def norm(raw):
            out = []
            for line in raw.decode().splitlines():
                if line.startswith("data: ") and line[6:] != "[DONE]":
                    e = json.loads(line[6:]); out.append((e["choices"], e.get("usage"), e.get("timings")))
            return out
        assert norm(hs1.wfile.getvalue()) == norm(hs2.wfile.getvalue())
        assert eng3.cmds == eng4.cmds
        setup_module(m, FakeEngine([tokens], [2], cache=["2"]))
        hb = Handler()
        m.H.chat(hb, {**body, "reasoning_budget": 2})
        assert hb.result[0] == 400
        print("test_diag_off_matches_rc3 PASS")
    finally:
        m.DIAG = old_diag
        m.time = real_time


if __name__ == "__main__":
    test_parts()
    test_budget_parse()
    test_budget_chat()
    test_no_budget_chat()
    test_zero_budget_chat()
    test_stream_budget()
    test_cache_and_timing()
    test_diag_off_matches_rc3()
    print("ALL PASS")
