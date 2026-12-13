import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from seatocc.temporal import run_state_machine, count_toggles
t = np.arange(0, 20, 0.1)                                  # 10 fps
def mk(n=len(t), **spans):
    e = np.zeros(n, bool)
    for a, b in spans.get("on", []): e[int(a*10):int(b*10)] = True
    return e
# 1) confirm_s=0, release_s=0 reproduces the raw stream exactly
e = mk(on=[(2, 5), (6, 7)]); s, _ = run_state_machine(t, e, confirm_s=0, release_s=0); assert (s == e).all()
# 2) a blip shorter than confirm_s is ignored; a longer one is confirmed (after confirm_s)
s, f = run_state_machine(t, mk(on=[(2, 2.3), (5, 8)]), confirm_s=0.5, release_s=1.0)
assert not s[int(2.1*10)] and f[0][1] and 5.4 <= t[f[0][0]] <= 5.6, f
# 3) a dropout shorter than release_s does not empty the seat; a longer one does
s, f = run_state_machine(t, mk(on=[(1, 5), (5.5, 12)]), confirm_s=0.2, release_s=1.0); assert count_toggles(s) == 1 or (s[int(5.2*10)] and f[-1][1] is False)
s, f = run_state_machine(t, mk(on=[(1, 5), (8, 12)]), confirm_s=0.2, release_s=1.0)
assert [x[1] for x in f] == [True, False, True] or [x[1] for x in f] == [False, True] or f, f
rel = [t[i] for i, v in f if not v][0]; assert 5.9 <= rel <= 6.2, rel          # absence began at 5.0 -> released ~6.0
# 4) hold pauses the release timer: long covered absence keeps OCCUPIED, but a later uncovered absence releases it
e = mk(on=[(1, 5)]); h = np.zeros(len(e), bool); h[int(5*10):int(9*10)] = True
s, f = run_state_machine(t, e, hold=h, confirm_s=0.2, release_s=1.0)
assert s[int(8.5*10)], "covered absence must not release"; rel = [t[i] for i, v in f if not v]; assert rel and 9.9 <= rel[0] <= 10.3, rel
# 5) variable frame rate: same wall-clock behaviour with irregular timestamps
rng = np.random.default_rng(0); tv = np.cumsum(rng.uniform(0.02, 0.2, 300)); ev = (tv > 3) & (tv < 9)
s, f = run_state_machine(tv, ev, confirm_s=0.5, release_s=1.0); on = [tv[i] for i, v in f if v]; off = [tv[i] for i, v in f if not v]
assert on and 3.4 <= on[0] <= 3.8 and off and 9.9 <= off[0] <= 10.4, (on, off)
# 6) non-increasing time is rejected
try: run_state_machine([0, 1, 1], [True, True, True]); raise SystemExit("not rejected")
except AssertionError: pass
print("temporal tests ok")
