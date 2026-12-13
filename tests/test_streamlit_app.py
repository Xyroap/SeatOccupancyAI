"""Headless smoke test of the web UI (no browser, no uploads)."""
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../app/streamlit_app.py", default_timeout=300).run()
assert not at.exception, at.exception
assert any("NOT VALIDATED" in w.value for w in at.warning)
# load draft zones, run on 30 frames
[b for b in at.button if "draft restaurant" in b.label][0].click(); at.run()
assert not at.exception, at.exception
assert len(at.session_state["tables"]) == 4, at.session_state["tables"].keys()
[n for n in at.number_input if n.label.startswith('Limit to the first')][0].set_value(30).run()
[n for n in at.number_input if n.label == 'T1'][0].set_value(2).run()   # capacity of one table only: free seats must NOT be reported
[b for b in at.button if b.label.startswith("Count people")][0].click(); at.run()
assert not at.exception, at.exception
r = at.session_state["result"]; assert r and r["frames"] == 30 and set(r["final_counts"]) == {"T1", "T2", "T3", "T4"}, r
assert 'total_seats' not in r, 'free seats need a capacity for every table'
# a bad polygon is rejected
at.session_state["points"] = [[10, 10], [20, 20]]; at.run()
[b for b in at.button if b.label.startswith("Close polygon")][0].click(); at.run()
assert any("at least 3" in e.value for e in at.error), [e.value for e in at.error]
print("streamlit app smoke test ok")
