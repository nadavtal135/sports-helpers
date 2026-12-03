"""Shooting over time: FG% per block of 10 counted shots (webapp/static/app.js shotBlocks)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "webapp" / "static" / "app.js"


def blocks(shots):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = ("const src = require('fs').readFileSync(process.argv[1], 'utf8');"
              "eval(src.match(/function shotBlocks[\\s\\S]*?\\n}\\n/)[0]);"
              "console.log(JSON.stringify(shotBlocks(JSON.parse(process.argv[2]))));")
    out = subprocess.run([node, "-e", script, str(APP), json.dumps(shots)], capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def test_short_sessions_get_no_table():
    assert blocks([{"release_s": i, "result": "make"} for i in range(19)]) == []


def test_blocks_of_ten_in_time_order_with_own_calls():
    shots = [{"release_s": 10.0 * i, "result": "make" if i % 2 else "miss"} for i in range(20)]
    shots += [{"release_s": 300.0, "result": "make", "added": True},                  # added by you
              {"release_s": 5.0, "result": "unknown", "counted": False},              # possible non-shot
              {"release_s": 6.0, "result": "miss", "counted": False, "reviewed": "miss"},   # marked: counts
              {"release_s": 7.0, "result": "not_a_shot"}]
    b = blocks(shots)
    assert [(x["first"], x["last"]) for x in b] == [(1, 10), (11, 22)]               # 2-shot tail joins
    assert (b[0]["makes"], b[0]["judged"]) == (4, 10)          # incl. the marked miss at 6 s
    assert (b[1]["makes"], b[1]["judged"]) == (7, 12) and b[1]["end"] == 300.0


def zones(shots):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = ("const src = require('fs').readFileSync(process.argv[1], 'utf8');"
              "eval(src.match(/function shotZones[\\s\\S]*?\\n}\\n/)[0]);"
              "console.log(JSON.stringify(shotZones(JSON.parse(process.argv[2]))));")
    out = subprocess.run([node, "-e", script, str(APP), json.dumps(shots)], capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def test_shots_by_estimated_distance():
    def shot(d, result, three=False, **kw):
        return {"distance_m_estimate": d, "three_point_estimate": three, "result": result, **kw}
    rows = zones([shot(2.0, "make"), shot(2.5, "miss"), shot(4.0, "make"), shot(6.0, "unknown"),
                  shot(7.5, "make", three=True), shot(None, "miss"),
                  shot(3.0, "make", added=True), shot(1.0, "make", counted=False)])
    assert [(z["name"], z["shots"], z["makes"], z["judged"]) for z in rows] == [
        ("Threes", 1, 1, 1), ("Under 3 m", 2, 1, 2), ("3–5 m", 1, 1, 1), ("5 m to the arc", 1, 0, 0),
        ("No court spot", 1, 0, 1)]


def form(shots):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = ("const src = require('fs').readFileSync(process.argv[1], 'utf8');"
              "eval(src.match(/function shotForm[\\s\\S]*?\\n}\\n/)[0]);"
              "console.log(JSON.stringify(shotForm(JSON.parse(process.argv[2]))));")
    out = subprocess.run([node, "-e", script, str(APP), json.dumps(shots)], capture_output=True,
                         text=True, check=True)
    return json.loads(out.stdout)


def test_form_compares_makes_and_misses():
    def shot(result, set_deg, rel_deg, motion, release, side_on=True):
        return {"result": result, "side_on": side_on, "elbow_set_projected_deg": set_deg,
                "elbow_release_projected_deg": rel_deg, "motion_s": motion, "release_s": release}
    shots = [shot("make", 80, 160, 1.0, 1.6), shot("make", 84, 164, 5.0, 5.6), shot("make", 82, 162, 9.0, 9.6),
             shot("miss", 70, 150, 13.0, 13.4), shot("miss", 72, 148, 17.0, 17.4),
             shot("unknown", 60, 140, 20.0, 20.5), shot("make", 90, 170, 25.0, 25.6, side_on=False)]
    rows = {r["label"]: r for r in form(shots)}
    assert rows["Elbow at release (°)"]["makes"] == 162 and rows["Elbow at release (°)"]["misses"] == 149
    assert rows["Elbow at set (°)"]["n"] == 5                       # unknown and front-on left out
    assert rows["Motion start to release (s)"]["makes"] == pytest.approx(0.6)
    assert rows["Motion start to release (s)"]["misses"] == pytest.approx(0.4)
    assert rows["Elbow at release (°)"]["spread"] > 0
    assert form(shots[:3]) == []                                    # fewer than 4 measured shots
