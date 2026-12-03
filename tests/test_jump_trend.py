"""Flight time by attempt for long jump sessions (webapp/static/jump-review.js jumpTrend)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / "webapp" / "static"


def trend(attempts):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = ("const fs = require('fs');"
              "const app = fs.readFileSync(process.argv[1], 'utf8'), jr = fs.readFileSync(process.argv[2], 'utf8');"
              "const fmt = (v, d = 1, unit = '') => (v === null || v === undefined || Number.isNaN(v)) ? '—' : `${Number(v).toFixed(d)}${unit}`;"
              "eval(app.match(/function sparkline[\\s\\S]*?\\n}\\n/)[0]);"
              "eval(jr.match(/function jumpTrend[\\s\\S]*?\\n}\\n/)[0]);"
              "console.log(JSON.stringify(jumpTrend(JSON.parse(process.argv[3]))));")
    out = subprocess.run([node, "-e", script, str(STATIC / "app.js"), str(STATIC / "jump-review.js"),
                          json.dumps(attempts)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def att(flight, bend=50.0):
    return {"metrics": {"flight_time_estimate_s": flight, "landing_bend_deg": bend}}


def test_short_sessions_have_no_trend():
    assert trend([att(0.5)] * 5) == ""
    assert trend([att(None)] * 4 + [att(0.5)] * 2) == ""            # too few measured


def test_falling_flight_time_is_summarised():
    flights = [0.53, 0.51, 0.50, None, 0.47, 0.45, 0.44, 0.43, 0.41]
    html = trend([att(f) for f in flights])
    assert "8 of 9 attempts measured" in html
    assert "first 2: 0.52 s on average, last 2: 0.42 s (-0.10 s)" in html
    assert html.count("<circle") == 8 + 9                              # flight (8 known) + bend (9)
