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
