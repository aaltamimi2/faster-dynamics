"""aa_hmr_top.py (KIRA): masses on the real DDAO topology, everything else untouched, and the cases it must refuse."""
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "src" / "aa_hmr_top.py"
DDAO = ROOT / ".work" / "aa_inputs" / "ddao" / "SURF74__q0__pH4p8-AA.top"

TOP = """[ defaults ]
1 2 yes 0.5 0.8333
[ atomtypes ]
C 12.011 0.0 A 0.35 0.3
H 1.008 0.0 A 0.25 0.1
OW 15.9994 0.0 A 0.315 0.6
HW 1.008 0.0 A 0.0 0.0
[ moleculetype ]
MOL 3
[ atoms ]
1 C 1 MOL C1 1 -0.3 12.011 ; carbon
2 H 1 MOL H1 2 0.1 1.008
3 H 1 MOL H2 3 0.1 1.008
4 H 1 MOL H3 4 0.1 1.008
[ bonds ]
1 2 1 0.109 300000
1 3 1 0.109 300000
1 4 1 0.109 300000
@EXTRA@
[ moleculetype ]
SOL 2
[ atoms ]
1 OW 1 SOL OW 1 -0.834 15.9994
2 HW 1 SOL HW1 2 0.417 1.008
3 HW 1 SOL HW2 3 0.417 1.008
[ settles ]
1 1 0.09572 0.15139
[ exclusions ]
1 2 3
2 1 3
3 1 2
[ system ]
test
[ molecules ]
MOL 2
SOL 5
"""


def run(tmp_path, text, *args, name="t"):
    d = tmp_path / name
    d.mkdir()
    (d / "a.top").write_text(text)
    p = subprocess.run([sys.executable, "-B", "-I", str(TOOL), "--top", str(d / "a.top"), "--out-dir", str(d / "out"),
                        *args], capture_output=True, text=True, timeout=60)
    return p, d / "out"


def masses(top):
    """Mass column of every [ atoms ] line, in file order."""
    out, sec = [], ""
    for ln in Path(top).read_text().splitlines():
        t = ln.split(";")[0].split()
        if t[:1] == ["["]:
            sec = t[1]
        elif sec == "atoms" and len(t) >= 8:
            out.append(Decimal(t[7]))
    return out


def test_factor_three_moves_mass_from_the_heavy_atom_only(tmp_path):
    p, out = run(tmp_path, TOP.replace("@EXTRA@", ""))
    assert p.returncode == 0, p.stderr
    assert masses(out / "a.top") == [Decimal(x) for x in ("5.963", "3.024", "3.024", "3.024", "11.9674", "3.024", "3.024")]
    old = TOP.replace("@EXTRA@", "").splitlines()
    new = (out / "a.top").read_text().splitlines()
    assert len(old) == len(new)
    changed = [(a, b) for a, b in zip(old, new) if a != b]
    assert len(changed) == 7
    for a, b in changed:  # only the mass differs, comments stay
        ta, tb = a.split(), b.split()
        assert ta[:7] == tb[:7] and ta[8:] == tb[8:]
    receipt = json.loads((out / "hmr_receipt.json").read_text())
    assert receipt["water"] == "repartitioned"


def test_options(tmp_path):
    p, out = run(tmp_path, TOP.replace("@EXTRA@", ""), "--no-hmr-water", name="nowater")
    assert p.returncode == 0 and masses(out / "a.top")[4:] == [Decimal("15.9994"), Decimal("1.008"), Decimal("1.008")]
    p, out = run(tmp_path, TOP.replace("@EXTRA@", ""), "--h-mass", "3.0", name="three")
    assert p.returncode == 0 and masses(out / "a.top")[0] == Decimal("12.011") - 3 * Decimal("1.992")
    p, _ = run(tmp_path, TOP.replace("@EXTRA@", ""), "--h-mass", "9", name="heavy")
    assert p.returncode == 2 and "between" in p.stderr


@pytest.mark.parametrize("old, new, why", [
    ("2 H 1 MOL H1 2 0.1 1.008", "2 H 1 MOL H1 2 0.1 3.024", "already repartitioned"),
    ("2 H 1 MOL H1 2 0.1 1.008", "2 H 1 MOL Q1 2 0.1 1.008", "light atom whose name is not a hydrogen"),
    ("1 C 1 MOL C1 1 -0.3 12.011", "1 C 1 MOL H9 1 -0.3 12.011", "heavy atom named like a hydrogen"),
    ("1 4 1 0.109 300000", "", "hydrogen without a bond"),
    ("1 4 1 0.109 300000", "1 4 1 0.109 300000\n2 4 1 0.15 300000", "hydrogen bonded twice"),
])
def test_unclear_topologies_are_refused(tmp_path, old, new, why):
    text = TOP.replace("@EXTRA@", "")
    assert text.count(old) == 1
    p, out = run(tmp_path, text.replace(old, new))
    assert p.returncode == 2 and "refused" in p.stderr, (why, p.stdout, p.stderr)
    assert not out.exists() or not any(out.iterdir()), why


@pytest.mark.parametrize("name, code", [("H2", 0), ("1H", 0), ("9HB", 0), ("Z2", 2), ("h2", 2), ("12H", 2), ("1h", 2)])
def test_hydrogen_names_follow_the_stock_rule(tmp_path, name, code):
    """pdbio.cpp is_hydrogen: H first, or exactly one digit and then H; the case counts. Light atoms with other names are refused."""
    old = "2 H 1 MOL H1 2 0.1 1.008"
    text = TOP.replace("@EXTRA@", "")
    assert text.count(old) == 1
    p, _ = run(tmp_path, text.replace(old, old.replace("H1", name)))
    assert p.returncode == code, p.stderr


def test_an_existing_folder_is_never_overwritten(tmp_path):
    p, out = run(tmp_path, TOP.replace("@EXTRA@", ""))
    assert p.returncode == 0
    before = (out / "a.top").read_bytes()
    p = subprocess.run([sys.executable, "-B", "-I", str(TOOL), "--top", str(out.parent / "a.top"), "--out-dir", str(out)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and (out / "a.top").read_bytes() == before


def test_real_ddao(tmp_path):
    if not DDAO.is_file():
        pytest.skip("DDAO inputs not staged")
    out = tmp_path / "ddao"
    p = subprocess.run([sys.executable, "-B", "-I", str(TOOL), "--top", str(DDAO), "--out-dir", str(out)],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    a, b = masses(DDAO.with_suffix(".itp")), masses(out / DDAO.with_suffix(".itp").name)
    assert len(a) == len(b) == 35 and sum(a) == sum(b) and sum(x != y for x, y in zip(a, b)) == 33
    assert b.count(Decimal("3.024")) == 22
    assert masses(out / "tip3p-AA.itp") == [Decimal("11.968"), Decimal("3.024"), Decimal("3.024")]
