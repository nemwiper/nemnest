"""End to end: synthetic STLs are arranged through the MCP server (stdio) and
the command line, then distances are checked on the real, transformed geometry.
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from nemnest import cli, config as cfg, nest

GAP, EDGE, STEP = 2.0, 1.0, 45.0


def prism(poly, height):
    """Extrudes a polygon that is convex or star-shaped around its centroid."""
    poly = np.asarray(poly, dtype=np.float32)
    c = poly.mean(0)
    tris = []
    n = len(poly)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        tris.append([[*c, 0], [*b, 0], [*a, 0]])
        tris.append([[*c, height], [*a, height], [*b, height]])
        tris.append([[*a, 0], [*b, 0], [*b, height]])
        tris.append([[*a, 0], [*b, height], [*a, height]])
    return np.array(tris, dtype=np.float32)


def circle(r, n=48):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def make_models(folder: Path, rng: random.Random) -> int:
    count = 0

    def save(name, tris, offset=(0, 0, 0)):
        nonlocal count
        nest.save_stl(folder / f"{name}.stl", tris + np.array(offset, dtype=np.float32))
        count += 1

    for k in range(10):   # miniatures: round raft
        save(f"mini_{k:02d}", prism(circle(rng.uniform(11, 19)), rng.uniform(30, 60)),
             offset=(rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(0, 3)))
    for k in range(6):    # rectangular blocks
        w, d = rng.uniform(20, 55), rng.uniform(12, 30)
        save(f"box_{k:02d}", prism([(0, 0), (w, 0), (w, d), (0, d)], rng.uniform(10, 40)))
    for k in range(4):    # long thin parts (swords, spears)
        w = rng.uniform(90, 130)
        save(f"long_{k:02d}", prism([(0, 0), (w, 0), (w, 7), (0, 7)], 12))
    for k in range(4):    # L brackets: two prisms in the same file
        a, t = rng.uniform(35, 55), 10
        leg1 = prism([(0, 0), (a, 0), (a, t), (0, t)], 20)
        leg2 = prism([(0, 0), (t, 0), (t, a), (0, a)], 20)
        save(f"ell_{k:02d}", np.concatenate([leg1, leg2]))
    for k in range(4):    # triangles
        s = rng.uniform(30, 50)
        save(f"tri_{k:02d}", prism([(0, 0), (s, 0), (0, s)], 15))
    return count


class Client:
    def __init__(self, env):
        self.proc = subprocess.Popen([sys.executable, "-m", "nemnest", "mcp"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, encoding="utf-8", env=env)
        self.n = 0

    def call(self, method, params=None):
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        assert reply["id"] == self.n, reply
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def tool(self, name, arguments):
        res = self.call("tools/call", {"name": name, "arguments": arguments})
        assert not res["isError"], res["content"][0]["text"]
        return json.loads(res["content"][0]["text"])

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)


def measure_layout(layout, fine=0.25):
    """Smallest part-to-part and part-to-edge distances of a layout.json,
    measured on the geometry moved exactly as the plate STL is written.
    The raft band is dropped: rafts are allowed to overlap."""
    w, d, _h = layout["printer"]["size_mm"]
    raft = layout["settings"]["raft_height_mm"]
    gw, gh = int(math.ceil(w / fine)), int(math.ceil(d / fine))
    worst_gap, worst_edge = float("inf"), float("inf")
    for plate in layout["plates"]:
        masks = []
        for e in plate["parts"]:
            tris = nest.move_tris(e["file"], e["rotation_z_deg"], e["pivot_mm"], e["center_mm"], e["z_min_mm"])
            xy = tris[:, :, :2].astype(np.float64)
            lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
            worst_edge = min(worst_edge, lo[0] + w / 2, lo[1] + d / 2, w / 2 - hi[0], d / 2 - hi[1])
            body = xy[tris[:, :, 2].max(1) > raft] if raft > 0 else xy
            m, origin = nest.rasterize(body, fine)
            j0 = int(round((origin[0] + w / 2) / fine))
            i0 = int(round((origin[1] + d / 2) / fine))
            full = np.zeros((gh + 40, gw + 40), bool)   # 20 px margin
            full[i0 + 20:i0 + 20 + m.shape[0], j0 + 20:j0 + 20 + m.shape[1]] = m
            masks.append(full)
        for a in range(len(masks)):
            dist = ndimage.distance_transform_edt(~masks[a]) * fine
            for b in range(a + 1, len(masks)):
                worst_gap = min(worst_gap, float(dist[masks[b]].min()))
    return worst_gap, worst_edge


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    work = tmp_path_factory.mktemp("nemnest")
    models = work / "models"
    models.mkdir()
    count = make_models(models, random.Random(7))
    env = dict(os.environ, NEMNEST_CACHE=str(work / "cache"), NEMNEST_CONFIG=str(work / "config.json"))
    os.environ.update(NEMNEST_CACHE=env["NEMNEST_CACHE"], NEMNEST_CONFIG=env["NEMNEST_CONFIG"])
    return {"work": work, "models": models, "count": count, "env": env}


def test_printer_profiles():
    printers = cfg.list_printers()
    assert "elegoo-saturn-4-ultra-16k" in printers
    assert len(printers) > 30
    for pid, p in printers.items():
        assert len(p["size_mm"]) == 3 and p["size_mm"][0] >= p["size_mm"][1] > 0, pid
        assert p["id"] == pid and p["name"], pid
        if p.get("resolution_px"):
            assert len(p["resolution_px"]) == 2 and p["resolution_px"][0] > p["resolution_px"][1], pid
            pitch = [mm / px for mm, px in zip(p["size_mm"], p["resolution_px"])]
            assert all(0.012 < v < 0.06 for v in pitch), (pid, pitch)   # a typo in a size shows up here
        if not p.get("tested"):
            assert not p.get("formats") and not p.get("goo_profile"), pid   # arranging only
    assert cfg.resolve_printer("Elegoo Saturn 4 Ultra 16K")["id"] == "elegoo-saturn-4-ultra-16k"
    with pytest.raises(ValueError):
        cfg.resolve_printer("no-such-printer")


def test_mcp_arrange(workspace):
    models, n = workspace["models"], workspace["count"]
    client = Client(workspace["env"])
    info = client.call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                      "clientInfo": {"name": "test", "version": "0"}})
    assert info["serverInfo"]["name"] == "nemnest"
    tools = {t["name"] for t in client.call("tools/list")["tools"]}
    assert {"list_printers", "scan_folder", "arrange_plates", "export_plates", "slice_plates"} <= tools

    scan = client.tool("scan_folder", {"folder": str(models)})
    assert scan["count"] == n and all(m["fits"] for m in scan["models"])

    out = workspace["work"] / "plates_mcp"
    res = client.tool("arrange_plates", {"folder": str(models), "output_dir": str(out), "use_gpu": False,
                                         "gap_mm": GAP, "edge_margin_mm": EDGE, "rotation_step_deg": STEP})
    client.close()
    placed = sum(len(p["parts"]) for p in res["plates"])
    assert placed == n and not res["does_not_fit"] and not res["too_tall"]
    assert res["plates_count"] >= res["area_lower_bound"]
    for p in res["plates"]:
        flat = nest.load_stl(p["stl"]).reshape(-1, 3)
        lo, hi = flat.min(0), flat.max(0)
        assert abs(lo[2]) < 1e-3                       # everything sits on the plate
        w, d, h = res["printer"]["size_mm"]
        assert lo[0] >= -w / 2 and hi[0] <= w / 2 and lo[1] >= -d / 2 and hi[1] <= d / 2 and hi[2] <= h
        assert Path(p["preview"]).is_file()

    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    worst_gap, worst_edge = measure_layout(layout)
    assert worst_gap >= GAP - 0.75, "parts too close"   # 0.75 = tolerance of the check raster
    assert worst_edge >= EDGE - 1e-6, "part outside the edge margin"


def test_cli_arrange_and_export(workspace, capsys):
    out = workspace["work"] / "plates_cli"
    keep = out / "plate_01_notes.txt"
    out.mkdir()
    keep.write_text("mine")
    assert cli.main(["arrange", str(workspace["models"]), "-o", str(out), "--no-stl", "--cpu",
                     "--optimize-height", "--exclude", "long_*", "--time-limit", "30"]) == 0
    assert "plates" in capsys.readouterr().out
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert layout["placed"] == workspace["count"] - 4
    assert not list(out.glob("plate_*.stl")) and keep.is_file()   # unrelated files are left alone
    assert cli.main(["export", str(out), "--plates", "1"]) == 0
    assert (out / "plate_01.stl").is_file()
    assert cli.main(["scan", str(workspace["work"] / "missing")]) == 1


def test_untested_printer_is_arranging_only(workspace):
    from nemnest import server
    with pytest.raises(ValueError, match="arranging only"):
        server.tool_slice_plates({"plates_dir": str(workspace["work"] / "plates_mcp"), "printer": "elegoo-saturn-3-ultra"})
    scan = server.tool_scan_folder({"folder": str(workspace["models"]), "printer": "Phrozen Sonic Mini 8K"})
    assert scan["plate_area_mm2"] == pytest.approx(165 * 71.28, abs=0.1)


def test_slice_without_slicer_explains(workspace, monkeypatch):
    monkeypatch.delenv("NEMNEST_SLICER", raising=False)
    monkeypatch.setattr(cfg.shutil, "which", lambda name: None)
    from nemnest import server
    with pytest.raises(RuntimeError, match="mslicer"):
        server.tool_slice_plates({"plates_dir": str(workspace["work"] / "plates_mcp")})


def test_window_session_places_in_arrival_order(workspace):
    from nemnest import gui
    files = sorted(str(p) for p in workspace["models"].iterdir())
    s = gui.Session()
    s.add_files(files[:10])
    s.layout()
    first = [(it.label, it.plate, it.i, it.j) for it in s.placements]
    s.add_files(files[10:])
    s.layout()
    now = [(it.label, it.plate, it.i, it.j) for it in s.placements]
    assert now[:10] == first                                    # adding parts never moves earlier ones
    assert [it.label for it in s.placements] == s.labels()       # arrival order
    assert {it.theta for it in s.placements} == {0.0}            # unrotated
    plates = [it.plate for it in s.placements]
    assert plates == sorted(plates) and s.n_plates > 1           # a new plate only when the last is full
    assert s.render(0, 3.0).size[0] > 100
    in_order = s.n_plates
    s.layout(optimise=True, time_limit=20, gpu=False)
    assert s.n_plates <= in_order and len(s.placements) == len(files)
    out = workspace["work"] / "plates_gui"
    result = s.export(out)
    assert result["placed"] == len(files) and (out / "plate_01.stl").is_file()
    assert measure_layout(json.loads((out / "layout.json").read_text(encoding="utf-8")))[0] >= GAP - 0.75
    s.remove([0, 1])
    s.layout()
    assert len(s.placements) == len(files) - 2


def test_window_add_printer(workspace):
    from nemnest import gui
    profile = gui.save_printer("My Test Printer 8K", ["218.88", "122.88", "250"], ["7680", "4320"])
    assert profile["id"] == "my-test-printer-8k"
    assert cfg.resolve_printer("my-test-printer-8k")["size_mm"] == [218.88, 122.88, 250.0]
    with pytest.raises(ValueError):
        gui.save_printer("", [1, 2, 3])
    with pytest.raises(ValueError):
        gui.save_printer("bad", ["x", 2, 3])


def test_window_optimise_reports_progress_and_can_be_cancelled(workspace):
    from nemnest import gui
    s = gui.Session()
    s.add_folder(workspace["models"])
    s.layout()
    before = [(it.label, it.plate, it.i, it.j) for it in s.placements]
    seen = []
    s.layout(optimise=True, time_limit=20, gpu=False, progress=seen.append)
    fractions = [gui.progress_fraction(info) for info in seen]
    assert seen and all(0.0 <= f <= 1.0 for f in fractions) and seen[-1]["plates"] == s.n_plates
    assert s.optimised

    s.layout()                                   # back to arrival order

    def cancel(_info):
        raise gui.Cancelled()
    with pytest.raises(gui.Cancelled):
        s.layout(optimise=True, time_limit=20, gpu=False, progress=cancel)
    assert [(it.label, it.plate, it.i, it.j) for it in s.placements] == before and not s.optimised


def test_part_number_lands_on_the_part():
    ring = np.zeros((60, 80), bool)
    ring[5:55, 5:75] = True
    ring[15:45, 15:75] = False            # a horseshoe open to the right
    i, j = nest.label_anchor(ring)
    assert ring[i, j] and not ring[30, 40]   # the bounding-box centre is in the hole
    assert min(i, 59 - i, j, 79 - j) >= 5


def test_window_accepts_mixed_files_and_folders(workspace):
    from nemnest import gui
    models = workspace["models"]
    other = workspace["work"] / "notes.txt"
    other.write_text("not a model")
    one = sorted(models.glob("box_*.stl"))[0]
    s = gui.Session()
    added = s.add_paths([str(one), str(other), str(models), str(workspace["work"] / "missing.stl")])
    assert added == 1 + workspace["count"]        # the single file, then the whole folder; the rest ignored
    s.layout()
    assert len(s.placements) == added and sum(label.startswith(one.name) for label in s.labels()) == 2


def test_partial_plate_is_centered(workspace):
    """A plate that is not full sits in the middle of the plate, not in a
    corner; the shift keeps the distances between the parts."""
    files = sorted(workspace["models"].glob("*.stl"))[:3]
    printer = cfg.resolve_printer("elegoo-saturn-4-ultra-16k")
    w, d, _h = printer["size_mm"]

    def group_box(center):
        out = workspace["work"] / f"plates_center_{center}"
        nest.arrange(workspace["models"], out, printer, gap=GAP, edge=EDGE, files=files, write_stl=False,
                     gpu=False, time_limit=10, center=center)
        layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
        assert layout["plates_count"] == 1
        pts = np.concatenate([nest.move_tris(e["file"], e["rotation_z_deg"], e["pivot_mm"], e["center_mm"],
                                             e["z_min_mm"]).reshape(-1, 3)[:, :2]
                              for e in layout["plates"][0]["parts"]])
        return pts.min(0), pts.max(0), measure_layout(layout)

    lo, hi, (gap, edge) = group_box(True)
    mid = (lo + hi) / 2
    assert abs(mid[0]) < 1.0 and abs(mid[1]) < 1.0, mid        # group in the middle, within 1 mm
    assert gap >= GAP - 0.75 and edge >= EDGE - 1e-6
    lo0, hi0, (gap0, _e) = group_box(False)
    assert lo0[0] < lo[0] - 10                                   # without it, the group hugs one side
    assert np.allclose(hi0 - lo0, hi - lo, atol=1e-3)            # same group, only shifted


def test_gap_setting(workspace, capsys):
    """The gap is checked, remembered in the config, used by the window and
    by the command line, and the parts keep at least that distance."""
    for bad in (-1, 25, "abc"):
        with pytest.raises(ValueError):
            cfg.check_gap(bad)
    assert cfg.check_gap("1,5") == 1.5
    from nemnest import gui
    assert cli.main(["config", "--gap", "4"]) == 0
    assert cfg.load_config()["gap_mm"] == 4.0
    s = gui.Session()
    assert s.gap == 4.0                                          # the window starts from the config
    s.add_files(sorted(str(p) for p in workspace["models"].iterdir())[:8])
    assert not s.set_gap("4") and s.set_gap(3) and cfg.load_config()["gap_mm"] == 3.0
    s.layout(optimise=True, time_limit=10, gpu=False)
    out = workspace["work"] / "plates_gap_window"
    s.export(out)
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert layout["settings"]["gap_mm"] == 3.0 and measure_layout(layout)[0] >= 3.0 - 0.75
    out = workspace["work"] / "plates_gap_cli"
    assert cli.main(["arrange", str(workspace["models"]), "-o", str(out), "--no-stl", "--cpu",
                     "--time-limit", "10"]) == 0                 # no --gap: the config value
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    assert layout["settings"]["gap_mm"] == 3.0 and measure_layout(layout)[0] >= 3.0 - 0.75
    cfg.save_config({"gap_mm": 2.0})
    capsys.readouterr()


def test_resin_profiles_and_slicing_priority(workspace):
    from nemnest import server
    resin = cfg.save_resin("Test Clear Blue 50 um", {"layer_height_mm": "0,05", "exposure_time_s": "3",
                                                     "first_layers": "5", "first_exposure_time_s": 35,
                                                     "transition_layers": 0, "wait_before_cure_s": "",
                                                     "lift_speed_mm_min": None},
                           brand="Elegoo", color="Clear Blue", extras={"bottle_price": "38,87", "currency": "EUR"})
    assert resin["id"] == "test-clear-blue-50-um"
    assert resin["settings"] == {"layer_height_mm": 0.05, "exposure_time_s": 3.0, "first_layers": 5,
                                 "first_exposure_time_s": 35.0, "transition_layers": 0}   # empty ones left out
    assert resin["bottle_price"] == 38.87 and cfg.resolve_resin("Test Clear Blue 50 um")["brand"] == "Elegoo"
    assert any(r["id"] == resin["id"] for r in server.tool_list_resins({})["resins"])

    printer = cfg.resolve_printer("elegoo-saturn-4-ultra-16k")
    config = cfg.load_config()
    plain = cfg.slice_settings(printer, None, config)
    assert plain["exposure_time_s"] == 2.2 and plain["wait_before_cure_s"] == 1.2
    with_resin = cfg.slice_settings(printer, resin, config)
    assert with_resin["exposure_time_s"] == 3.0 and with_resin["first_exposure_time_s"] == 35.0
    assert with_resin["wait_before_cure_s"] == 1.2                 # not in the resin: printer default kept
    assert cfg.slice_settings(printer, resin, config, {"exposure_time_s": 2.5})["exposure_time_s"] == 2.5

    with pytest.raises(ValueError, match="already"):
        cfg.save_resin("test clear blue 50 um", {})
    with pytest.raises(ValueError, match="number"):
        cfg.save_resin("Broken", {"exposure_time_s": "three"})
    with pytest.raises(ValueError, match="whole"):
        cfg.save_resin("Broken", {"first_layers": "2.5"})
    renamed = cfg.save_resin("Test Clear Blue", resin["settings"], replace_id=resin["id"])
    assert renamed["id"] == "test-clear-blue" and resin["id"] not in cfg.list_resins()
    cfg.delete_resin("test-clear-blue")
    assert "test-clear-blue" not in cfg.list_resins()
    with pytest.raises(ValueError):
        cfg.resolve_resin("test-clear-blue")
    assert cfg.resolve_resin(None, {"resin": None}) is None


def test_printers_can_be_edited_and_deleted(workspace):
    mars = cfg.resolve_printer("Elegoo Mars 2")
    assert mars["size_mm"] == [130.56, 82.62, 150.0] and mars["resolution_px"] == [2560, 1620]
    made = cfg.save_printer("Shop Printer", ["200", "120,5", "240"], ["", ""])
    assert made["id"] == "shop-printer" and made["size_mm"] == [200.0, 120.5, 240.0] and "resolution_px" not in made
    edited = cfg.save_printer("Shop Printer", [201, 120.5, 240], ["7680", "4320"], slice_format="ctb",
                              replace_id="shop-printer")
    assert edited["id"] == "shop-printer" and edited["formats"] == ["ctb"] and edited["resolution_px"] == [7680, 4320]
    renamed = cfg.save_printer("Shop Printer 2", [201, 120.5, 240], ["7680", "4320"], replace_id="shop-printer")
    assert renamed["id"] == "shop-printer-2" and renamed["formats"] == ["ctb"]      # kept from before
    assert "shop-printer" not in cfg.list_printers()
    assert cfg.delete_printer("shop-printer-2") == "deleted"
    with pytest.raises(ValueError, match="already"):
        cfg.save_printer("Elegoo Mars 2", [1, 1, 1])
    with pytest.raises(ValueError, match="both"):
        cfg.save_printer("Half", [1, 1, 1], ["100", ""])

    # editing a built-in stores the user's own copy under the same id; deleting it restores the original
    mine = cfg.save_printer("Elegoo Mars 2", [130, 82, 150], [2560, 1620], replace_id="elegoo-mars-2")
    assert mine["id"] == "elegoo-mars-2" and cfg.resolve_printer("elegoo-mars-2")["size_mm"] == [130.0, 82.0, 150.0]
    assert cfg.list_printers()["elegoo-mars-2"]["source"] != "built-in"
    assert cfg.delete_printer("elegoo-mars-2") == "restored"
    assert cfg.resolve_printer("elegoo-mars-2")["size_mm"] == [130.56, 82.62, 150.0]
    with pytest.raises(ValueError, match="Built-in"):
        cfg.delete_printer("elegoo-mars-2")

    # a tested profile whose plate is changed is no longer the verified machine
    saturn = cfg.resolve_printer("elegoo-saturn-4-ultra-16k")
    changed = cfg.save_printer(saturn["name"], [210, 118, 220], saturn["resolution_px"], replace_id=saturn["id"])
    assert changed["tested"] is False
    cfg.delete_printer(saturn["id"])
    assert cfg.resolve_printer(saturn["id"])["tested"] is True


def test_window_session_remembers_the_resin(workspace):
    from nemnest import gui
    resin = cfg.save_resin("Session Resin", {"exposure_time_s": 2.8})
    s = gui.Session()
    assert s.resin is None
    s.set_resin(resin["id"])
    assert gui.Session().resin["name"] == "Session Resin"        # remembered for next time
    s.set_printer("elegoo-mars-2")
    assert s.resin is None                                        # ... but only for the printer it was chosen on
    s.set_printer("elegoo-saturn-4-ultra-16k")
    assert s.resin["name"] == "Session Resin"
    from nemnest import server
    assert cfg.resolve_resin(None, cfg.load_config(), "elegoo-mars-2") is None
    cfg.delete_resin(resin["id"])
    assert gui.Session().resin is None                            # a deleted profile is not an error
    s.set_resin(None)
    assert cfg.load_config()["resin_by_printer"]["elegoo-saturn-4-ultra-16k"] is None


def test_part_that_only_fits_turned_is_turned_not_refused(workspace, tmp_path):
    """A bar a little too deep for the plate as it is, but fine when turned a few degrees."""
    from nemnest import gui, server
    plate = [100.0, 60.0, 100.0]
    folder = tmp_path / "turn"
    folder.mkdir()
    a = math.radians(40)                              # a 70 x 8 mm bar lying at 40 degrees: 58.8 x 51.1 mm box
    c, s_ = math.cos(a), math.sin(a)
    bar = [(x * c - y * s_, x * s_ + y * c) for x, y in ((0, 0), (70, 0), (70, 8), (0, 8))]
    nest.save_stl(folder / "bar.stl", prism(bar, 10))
    wide = [(0, 0), (99.4, 0), (99.4, 20), (0, 20)]   # fits only flush, and only as it is
    nest.save_stl(folder / "wide.stl", prism(wide, 10))
    steep = math.radians(80)                          # the same bar at 80 degrees is 20 x 70.3 mm: too deep
    c, s_ = math.cos(steep), math.sin(steep)
    nest.save_stl(folder / "steep.stl", prism([(x * c - y * s_, x * s_ + y * c) for x, y in ((0, 0), (70, 0), (70, 8), (0, 8))], 10))
    nest.save_stl(folder / "diag.stl", prism([(0, 0), (105, 0), (105, 4), (0, 4)], 10))   # longer than the plate: only fits across
    huge = [(0, 0), (150, 0), (150, 80), (0, 80)]
    nest.save_stl(folder / "huge.stl", prism(huge, 10))

    scan = {m["name"]: m for m in server.tool_scan_folder({"folder": str(folder), "plate_size_mm": plate})["models"]}
    assert scan["bar.stl"]["fits"] and "fits_turned_by_deg" not in scan["bar.stl"]
    assert scan["steep.stl"]["fits"]
    assert scan["diag.stl"]["fits"] and 10 < abs(scan["diag.stl"]["fits_turned_by_deg"]) < 40
    assert not scan["huge.stl"]["fits"]

    out = tmp_path / "turn_out"
    res = server.tool_arrange_plates({"folder": str(folder), "output_dir": str(out), "plate_size_mm": plate,
                                      "rotation_step_deg": 0, "use_gpu": False, "write_stl": False})
    assert [u["name"] for u in res["does_not_fit"]] == ["huge.stl"]
    turned = {t["name"]: t["rotation_z_deg"] for t in res["turned_to_fit"]}
    assert set(turned) == {"steep.stl", "diag.stl"} and all(0 < abs(v) <= 45 for v in turned.values())
    angles = {e["name"]: e["rotation_z_deg"] for p in res["plates"] for e in p["parts"]}
    assert angles["bar.stl"] == 0 and angles["wide.stl"] == 0          # what fits as it is stays as it is
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    for plate_ in layout["plates"]:
        for e in plate_["parts"]:
            xy = nest.move_tris(e["file"], e["rotation_z_deg"], e["pivot_mm"], e["center_mm"], e["z_min_mm"])[:, :, :2]
            lo, hi = xy.reshape(-1, 2).min(0), xy.reshape(-1, 2).max(0)
            assert lo[0] >= -50.06 and hi[0] <= 50.06 and lo[1] >= -30.06 and hi[1] <= 30.06, e["name"]


def test_print_files_can_be_named(tmp_path):
    from nemnest import server
    stl = tmp_path / "plate_03.stl"
    assert server.sliced_path(stl, "goo") == tmp_path / "plate_03.goo"
    assert server.sliced_path(stl, "goo", "") == tmp_path / "plate_03.goo"
    assert server.sliced_path(stl, "goo", "Trigger") == tmp_path / "Trigger_03.goo"
    assert server.sliced_path(tmp_path / "plate_12.stl", "ctb", "  Nova v2 ") == tmp_path / "Nova v2_12.ctb"
    assert cfg.file_stem('a/b\\c:d*e?"f<g>h|i') == "a_b_c_d_e_f_g_h_i"
    assert cfg.file_stem("..Sothis..") == "Sothis" and len(cfg.file_stem("x" * 200)) == 60
    for bad in ("", "   ", "...", "///"):
        with pytest.raises(ValueError):
            cfg.file_stem(bad)
    # a bad name is refused before anything is sliced, even with no slicer at all
    (tmp_path / "plate_01.stl").write_bytes(b"x")
    with pytest.raises((ValueError, RuntimeError)) as err:
        server.tool_slice_plates({"plates_dir": str(tmp_path), "name": "///", "format": "goo"})
    assert "file name" in str(err.value) or "mslicer" in str(err.value)


def _where(session):
    """Each placed part with its rotation and position on the plate, as an export would write them."""
    out = []
    for it in session.placements:
        theta, _pivot, dest = nest.transform_of(it, session.grid)
        out.append((it.label, it.plate, round(theta, 4), round(float(dest[0]), 3), round(float(dest[1]), 3), it.tight))
    return sorted(out)


def test_project_saved_and_opened_again(workspace, tmp_path):
    import shutil
    from nemnest import gui
    models = tmp_path / "models"
    shutil.copytree(workspace["models"], models)
    files = sorted(str(p) for p in models.iterdir())
    s = gui.Session()
    s.add_files(files + files[:2])                               # with two copies
    s.layout(optimise=True, time_limit=20, gpu=False)
    before, pictures = _where(s), [np.asarray(s.render(k, 3.0)) for k in range(s.n_plates)]

    # saving a project writes that one file and leaves the folder alone
    folder = tmp_path / "work"
    folder.mkdir()
    keep = folder / "plate_01.goo"
    keep.write_bytes(b"a sliced file")
    project = folder / "figure.json"
    s.save_project(project)
    assert sorted(p.name for p in folder.iterdir()) == ["figure.json", "plate_01.goo"] and keep.read_bytes() == b"a sliced file"
    data = json.loads(project.read_text(encoding="utf-8"))
    assert data["nemnest"]["kind"] == "project" and data["plates"][0]["preview"] is None

    again = gui.Session(printer="elegoo-mars-2")                 # another printer on purpose: the project brings its own
    report = again.load_project(project)
    assert report == {"placed": len(files) + 2, "plates": s.n_plates, "missing": []}
    assert _where(again) == before and again.printer["id"] == s.printer["id"] and again.gap == s.gap
    assert all((np.asarray(again.render(k, 3.0)) == pictures[k]).all() for k in range(s.n_plates))
    assert again.optimised and again.project == str(project)

    # what was opened can be exported, and gives the same plates as the original session
    a, b = tmp_path / "export_a", tmp_path / "export_b"
    ea, eb = s.export(a), again.export(b)
    assert (a / "plate_01.stl").read_bytes() == (b / "plate_01.stl").read_bytes()
    assert [[(e["name"], e["rotation_z_deg"], e["center_mm"]) for e in p["parts"]] for p in ea["plates"]] == \
           [[(e["name"], e["rotation_z_deg"], e["center_mm"]) for e in p["parts"]] for p in eb["plates"]]

    # the layout.json of an export opens the same way, and so does one written before projects existed
    third = gui.Session()
    assert third.load_project(a / "layout.json")["placed"] == len(files) + 2 and _where(third) == before
    old = json.loads((a / "layout.json").read_text(encoding="utf-8"))
    old.pop("nemnest")
    for plate in old["plates"]:
        for e in plate["parts"]:
            e.pop("file_rel")
    (a / "old.json").write_text(json.dumps(old), encoding="utf-8")
    assert _where(gui.Session()) == [] and gui.Session().load_project(a / "old.json")["missing"] == []

    # removing a part after opening works as usual (the layout goes back to order of arrival)
    again.remove([0])
    again.layout()
    assert len(again.placements) == len(files) + 1


def test_project_follows_its_folder_and_reports_missing_files(workspace, tmp_path):
    import shutil
    from nemnest import gui
    home = tmp_path / "figure"
    shutil.copytree(workspace["models"], home / "stl")
    s = gui.Session()
    s.add_folder(home / "stl")
    s.layout()
    s.save_project(home / "figure.json")
    before = _where(s)

    moved = tmp_path / "elsewhere" / "figure"
    moved.parent.mkdir()
    shutil.move(str(home), str(moved))                           # the stored absolute paths no longer exist
    opened = gui.Session()
    assert opened.load_project(moved / "figure.json")["missing"] == [] and _where(opened) == before

    gone = sorted((moved / "stl").iterdir())[:3]
    for f in gone:
        f.unlink()
    partial = gui.Session()
    report = partial.load_project(moved / "figure.json")
    assert report["missing"] == sorted(f.name for f in gone) and report["placed"] == len(before) - 3
    kept = [w for w in before if w[0] not in report["missing"]]
    assert _where(partial) == kept                               # the others stay where they were

    for bad, text in (("not json", "{"), ("other json", json.dumps({"hello": 1})), ("no parts", json.dumps({"plates": [{}], "printer": {"size_mm": [1, 2, 3]}}))):
        f = tmp_path / (bad.replace(" ", "_") + ".json")
        f.write_text(text, encoding="utf-8")
        untouched = gui.Session()
        untouched.add_folder(moved / "stl")
        untouched.layout()
        had = _where(untouched)
        with pytest.raises(ValueError, match="not a nemnest project"):
            untouched.load_project(f)
        assert _where(untouched) == had                          # a bad file changes nothing
    with pytest.raises(ValueError):
        gui.Session().save_project(tmp_path / "empty.json")


def test_triangles_without_coordinates_are_left_out(tmp_path):
    """Some exporters write triangles made of NaN: the part must still load."""
    import numpy as np
    from nemnest import nest
    box = np.array([[[0, 0, 0], [30, 0, 0], [30, 20, 0]], [[0, 0, 0], [30, 20, 0], [0, 20, 0]],
                    [[0, 0, 5], [30, 0, 5], [30, 20, 5]], [[0, 0, 5], [30, 20, 5], [0, 20, 5]]], dtype=np.float32)
    broken = np.concatenate([box[:2], np.full((3, 3, 3), np.nan, np.float32), box[2:],
                             np.array([[[0, 0, 0], [np.inf, 0, 0], [1, 1, 0]]], dtype=np.float32)])
    nest.save_stl(tmp_path / "broken.stl", broken)
    assert np.array_equal(nest.load_stl(tmp_path / "broken.stl"), box)
    part = nest.load_part(tmp_path / "broken.stl", 0.5, None, 1.0)
    assert abs(part.size[0] - 30) < 1.5 and abs(part.size[1] - 20) < 1.5
    nest.save_stl(tmp_path / "empty.stl", np.full((2, 3, 3), np.nan, np.float32))
    with pytest.raises(ValueError):
        nest.load_stl(tmp_path / "empty.stl")


def _box(x0, x1, y0, y1, z0, z1):
    import numpy as np
    v = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=np.float32)
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    return v[np.array(faces)]


def test_part_with_a_raft_larger_than_the_plate(tmp_path):
    """The model fits, its raft does not: offered with the raft cut at the plate
    edge, placed that way, exported within the plate and opened again as a project."""
    import numpy as np
    from nemnest import gui, nest
    plate_w, plate_d = 200.0, 100.0
    # a 0.5 mm raft 180 x 104, and on it a block 170 x 96 pushed to one side
    tris = np.concatenate([_box(0, 180, 0, 104, 0, 0.5), _box(5, 175, 6, 102, 0.5, 20)])
    src = tmp_path / "models"
    src.mkdir()
    nest.save_stl(src / "wide.stl", tris)
    nest.save_stl(src / "small.stl", _box(0, 20, 0, 15, 0, 10))

    part = nest.load_part(src / "wide.stl", 0.5, None, 1.0, use_cache=False)
    assert not nest.fits_plate(part, plate_w, plate_d)
    offer = nest.trim_offer(src / "wide.stl", plate_w, plate_d)
    assert offer and offer["cut_below_mm"] == 0.5 and abs(offer["overhang_mm"] - 2.0) < 0.05
    assert abs(offer["outside_mm2"] - 4.0 * 180) < 70 and 0.03 < offer["outside_share"] < 0.05
    # too much to lose: nothing is offered
    nest.save_stl(src / "huge.stl", _box(0, 180, 0, 140, 0, 20))
    assert nest.trim_offer(src / "huge.stl", plate_w, plate_d) is None
    (src / "huge.stl").unlink()

    cut = nest.load_model(src / "wide.stl", offer["trim"])
    flat = cut.reshape(-1, 3)
    assert np.ptp(flat[:, 1]) <= plate_d + 1e-3 and np.ptp(flat[:, 0]) <= plate_w
    block = cut[cut[:, :, 2].max(axis=1) > 0.5]
    assert abs(np.ptp(block[:, :, 1]) - 96) < 1e-3                 # the model itself is untouched

    session = gui.Session(printer={"name": "test", "size_mm": [plate_w, plate_d, 150.0]})
    session.add_folder(src, workers=1)
    session.layout()
    wide = str((src / "wide.stl").resolve())
    assert [Path(p).name for p in session.trim_candidates()] == ["wide.stl"]
    offers = session.trim_offers(session.trim_candidates())
    session.set_trim(session.trim_candidates()[0], next(iter(offers.values()))["trim"])
    session.layout()
    assert not session.unplaceable and len(session.placements) == 2 and not session.trim_candidates()

    out = tmp_path / "plates"
    result = session.export(out)
    entry = [e for p in result["plates"] for e in p["parts"] if e["name"] == "wide.stl"][0]
    assert entry["trim"] and entry["tight"]
    for plate in result["plates"]:
        flat = nest.load_stl(plate["stl"]).reshape(-1, 3)
        assert np.ptp(flat[:, 0]) <= plate_w + 0.06 and np.ptp(flat[:, 1]) <= plate_d + 0.06

    again = gui.Session()
    again.load_project(out / "layout.json", workers=1)
    assert len(again.placements) == 2 and len(again.trims) == 1
    out2 = tmp_path / "plates2"
    again.export(out2)
    assert (out2 / "plate_01.stl").read_bytes() == (out / "plate_01.stl").read_bytes()

    # a different printer: the trim made for the old plate is dropped
    again.set_printer({"name": "big", "size_mm": [300.0, 200.0, 150.0]})
    assert not again.trims
    assert all(p.trim is None for p in again.parts.values())

    # command-line way: refused by default, placed with trim_oversize
    r1 = nest.arrange(src, tmp_path / "a1", {"size_mm": [plate_w, plate_d, 150.0]}, rotation_step=0, fixed_order=True)
    assert [u["name"] for u in r1["does_not_fit"]] == ["wide.stl"]
    r2 = nest.arrange(src, tmp_path / "a2", {"size_mm": [plate_w, plate_d, 150.0]}, rotation_step=0, fixed_order=True,
                      trim_oversize=True)
    assert not r2["does_not_fit"] and [t["name"] for t in r2["trimmed"]] == ["wide.stl"]
