"""A small desktop window for nemnest (Tkinter, no extra dependency).

Import STLs and see them from above, one plate per screen. Parts are placed as
they arrive, unrotated; when one no longer fits, a new plate is opened. The
"Optimise" button runs the full search for the fewest plates.

`Session` holds the state and has no GUI in it, so it can be tested headless.
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
from pathlib import Path

from . import __version__, changelog, config as cfg, nest

HINT = "Add STL files to start"
HINT_DROP = "Drop STL files or folders here"
PHASES = {"placing": "Trying different orders", "pairing": "Pairing large parts",
          "height": "Grouping tall parts", "rafts": "Joining small rafts"}


class Cancelled(Exception):
    """Raised inside the search when the user cancels it."""


def progress_fraction(info: dict) -> float:
    """0..1 for a progress dict of `nest.pack`: the orderings fill the first
    part of the bar, the later phases advance with their own clock."""
    share = min(1.0, info["phase_elapsed"] / max(info["phase_limit"], 1e-6))
    return {"placing": 0.45 * info["attempt"] / info["attempts"], "pairing": 0.45 + 0.25 * share,
            "height": 0.70 + 0.25 * share, "rafts": 0.97}.get(info["phase"], 0.0)


def trim_question(name: str, offer: dict) -> str:
    """What the user is asked before a part is placed with its raft cut."""
    return (f"{name} does not fit the plate at any angle.\n\n"
            f"Turned by {offer['angle_deg']:g}°, everything higher than {offer['cut_below_mm']:g} mm fits. "
            f"Only the lowest {offer['cut_below_mm']:g} mm (the raft and the feet of the supports) reaches "
            f"{offer['overhang_mm']:g} mm past the plate edge: {offer['outside_mm2']:g} mm², "
            f"{offer['outside_share']:.1%} of the footprint, would not be printed.\n\n"
            "Place it this way, with that strip cut off at the edge of the plate?")


def news_to_show(config: dict, existing_user: bool, version: str = __version__) -> list:
    """The changelog sections to show when this version starts for the first
    time: everything since the version that ran last. Nothing on a first
    install, after a downgrade, or if the user turned the notes off."""
    last = config.get("last_version")
    if last == version or not config.get("show_whats_new", True):
        return []
    if not last:
        return changelog.since(None, version) if existing_user else []
    return changelog.since(last, version)


def fill_notes(text, markdown: str) -> None:
    """Write simple Markdown (## headings, - bullets, **bold**, *italic*,
    `code`) into a Tk Text widget as formatted text, never as markup."""
    for line in markdown.strip().splitlines():
        line = line.rstrip()
        if line.startswith("#"):
            text.insert("end", line.lstrip("#").strip() + "\n", "heading")
            continue
        tag = ()
        if line.lstrip().startswith(("- ", "* ")):
            line, tag = "\u2022  " + line.lstrip()[2:], ("bullet",)
        for piece in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`)", line):
            if len(piece) > 4 and piece.startswith("**") and piece.endswith("**"):
                text.insert("end", piece[2:-2], tag + ("bold",))
            elif len(piece) > 2 and piece[0] == piece[-1] == "*":
                text.insert("end", piece[1:-1], tag + ("italic",))
            elif len(piece) > 2 and piece[0] == piece[-1] == "`":
                text.insert("end", piece[1:-1], tag + ("code",))
            else:
                text.insert("end", piece, tag)
        text.insert("end", "\n", tag)


def notes_window(root, tk, ttk, centre, title: str, lead: str, markdown: str, url: str | None = None,
                 toggle=None):
    """A window with release notes. `url` adds a button that opens the release
    page; `toggle` = (label, initial, callback) adds a checkbox."""
    import tkinter.font as tkfont
    import webbrowser

    win = tk.Toplevel(root)
    win.title(title)
    win.transient(root)
    win.minsize(420, 260)
    frame = ttk.Frame(win, padding=14)
    frame.pack(fill="both", expand=True)
    base = tkfont.nametofont("TkDefaultFont")
    size = abs(int(base.cget("size"))) or 9
    family = base.cget("family")
    ttk.Label(frame, text=lead, font=(family, size + 3, "bold")).pack(anchor="w", pady=(0, 8))

    foot = ttk.Frame(frame)
    foot.pack(side="bottom", fill="x", pady=(10, 0))
    if toggle:
        label, initial, changed = toggle
        var = tk.BooleanVar(value=initial)
        ttk.Checkbutton(foot, text=label, variable=var, command=lambda: changed(var.get())).pack(side="left")
    close = ttk.Button(foot, text="Close", command=win.destroy)
    close.pack(side="right")
    if url:
        ttk.Button(foot, text="Open on GitHub", command=lambda: webbrowser.open(url)).pack(side="right", padx=6)

    holder = ttk.Frame(frame)
    holder.pack(fill="both", expand=True)
    scroll = ttk.Scrollbar(holder, orient="vertical")
    scroll.pack(side="right", fill="y")
    text = tk.Text(holder, width=72, height=18, wrap="word", relief="flat", borderwidth=0, padx=10, pady=8,
                   font=(family, size), yscrollcommand=scroll.set, cursor="arrow")
    text.pack(side="left", fill="both", expand=True)
    scroll.config(command=text.yview)
    text.tag_configure("heading", font=(family, size + 2, "bold"), spacing1=12, spacing3=4)
    text.tag_configure("bold", font=(family, size, "bold"))
    text.tag_configure("italic", font=(family, size, "italic"))
    text.tag_configure("code", font=("Consolas" if os.name == "nt" else "Menlo", size))
    text.tag_configure("bullet", lmargin1=6, lmargin2=22, spacing1=2, spacing3=4)
    fill_notes(text, markdown)
    text.configure(state="disabled")
    win.bind("<Escape>", lambda _e: win.destroy())
    close.focus_set()
    centre(win)
    return win


class Session:
    """The parts imported so far and their current layout."""

    def __init__(self, printer=None, gap=None, edge=1.0, raft_height=1.0, res=0.5):
        self.config = cfg.load_config()
        self.printer = cfg.resolve_printer(printer, self.config)
        self.resin = self._remembered_resin()
        gap = self.config.get("gap_mm", 2.0) if gap is None else gap
        self.gap, self.edge, self.raft_height, self.res = cfg.check_gap(gap), edge, raft_height, res
        self.files: list[str] = []          # arrival order; a file listed twice is two copies
        self.parts: dict[str, nest.Part] = {}
        self.label_index: dict[str, int] = {}
        self.settings: dict = {}
        self.project: str | None = None      # the project file this session was opened from or saved to
        self.trims: dict[str, tuple] = {}    # files placed with their raft cut at the plate edge
        self.no_trim: set[str] = set()       # files for which that was refused, or is not possible
        self.clear_layout()

    # ---- parts
    def clear_layout(self):
        self.placements, self.n_plates, self.grid = [], 0, None
        self.unplaceable, self.too_tall = [], []
        self.optimised = False
        self.stats = {}

    def add_files(self, paths, workers=None) -> int:
        paths = [str(Path(p)) for p in paths if str(p).lower().endswith(".stl")]
        new = [p for p in dict.fromkeys(paths) if p not in self.parts]
        if new:
            loaded = nest.load_parts([(p, self.res, None, self.raft_height) for p in new], workers)
            self.parts.update(zip(new, loaded))
        self.files.extend(paths)
        return len(paths)

    def add_folder(self, folder, workers=None) -> int:
        return self.add_files(nest.list_stls(folder), workers)

    def add_paths(self, paths, workers=None) -> int:
        """Files and folders mixed, as they come from a drop: the STLs among
        the files, and every STL directly inside each folder. Anything else
        is ignored."""
        files = []
        for path in paths:
            path = Path(path)
            if path.is_dir():
                files += nest.list_stls(path)
            elif path.is_file() and path.suffix.lower() == ".stl":
                files.append(path)
        return self.add_files(files, workers)

    def remove(self, indices):
        drop = set(indices)
        self.files = [f for i, f in enumerate(self.files) if i not in drop]

    def clear(self):
        self.files = []
        self.clear_layout()

    def labels(self) -> list[str]:
        """One unique label per entry of `files`: the name, numbered for copies
        and prefixed with the folder for equal names in different folders."""
        names = {f: self.parts[f].name for f in dict.fromkeys(self.files)}
        clash = {n for n in names.values() if list(names.values()).count(n) > 1}
        seen: dict[str, int] = {}
        out = []
        for f in self.files:
            base = f"{Path(f).parent.name}/{names[f]}" if names[f] in clash else names[f]
            seen[f] = seen.get(f, 0) + 1
            out.append(base if self.files.count(f) == 1 else f"{base} #{seen[f]}")
        return out

    def _remembered_resin(self):
        try:
            return cfg.resolve_resin(None, self.config, self.printer.get("id"))
        except ValueError:          # the remembered profile was deleted
            return None

    def set_printer(self, ref):
        self.printer = cfg.resolve_printer(ref, self.config)
        self.resin = self._remembered_resin()      # each printer has its own resin choice
        for path in list(self.trims):              # a trim is made for one plate size
            self.set_trim(path, None)
        self.no_trim.clear()

    # ---- parts a little too large: on the plate with the raft cut at its edge
    def trim_candidates(self) -> list:
        """The files that do not fit the plate and were not asked about yet."""
        paths = {self.files[self.label_index[u["name"]]] for u in self.unplaceable if u["name"] in self.label_index}
        return [p for p in dict.fromkeys(self.files) if p in paths and p not in self.trims and p not in self.no_trim]

    def trim_offers(self, paths) -> dict:
        """{file: how it could be placed with the raft cut (nest.trim_offer), or None}."""
        plate_w, plate_d, _h = self.printer["size_mm"]
        return {p: nest.trim_offer(p, plate_w, plate_d) for p in paths}

    def set_trim(self, path, trim) -> None:
        """Use the file trimmed (`trim` from an offer), or whole again (None)."""
        if trim is None:
            self.trims.pop(path, None)
        else:
            self.trims[path] = tuple(trim)
        self.parts[path] = nest.load_part(path, self.res, None, self.raft_height, trim=self.trims.get(path))

    def set_resin(self, ref):
        """Choose the resin profile used for slicing with the current printer
        (None = the printer's defaults) and remember it for that printer."""
        self.resin = cfg.resolve_resin(ref, self.config) if ref else None
        chosen = dict(self.config.get("resin_by_printer") or {})
        chosen[self.printer.get("id", "custom")] = self.resin["id"] if self.resin else None
        self.config["resin_by_printer"] = chosen
        cfg.save_config({"resin_by_printer": chosen})

    def set_gap(self, value) -> bool:
        """Change the minimum distance between parts and remember it.
        Returns whether it changed; the caller lays the plates out again."""
        gap = cfg.check_gap(value)
        if gap == self.gap:
            return False
        self.gap = gap
        self.config["gap_mm"] = gap
        cfg.save_config({"gap_mm": gap})
        return True

    # ---- layout
    def layout(self, optimise=False, rotate=True, optimize_height=False, time_limit=60.0, attempts=24, gpu="auto",
               progress=None):
        """Place everything. Default: arrival order, no rotation, no search.
        If `progress` raises, the search stops and the previous layout is kept."""
        plate_w, plate_d, plate_h = self.printer["size_mm"]
        labels = self.labels()
        self.label_index = {label: i for i, label in enumerate(labels)}
        todo = [(self.parts[f], label) for f, label in zip(self.files, labels)]
        too_tall = [label for p, label in todo if p.size[2] > plate_h]
        todo = [(p, label) for p, label in todo if p.size[2] <= plate_h]
        if not todo:
            self.clear_layout()
            self.too_tall = too_tall
            return
        angles = [a * 45.0 for a in range(8)] if optimise and rotate else [0.0]
        result = nest.pack(
            [p for p, _ in todo], [label for _, label in todo], plate_w, plate_d, self.res, self.gap, self.edge,
            angles, attempts=attempts, time_limit=time_limit, gpu=gpu if optimise else False,
            optimize_height=bool(optimise and optimize_height),
            attach_small=bool(optimise and self.raft_height > 0 and self.config.get("attach_small_rafts", True)),
            small_raft_mm2=float(self.config.get("small_raft_mm2", 1200.0)),
            attach_min_mm2=float(self.config.get("attach_min_mm2", 10.0)),
            fixed_order=not optimise, center=bool(self.config.get("center_plates", True)),
            progress=progress)
        self.clear_layout()
        self.too_tall = too_tall
        self.placements, self.n_plates, self.unplaceable, self.grid = result
        self.optimised = bool(optimise)
        self.stats = self.grid.get("stats") or {}
        self.settings = {"gap_mm": self.gap, "edge_margin_mm": self.edge,
                         "rotation_step_deg": 45.0 if len(angles) > 1 else 0.0, "resolution_mm": self.res,
                         "raft_height_mm": self.raft_height, "optimize_height": bool(optimise and optimize_height),
                         "attach_small_rafts": bool(optimise), "fixed_order": not optimise,
                         "center": bool(optimise and self.config.get("center_plates", True))}

    def plate_items(self, k: int) -> list:
        return [it for it in self.placements if it.plate == k]

    def plate_info(self, k: int) -> dict:
        items = self.plate_items(k)
        plate_w, plate_d, _h = self.printer["size_mm"]
        return {"parts": len(items),
                "fill": sum(it.part.body_area for it in items) / (plate_w * plate_d) if items else 0.0,
                "height_mm": max((it.part.size[2] for it in items), default=0.0)}

    def render(self, k: int, scale: float):
        """PIL image of plate k (0-based) at `scale` pixels per mm."""
        plate_w, plate_d, _h = self.printer["size_mm"]
        grid = self.grid or {"res": self.res}
        return nest.render_preview(self.plate_items(k) if self.grid else [], grid, plate_w, plate_d, scale)

    def plate(self) -> dict:
        return {k: self.printer[k] for k in ("id", "name", "size_mm", "resolution_px") if k in self.printer}

    def export(self, output_dir, write_stl=True) -> dict:
        """Write previews, layout.json and plate STLs of the layout on screen."""
        if not self.placements:
            raise ValueError("Nothing to export: add some STL files first.")
        return nest.write_layout(output_dir, self.plate(), self.placements, self.n_plates, self.grid,
                                 self.settings, models=len(self.files), unplaceable=self.unplaceable,
                                 too_tall=self.too_tall, write_stl=write_stl)


    # ---- projects: the layout.json that every export writes is also what opens again
    def save_project(self, path) -> dict:
        """Write the layout on screen to one JSON file, touching nothing else in its folder."""
        if not self.placements:
            raise ValueError("Nothing to save: add some STL files first.")
        result = nest.write_layout(None, self.plate(), self.placements, self.n_plates, self.grid, self.settings,
                                   models=len(self.files), unplaceable=self.unplaceable, too_tall=self.too_tall,
                                   json_path=path, extra={"resin": (self.resin or {}).get("id")})
        self.project = str(path)
        return result

    def load_project(self, path, workers=None) -> dict:
        """Open a project, or the layout.json of an export: same parts, same
        places, same printer and settings. Returns what was found and what was
        not: {"placed", "plates", "missing": [file names]}. Nothing is changed
        if the file is not a nemnest layout."""
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            plates = data["plates"]
            size = [float(v) for v in data["printer"]["size_mm"]]
            settings = dict(data.get("settings") or {})
            entries = [(k, e) for k, plate in enumerate(plates) for e in plate["parts"]]
            for _k, e in entries:
                e["file"], e["name"], e["rotation_z_deg"], e["center_mm"][1]
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"{path.name} is not a nemnest project or layout ({type(exc).__name__}: {exc}).") from None

        # the printer: the known profile when it is still the same machine, else the plate stored in the file
        stored = dict(data["printer"])
        try:
            known = cfg.resolve_printer(stored.get("id") or stored.get("name"), self.config)
        except ValueError:
            known = None
        if known and [float(v) for v in known["size_mm"]] == size:
            printer = known
        else:
            printer = cfg.resolve_printer({k: stored[k] for k in ("id", "name", "size_mm", "resolution_px") if k in stored})
        gap = cfg.check_gap(settings.get("gap_mm", self.gap))
        edge = float(settings.get("edge_margin_mm", self.edge))
        res = float(settings.get("resolution_mm", self.res))
        raft = float(settings.get("raft_height_mm", self.raft_height))

        def locate(entry):
            for candidate in (entry["file"], path.parent / (entry.get("file_rel") or ""), path.parent / Path(entry["file"]).name):
                if candidate and Path(candidate).is_file():
                    return str(Path(candidate))
            return None
        found = [(k, e, locate(e)) for k, e in entries]
        missing = sorted({Path(e["file"]).name for _k, e, where in found if where is None})
        wanted = list(dict.fromkeys(where for _k, _e, where in found if where))
        trims = {where: tuple(e["trim"]) for _k, e, where in found if where and e.get("trim")}
        parts = dict(zip(wanted, nest.load_parts([(p, res, None, raft, trims.get(p)) for p in wanted], workers))) if wanted else {}

        self.printer, self.gap, self.edge, self.res, self.raft_height = printer, gap, edge, res, raft
        self.parts = parts
        self.trims, self.no_trim = trims, set()
        self.clear_layout()
        self.grid = {**nest.grid_for(size[0], size[1], res, gap, edge), "stats": {}}
        self.files, self.placements, self.label_index = [], [], {}
        for k, e, where in found:
            if where is None:
                continue
            self.label_index[e["name"]] = len(self.files)
            self.files.append(where)
            self.placements.append(nest.placement_from_entry(parts[where], e, k, self.grid))
        self.n_plates = len(plates)
        self.settings = settings
        self.optimised = not settings.get("fixed_order", False)
        self.project = str(path)
        try:
            self.resin = cfg.resolve_resin(data.get("resin"), self.config, printer.get("id")) if data.get("resin") else self._remembered_resin()
        except ValueError:                      # the resin profile of the project no longer exists
            self.resin = None
        return {"placed": len(self.placements), "plates": self.n_plates, "missing": missing}


save_printer = cfg.save_printer      # kept here for callers of the earlier location


# ---------------------------------------------------------------- window

def main(argv=None) -> int:
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        from PIL import ImageTk
    except ImportError as exc:
        print(f"nemnest: the window needs Tkinter and Pillow's ImageTk ({exc}). "
              "On Debian/Ubuntu: sudo apt install python3-tk python3-pil.imagetk")
        return 1

    session = Session()
    try:                       # optional: drag and drop of files onto the window
        from tkinterdnd2 import DND_FILES, TkinterDnD
        root = TkinterDnD.Tk()
        can_drop = True
    except Exception:          # not installed, or its Tk extension does not load here
        root = tk.Tk()
        can_drop = False
    hint = HINT_DROP if can_drop else HINT
    root.title(f"nemnest {__version__}")
    root.geometry("1180x720")
    root.minsize(820, 520)
    state = {"plate": 0, "busy": False, "photo": None, "resize": None,
             "progress": None, "cancel": False, "progress_win": None, "summary_win": None}
    jobs: queue.Queue = queue.Queue()

    # ---- toolbar
    bar = ttk.Frame(root, padding=(8, 6))
    bar.pack(side="top", fill="x")
    bar2 = ttk.Frame(root, padding=(8, 0, 8, 6))      # printer and resin
    bar2.pack(side="top", fill="x")
    buttons = {}

    def button(key, text, command, parent=bar):
        buttons[key] = ttk.Button(parent, text=text, command=command)
        buttons[key].pack(side="left", padx=(0, 6))

    # ---- body: plate on the left, part list on the right
    body = ttk.Frame(root)
    body.pack(side="top", fill="both", expand=True)
    side = ttk.Frame(body, padding=(0, 0, 8, 0))
    side.pack(side="right", fill="y")
    ttk.Label(side, text="Parts on this plate").pack(anchor="w")
    tree = ttk.Treeview(side, columns=("n", "name", "h"), show="headings", height=20, selectmode="extended")
    for col, text, width, anchor in (("n", "#", 34, "e"), ("name", "File", 230, "w"), ("h", "Height", 64, "e")):
        tree.heading(col, text=text)
        tree.column(col, width=width, anchor=anchor, stretch=col == "name")
    tree.pack(fill="y", expand=True)
    notes = tk.StringVar()
    ttk.Label(side, textvariable=notes, wraplength=320, foreground="#b03030", justify="left").pack(anchor="w", pady=4)
    canvas = tk.Canvas(body, background="#1c1e22", highlightthickness=0)
    canvas.pack(side="left", fill="both", expand=True, padx=8)

    # ---- bottom: plate navigation and status
    foot = ttk.Frame(root, padding=(8, 6))
    foot.pack(side="bottom", fill="x")
    plate_text = tk.StringVar(value="No plates yet")
    try:
        from tkinter import font as tkfont
        strong = tkfont.nametofont("TkDefaultFont").copy()
        strong.configure(weight="bold", size=strong.cget("size") + 2)
    except Exception:
        strong = None
    status = tk.StringVar(value=hint)
    prev_b = ttk.Button(foot, text="◀", width=3, command=lambda: go(-1))
    prev_b.pack(side="left")
    ttk.Label(foot, textvariable=plate_text, width=58, anchor="center", font=strong).pack(side="left")
    next_b = ttk.Button(foot, text="▶", width=3, command=lambda: go(+1))
    next_b.pack(side="left")
    ttk.Label(foot, textvariable=status, anchor="e").pack(side="right")

    # ---- drawing
    def draw():
        if state["busy"]:      # the layout is being rebuilt: redrawn when it is done
            return
        cw, ch = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
        plate_w, plate_d, _h = session.printer["size_mm"]
        scale = min((cw - 24) / plate_w, (ch - 24) / plate_d)
        image = session.render(state["plate"], scale)
        state["photo"] = ImageTk.PhotoImage(image)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=state["photo"])
        if not session.placements:
            canvas.create_text(cw // 2, ch // 2, text=hint, fill="#8a8f98", font=("TkDefaultFont", 14))

    def refresh():
        n = session.n_plates
        state["plate"] = min(max(state["plate"], 0), max(n - 1, 0))
        tree.delete(*tree.get_children())
        if n:
            info = session.plate_info(state["plate"])
            plate_text.set(f"Plate {state['plate'] + 1} of {n}   ·   {info['parts']} parts   ·   "
                           f"fill {info['fill']:.0%}   ·   height {info['height_mm']:.1f} mm")
            for k, it in enumerate(session.plate_items(state["plate"])):
                tree.insert("", "end", iid=it.label, values=(k + 1, it.label, f"{it.part.size[2]:.1f}"))
            mode = "optimised" if session.optimised else "in order of arrival"
            status.set(f"{len(session.placements)} parts on {n} plates, {mode}   ·   {session.printer['name']}")
        else:
            plate_text.set("No plates yet")
            status.set(hint if not session.files else "No part could be placed")
        problems = [f"Does not fit the plate: {u['name']}" for u in session.unplaceable]
        cut = {session.parts[f].name for f in session.trims if f in session.files}
        problems += [f"Raft cut at the plate edge: {name}" for name in sorted(cut)]
        problems += [f"Turned {t['rotation_z_deg']:g}° to fit: {t['name']}" for t in (session.grid or {}).get("turned", [])]
        problems += [f"Too tall for the printer: {name}" for name in session.too_tall]
        notes.set("\n".join(problems))
        prev_b.state(["!disabled"] if state["plate"] > 0 else ["disabled"])
        next_b.state(["!disabled"] if state["plate"] < n - 1 else ["disabled"])
        draw()

    def go(step, absolute=None):
        if not session.n_plates:
            return
        target = absolute if absolute is not None else state["plate"] + step
        target = min(max(target, 0), session.n_plates - 1)
        if target != state["plate"]:
            state["plate"] = target
            refresh()

    # ---- background work: one job at a time, the window stays responsive
    def run(label, work, done=None, jump_to_last=False):
        if state["busy"]:
            return
        state["busy"] = True
        status.set(label)
        for b in buttons.values():
            b.state(["disabled"])

        def target():
            try:
                jobs.put((True, work(), done, jump_to_last))
            except Exception as exc:   # shown to the user, never fatal
                jobs.put((False, exc, None, False))
        threading.Thread(target=target, daemon=True).start()

    def poll():
        try:
            ok, value, done, jump = jobs.get_nowait()
        except queue.Empty:
            update_progress()
            root.after(80, poll)
            return
        state["busy"] = False
        close_progress()
        for b in buttons.values():
            b.state(["!disabled"])
        if jump:
            state["plate"] = max(session.n_plates - 1, 0)
        refresh()
        if not ok and isinstance(value, Cancelled):
            status.set("Optimisation cancelled: the previous layout is unchanged")
        elif not ok:
            messagebox.showerror("nemnest", str(value))
        elif done:
            done(value)
        if ok and not state["busy"]:
            look_for_trims()
        root.after(80, poll)

    # ---- a part a little too large: offer to print it with the raft cut at the plate edge
    def look_for_trims():
        if session.optimised:
            return
        pending = session.trim_candidates()
        if pending:
            run("Looking for a way to fit the large parts…", lambda: session.trim_offers(pending), ask_trims)

    def ask_trims(offers):
        accepted = []
        for path, offer in offers.items():
            name = Path(path).name
            if offer and messagebox.askyesno("nemnest", trim_question(name, offer), parent=root):
                accepted.append((path, offer["trim"]))
            else:
                session.no_trim.add(path)
        if accepted:
            def work():
                for path, trim in accepted:
                    session.set_trim(path, trim)
                session.layout()
            run("Rearranging…", work, jump_to_last=True)

    def centre(win):
        win.update_idletasks()
        win.geometry(f"+{root.winfo_rootx() + (root.winfo_width() - win.winfo_width()) // 2}"
                     f"+{root.winfo_rooty() + (root.winfo_height() - win.winfo_height()) // 2}")

    # ---- progress of a long search: bar, best result so far, cancel
    def open_progress():
        win = tk.Toplevel(root)
        win.title("Optimising")
        win.transient(root)
        win.resizable(False, False)
        phase, best = tk.StringVar(value="Preparing the parts…"), tk.StringVar(value=" ")

        def cancel():
            state["cancel"] = True
            phase.set("Cancelling…")
        win.protocol("WM_DELETE_WINDOW", cancel)
        frame = ttk.Frame(win, padding=14)
        frame.pack()
        ttk.Label(frame, textvariable=phase, width=44).pack(anchor="w")
        bar_ = ttk.Progressbar(frame, length=360, maximum=1000, mode="determinate")
        bar_.pack(pady=8)
        ttk.Label(frame, textvariable=best, font=strong).pack(anchor="w")
        ttk.Button(frame, text="Cancel", command=cancel).pack(anchor="e", pady=(8, 0))
        centre(win)
        state.update(progress=None, cancel=False,
                     progress_win={"win": win, "phase": phase, "best": best, "bar": bar_, "value": 0.0})

    def update_progress():
        box, info = state["progress_win"], state["progress"]
        if not box or not info:
            return
        box["value"] = max(box["value"], progress_fraction(info))      # the bar never goes back
        box["bar"]["value"] = int(1000 * box["value"])
        if not state["cancel"]:
            text = PHASES.get(info["phase"], info["phase"])
            if info["phase"] == "placing":
                text += f" ({info['attempt']} of {info['attempts']})"
            box["phase"].set(text + "…")
        if info["plates"]:
            box["best"].set(f"Best so far: {info['plates']} plates")

    def close_progress():
        if state["progress_win"]:
            state["progress_win"]["win"].destroy()
            state["progress_win"] = None

    def on_progress(info):                 # runs in the worker thread
        if state["cancel"]:
            raise Cancelled()
        state["progress"] = info

    # ---- summary after an import
    def import_summary(value):
        added, plates_before = value
        new = session.n_plates - plates_before
        status.set(f"Imported {added} parts   ·   {session.n_plates} plates"
                   + (f" ({new} new)" if plates_before and new else ""))
        if not session.config.get("gui_import_summary", True) or not added:
            return
        win = tk.Toplevel(root)
        win.title("Import")
        win.transient(root)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=18)
        frame.pack()
        rows = [("Imported", f"{added} parts"), ("Plates", str(session.n_plates))]
        if plates_before:
            rows.append(("New plates", str(new)))
        skipped = len(session.unplaceable) + len(session.too_tall)
        if skipped:
            rows.append(("Not placed", f"{skipped} (too large for this printer)"))
        for r, (name, text) in enumerate(rows):
            ttk.Label(frame, text=name).grid(row=r, column=0, sticky="w", padx=(0, 24), pady=2)
            ttk.Label(frame, text=text, font=strong).grid(row=r, column=1, sticky="w", pady=2)
        hide = tk.BooleanVar(value=False)
        ttk.Checkbutton(frame, text="Don't show this again", variable=hide).grid(
            row=len(rows), column=0, columnspan=2, sticky="w", pady=(12, 8))

        def close(_event=None):
            if hide.get():
                session.config["gui_import_summary"] = False
                cfg.save_config({"gui_import_summary": False})
            state["summary_win"] = None
            win.destroy()
        ok = ttk.Button(frame, text="OK", command=close)
        ok.grid(row=len(rows) + 1, column=1, sticky="e")
        win.bind("<Return>", close)
        win.bind("<Escape>", close)
        win.protocol("WM_DELETE_WINDOW", close)
        centre(win)
        ok.focus_set()
        win.grab_set()
        state["summary_win"] = win

    def importing(add):
        def work():
            before = session.n_plates
            added = add()
            session.layout()
            return added, before
        run("Reading models…", work, import_summary, jump_to_last=True)

    # ---- actions
    def add_stl():
        paths = filedialog.askopenfilenames(title="Add STL files", filetypes=[("STL", "*.stl"), ("All files", "*.*")])
        if paths:
            importing(lambda: session.add_files(paths))

    def add_folder():
        folder = filedialog.askdirectory(title="Add all STL files of a folder")
        if folder:
            importing(lambda: session.add_folder(folder))

    def remove_selected():
        picked = [session.label_index[iid] for iid in tree.selection() if iid in session.label_index]
        if picked:
            run("Rearranging…", lambda: (session.remove(picked), session.layout()))

    def clear_all():
        if session.files and messagebox.askyesno("nemnest", "Remove all parts?"):
            session.clear()
            state["plate"] = 0
            refresh()

    def optimise():
        if not session.files:
            return
        win = tk.Toplevel(root)
        win.title("Optimise")
        win.transient(root)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=14)
        frame.pack()
        rotate, height, seconds = tk.BooleanVar(value=True), tk.BooleanVar(value=False), tk.IntVar(value=120)
        ttk.Label(frame, text="Rearrange all parts on as few plates as possible.").pack(anchor="w", pady=(0, 8))
        ttk.Checkbutton(frame, text="Allow rotating parts on the plate (supports stay valid)",
                        variable=rotate).pack(anchor="w")
        ttk.Checkbutton(frame, text="Also group tall parts to shorten total print time",
                        variable=height).pack(anchor="w")
        row = ttk.Frame(frame)
        row.pack(anchor="w", pady=8)
        ttk.Label(row, text="Search for at most").pack(side="left")
        ttk.Spinbox(row, from_=10, to=900, increment=10, width=5, textvariable=seconds).pack(side="left", padx=6)
        ttk.Label(row, text="seconds").pack(side="left")
        gap = tk.StringVar(value=f"{session.gap:g}")
        row = ttk.Frame(frame)
        row.pack(anchor="w", pady=(0, 8))
        ttk.Label(row, text="Minimum gap between parts").pack(side="left")
        ttk.Spinbox(row, from_=0, to=cfg.MAX_GAP_MM, increment=0.5, width=5, textvariable=gap).pack(side="left", padx=6)
        ttk.Label(row, text=f"mm (0 to {cfg.MAX_GAP_MM:g}; rafts may still touch)").pack(side="left")

        def start():
            try:
                session.set_gap(gap.get())      # remembered for next time
            except ValueError as exc:
                messagebox.showerror("nemnest", str(exc).capitalize(), parent=win)
                return
            opts = dict(optimise=True, rotate=rotate.get(), optimize_height=height.get(),
                        time_limit=float(seconds.get()))
            win.destroy()
            state["plate"] = 0
            open_progress()
            run("Optimising…", lambda: session.layout(progress=on_progress, **opts))
        ttk.Button(frame, text="Optimise", command=start).pack(side="right")
        ttk.Button(frame, text="Cancel", command=win.destroy).pack(side="right", padx=6)
        win.grab_set()

    def ask_slice_name(folder):
        """Ask how to call the print files. Returns the name ("" = keep plate_NN), or None if cancelled."""
        win = tk.Toplevel(root)
        win.title("Name of the print files")
        win.transient(root)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=14)
        frame.pack()
        ttk.Label(frame, text="Name for the print files").grid(row=0, column=0, sticky="w", padx=(0, 10))
        start = state.get("slice_name")
        if start is None:
            start = Path(folder).name                      # the folder is usually named after the figure
        var = tk.StringVar(value=start)
        entry = ttk.Entry(frame, width=30, textvariable=var)
        entry.grid(row=0, column=1, sticky="w")
        preview = tk.StringVar()
        ttk.Label(frame, textvariable=preview, foreground="#666").grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 10))
        fmt = (session.printer.get("formats") or ["goo"])[0]
        answer = {"name": None}

        def show(*_):
            text = var.get().strip()
            if not text:
                preview.set(f"Empty: the files are called plate_01.{fmt}, plate_02.{fmt}, …")
                return
            try:
                stem = cfg.file_stem(text)
                preview.set(f"The files will be called {stem}_01.{fmt}, {stem}_02.{fmt}, …")
            except ValueError:
                preview.set("This cannot be used as a file name.")

        def accept(_event=None):
            text = var.get().strip()
            if text:
                try:
                    text = cfg.file_stem(text)
                except ValueError as exc:
                    messagebox.showerror("nemnest", str(exc), parent=win)
                    return
            answer["name"] = text
            state["slice_name"] = text
            win.destroy()
        var.trace_add("write", show)
        show()
        row = ttk.Frame(frame)
        row.grid(row=2, column=0, columnspan=2, sticky="e")
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=6)
        ttk.Button(row, text="Slice", command=accept).pack(side="left")
        win.bind("<Return>", accept)
        win.bind("<Escape>", lambda _e: win.destroy())
        centre(win)
        entry.focus_set()
        entry.selection_range(0, "end")
        win.grab_set()
        root.wait_window(win)
        return answer["name"]

    def export(slice_too=False):
        if not session.placements:
            return
        folder = filedialog.askdirectory(title="Folder for the plate files (existing plate_NN files are replaced)")
        if not folder:
            return
        name = None
        if slice_too:
            name = ask_slice_name(folder)
            if name is None:                               # cancelled
                return

        def work():
            result = session.export(folder)
            sliced = None
            if slice_too:
                from . import server
                args = {"plates_dir": folder, "printer": session.printer}
                if name:
                    args["name"] = name
                if session.resin:
                    args["resin"] = session.resin
                sliced = server.tool_slice_plates(args)
            return result, sliced

        def done(value):
            result, sliced = value
            if sliced:
                state["sliced_dir"] = folder          # where "Check slices…" opens
            text = f"{result['plates_count']} plates written to\n{folder}"
            if sliced:
                total = sum((s["profile_applied"] or {}).get("printing_time_s", 0) for s in sliced["sliced"])
                names = [Path(s["output"]).name for s in sliced["sliced"]]
                text += f"\n\n{len(names)} print files: {names[0]}" + (f" … {names[-1]}" if len(names) > 1 else "")
                used = sliced.get("settings", {})
                text += f"\nResin: {sliced.get('resin') or 'printer defaults'}"
                if "exposure_time_s" in used:
                    text += f" (exposure {used['exposure_time_s']:g} s"
                    if "first_exposure_time_s" in used:
                        text += f", burn-in {used['first_exposure_time_s']:g} s"
                    text += ")"
                if total:
                    text += f", about {total // 3600} h {total % 3600 // 60:02d} min of printing"
                text += ".\nCheck the first layers in your usual slicer before the first print."
            messagebox.showinfo("nemnest", text)
        run("Slicing… this takes a few minutes" if slice_too else "Writing the plates…", work, done)

    def check_slices():
        """Look at a sliced file layer by layer and list its islands."""
        from . import checkview
        checkview.open_checker(root, start_dir=state.get("sliced_dir"))

    printer_var = tk.StringVar()

    def printer_names():
        return {p.get("name", pid): pid for pid, p in sorted(cfg.list_printers().items())}

    def pick_printer(_event=None):
        pid = printer_names().get(printer_var.get())
        if pid and pid != session.printer.get("id"):
            session.set_printer(pid)
            resin_var.set(session.resin["name"] if session.resin else NO_RESIN)
            state["plate"] = 0
            run("Rearranging…", session.layout)

    resin_var = tk.StringVar()
    NO_RESIN = "Printer defaults"

    def resin_names():
        return {r.get("name", rid): rid for rid, r in sorted(cfg.list_resins().items())}

    def pick_resin(_event=None):
        rid = resin_names().get(resin_var.get())
        if rid != (session.resin or {}).get("id"):
            session.set_resin(rid)

    def refresh_choices():
        """Reload both lists after profiles were added, edited or deleted."""
        printers = cfg.list_printers()
        combo["values"] = list(printer_names())
        current = session.printer.get("id")
        before = (session.printer.get("size_mm"), session.gap)
        session.set_printer(current if current in printers else None)
        printer_var.set(session.printer.get("name", ""))
        resins = cfg.list_resins()
        resin_combo["values"] = [NO_RESIN] + list(resin_names())
        rid = (session.resin or {}).get("id")
        session.resin = dict(resins[rid]) if rid in resins else None
        resin_var.set(session.resin["name"] if session.resin else NO_RESIN)
        if (session.printer.get("size_mm"), session.gap) != before and session.files:
            state["plate"] = 0
            run("Rearranging…", session.layout)
        else:
            refresh()

    def dialog(parent, title):
        win = tk.Toplevel(parent)
        win.title(title)
        win.transient(parent)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=14)
        frame.pack(fill="both", expand=True)
        return win, frame

    def field(frame, row, col, text, value="", width=10):
        ttk.Label(frame, text=text).grid(row=row, column=col, sticky="w", pady=2, padx=(0, 8))
        entry = ttk.Entry(frame, width=width)
        entry.insert(0, "" if value is None else f"{value:g}" if isinstance(value, float) else str(value))
        entry.grid(row=row, column=col + 1, sticky="w", pady=2, padx=(0, 18))
        return entry

    def edit_printer(parent, pid=None, done=None):
        old = cfg.list_printers().get(pid) if pid else None
        win, frame = dialog(parent, "Edit printer" if old else "Add a printer")
        size = (old or {}).get("size_mm") or ["", "", ""]
        px = (old or {}).get("resolution_px") or ["", ""]
        fields = {"name": field(frame, 0, 0, "Name", (old or {}).get("name", ""), 30),
                  "x": field(frame, 1, 0, "Plate width X (mm)", size[0]),
                  "y": field(frame, 2, 0, "Plate depth Y (mm)", size[1]),
                  "z": field(frame, 3, 0, "Maximum height Z (mm)", size[2]),
                  "px": field(frame, 4, 0, "Screen pixels X", px[0]),
                  "py": field(frame, 5, 0, "Screen pixels Y", px[1])}
        ttk.Label(frame, text="Slicing").grid(row=6, column=0, sticky="w", pady=2, padx=(0, 8))
        choices = ["Arranging only"] + list(cfg.SLICE_FORMATS)
        fmt = tk.StringVar(value=((old or {}).get("formats") or ["Arranging only"])[0])
        ttk.Combobox(frame, textvariable=fmt, values=choices, state="readonly", width=16).grid(
            row=6, column=1, sticky="w", pady=2)
        note = "The pixels are only needed for slicing. Choosing a slicing format lets nemnest write\n" \
               "print files for this printer with mslicer: untested unless the profile says otherwise,\n" \
               "so check the first print file in your usual slicer."
        if old and old.get("source") == "built-in":
            note += "\nThis is a built-in profile: your changes are saved as your own copy of it."
        ttk.Label(frame, text=note, foreground="#666", justify="left").grid(
            row=7, column=0, columnspan=2, sticky="w", pady=(8, 10))

        def save():
            try:
                profile = cfg.save_printer(
                    fields["name"].get(), [fields[k].get() for k in "xyz"],
                    [fields["px"].get(), fields["py"].get()],
                    slice_format="" if fmt.get() == choices[0] else fmt.get(), replace_id=pid)
            except ValueError as exc:
                messagebox.showerror("nemnest", f"Please check the values: {exc}", parent=win)
                return
            win.destroy()
            if done:
                done(profile)
        row = ttk.Frame(frame)
        row.grid(row=8, column=0, columnspan=2, sticky="e")
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=6)
        ttk.Button(row, text="Save", command=save).pack(side="left")
        centre(win)
        fields["name"].focus_set()
        win.grab_set()

    def edit_resin(parent, rid=None, done=None):
        old = cfg.list_resins().get(rid) if rid else None
        win, frame = dialog(parent, "Edit resin profile" if old else "Add a resin profile")
        o, st = old or {}, (old or {}).get("settings", {})
        top = ttk.Frame(frame)
        top.grid(row=0, column=0, columnspan=2, sticky="w")
        name = field(top, 0, 0, "Profile name", o.get("name", ""), 44)
        brand = field(top, 1, 0, "Brand", o.get("brand", ""), 24)
        color = field(top, 2, 0, "Colour", o.get("color", ""), 24)
        notes = field(top, 3, 0, "Notes", o.get("notes", ""), 44)
        entries = {}
        groups = (("Burn-in layers", ("first_layers", "first_exposure_time_s", "transition_layers",
                                      "first_wait_before_cure_s")),
                  ("Normal layers", ("layer_height_mm", "exposure_time_s", "lift_distance_mm", "lift_speed_mm_min",
                                     "retract_speed_mm_min", "wait_before_cure_s")))
        short = {"first_layers": "Number of layers", "first_exposure_time_s": "Exposure time (s)",
                 "first_wait_before_cure_s": "Wait before exposure (s)"}
        for col, (title, keys) in enumerate(groups):
            box = ttk.LabelFrame(frame, text=title, padding=8)
            box.grid(row=1, column=col, sticky="nw", padx=(0, 10 if col == 0 else 0), pady=(10, 0))
            for r, key in enumerate(keys):
                entries[key] = field(box, r, 0, short.get(key, cfg.RESIN_SETTINGS[key][0]), st.get(key, ""), 9)
        box = ttk.LabelFrame(frame, text="Resin", padding=8)
        box.grid(row=2, column=0, columnspan=2, sticky="w", pady=(10, 0))
        extras = {"density_g_ml": field(box, 0, 0, "Density (g/ml)", o.get("density_g_ml", ""), 8),
                  "bottle_price": field(box, 0, 2, "Bottle price", o.get("bottle_price", ""), 8),
                  "currency": field(box, 0, 4, "Currency", o.get("currency", ""), 6),
                  "bottle_capacity_l": field(box, 0, 6, "Bottle capacity (l)", o.get("bottle_capacity_l", ""), 6)}
        ttk.Label(frame, text="Leave a setting empty to keep the printer's own default for it.",
                  foreground="#666").grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 10))

        def save():
            try:
                profile = cfg.save_resin(name.get(), {k: e.get() for k, e in entries.items()}, brand.get(),
                                         color.get(), notes.get(), {k: e.get() for k, e in extras.items()},
                                         replace_id=rid)
            except ValueError as exc:
                messagebox.showerror("nemnest", f"Please check the values: {exc}", parent=win)
                return
            win.destroy()
            if done:
                done(profile)
        row = ttk.Frame(frame)
        row.grid(row=4, column=0, columnspan=2, sticky="e")
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=6)
        ttk.Button(row, text="Save", command=save).pack(side="left")
        centre(win)
        name.focus_set()
        win.grab_set()

    def manage():
        """Printers on one side, resin profiles on the other."""
        if state["busy"]:
            return
        win = tk.Toplevel(root)
        win.title("Printers and resins")
        win.transient(root)
        win.minsize(900, 420)
        frame = ttk.Frame(win, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1, uniform="half")
        frame.columnconfigure(1, weight=1, uniform="half")
        frame.rowconfigure(0, weight=1)

        def panel(col, title, columns):
            box = ttk.LabelFrame(frame, text=title, padding=8)
            box.grid(row=0, column=col, sticky="nsew", padx=(0, 6) if col == 0 else (6, 0))
            box.rowconfigure(0, weight=1)
            box.columnconfigure(0, weight=1)
            view = ttk.Treeview(box, columns=[c[0] for c in columns], show="headings", height=14,
                                selectmode="browse")
            for key, text, width, anchor in columns:
                view.heading(key, text=text)
                view.column(key, width=width, anchor=anchor, stretch=key == "name")
            scroll = ttk.Scrollbar(box, orient="vertical", command=view.yview)
            view.configure(yscrollcommand=scroll.set)
            view.grid(row=0, column=0, sticky="nsew")
            scroll.grid(row=0, column=1, sticky="ns")
            buttons_row = ttk.Frame(box)
            buttons_row.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
            return view, buttons_row

        printers_view, printers_row = panel(0, "Printers", (
            ("name", "Name", 200, "w"), ("size", "Plate (mm)", 150, "w"), ("kind", "", 96, "w")))
        resins_view, resins_row = panel(1, "Resin profiles", (
            ("name", "Name", 230, "w"), ("layer", "Layer", 60, "e"), ("exposure", "Exposure", 70, "e"),
            ("burn", "Burn-in", 80, "e")))

        def fill(select_printer=None, select_resin=None):
            printers_view.delete(*printers_view.get_children())
            for pid, pr in sorted(cfg.list_printers().items(), key=lambda kv: kv[1].get("name", kv[0]).lower()):
                kind = "built-in" if pr["source"] == "built-in" else "yours"
                kind += ", slicing" if pr.get("formats") else ""
                printers_view.insert("", "end", iid=pid, values=(
                    pr.get("name", pid), " x ".join(f"{v:g}" for v in pr["size_mm"]), kind))
            resins_view.delete(*resins_view.get_children())
            for rid, rs in sorted(cfg.list_resins().items(), key=lambda kv: kv[1].get("name", kv[0]).lower()):
                st = rs.get("settings", {})
                resins_view.insert("", "end", iid=rid, values=(
                    rs.get("name", rid),
                    f"{st['layer_height_mm']:g} mm" if "layer_height_mm" in st else "",
                    f"{st['exposure_time_s']:g} s" if "exposure_time_s" in st else "",
                    f"{st['first_layers']} x {st['first_exposure_time_s']:g} s"
                    if "first_layers" in st and "first_exposure_time_s" in st else ""))
            for view, wanted in ((printers_view, select_printer or session.printer.get("id")),
                                 (resins_view, select_resin or (session.resin or {}).get("id"))):
                if wanted and view.exists(wanted):
                    view.selection_set(wanted)
                    view.see(wanted)

        def chosen(view):
            picked = view.selection()
            return picked[0] if picked else None

        def printer_saved(profile):
            fill(select_printer=profile["id"])
            win.grab_set()

        def resin_saved(profile):
            fill(select_resin=profile["id"])
            win.grab_set()

        def remove_printer():
            pid = chosen(printers_view)
            if not pid:
                return
            pr = cfg.list_printers()[pid]
            if pr["source"] == "built-in":
                messagebox.showinfo("nemnest", "Built-in printers cannot be deleted. You can edit one: "
                                               "your changes are saved as your own copy.", parent=win)
                return
            if messagebox.askyesno("nemnest", f"Delete the printer \"{pr.get('name', pid)}\"?", parent=win):
                cfg.delete_printer(pid)
                fill()

        def remove_resin():
            rid = chosen(resins_view)
            if rid and messagebox.askyesno(
                    "nemnest", f"Delete the resin profile \"{cfg.list_resins()[rid].get('name', rid)}\"?", parent=win):
                cfg.delete_resin(rid)
                fill()

        def use_selected():
            pid, rid = chosen(printers_view), chosen(resins_view)
            if pid:
                session.set_printer(pid)
            if rid:
                session.set_resin(rid)      # for the printer just chosen
            close()

        def close():
            win.destroy()
            refresh_choices()

        for text, command in (("Add…", lambda: edit_printer(win, None, printer_saved)),
                              ("Edit…", lambda: chosen(printers_view) and edit_printer(win, chosen(printers_view), printer_saved)),
                              ("Delete", remove_printer)):
            ttk.Button(printers_row, text=text, command=command).pack(side="left", padx=(0, 6))
        for text, command in (("Add…", lambda: edit_resin(win, None, resin_saved)),
                              ("Edit…", lambda: chosen(resins_view) and edit_resin(win, chosen(resins_view), resin_saved)),
                              ("Delete", remove_resin)):
            ttk.Button(resins_row, text=text, command=command).pack(side="left", padx=(0, 6))
        printers_view.bind("<Double-1>", lambda _e: chosen(printers_view) and edit_printer(win, chosen(printers_view), printer_saved))
        resins_view.bind("<Double-1>", lambda _e: chosen(resins_view) and edit_resin(win, chosen(resins_view), resin_saved))
        foot_row = ttk.Frame(frame)
        foot_row.grid(row=1, column=0, columnspan=2, sticky="e", pady=(10, 0))
        ttk.Button(foot_row, text="Use selected", command=use_selected).pack(side="left", padx=6)
        ttk.Button(foot_row, text="Close", command=close).pack(side="left")
        win.protocol("WM_DELETE_WINDOW", close)
        fill()
        centre(win)
        win.grab_set()

    button("add", "Add STL…", add_stl)
    button("folder", "Add folder…", add_folder)
    button("remove", "Remove selected", remove_selected)
    button("clear", "Clear", clear_all)
    ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=6)
    button("optimise", "Optimise…", optimise)
    button("export", "Export plates…", export)
    button("slice", "Export and slice…", lambda: export(slice_too=True))
    button("check", "Check slices…", check_slices)
    ttk.Label(bar2, text="Printer").pack(side="left")
    combo = ttk.Combobox(bar2, textvariable=printer_var, values=list(printer_names()), state="readonly", width=34)
    combo.pack(side="left", padx=(6, 16))
    printer_var.set(session.printer.get("name", ""))
    combo.bind("<<ComboboxSelected>>", pick_printer)
    ttk.Label(bar2, text="Resin").pack(side="left")
    resin_combo = ttk.Combobox(bar2, textvariable=resin_var, values=[NO_RESIN] + list(resin_names()),
                               state="readonly", width=40)
    resin_combo.pack(side="left", padx=(6, 16))
    resin_var.set(session.resin["name"] if session.resin else NO_RESIN)
    resin_combo.bind("<<ComboboxSelected>>", pick_resin)
    button("manage", "Printers and resins…", manage, parent=bar2)

    def sync_choices():
        """Show the session's printer and resin in the two lists (after a project was opened)."""
        names = list(printer_names())
        if session.printer.get("name") not in names:
            names.append(session.printer.get("name", ""))        # a plate that only the project knows
        combo["values"] = names
        printer_var.set(session.printer.get("name", ""))
        resin_combo["values"] = [NO_RESIN] + list(resin_names())
        resin_var.set(session.resin["name"] if session.resin else NO_RESIN)

    def open_project():
        if state["busy"]:
            return
        start = str(Path(session.project).parent) if session.project else state.get("sliced_dir")
        path = filedialog.askopenfilename(title="Open a project (or the layout.json of an export)", initialdir=start or None,
                                          filetypes=[("nemnest project", "*.json"), ("All files", "*.*")])
        if not path:
            return
        if session.files and not messagebox.askyesno("nemnest", "Replace the parts on screen with the project?"):
            return

        def done(report):
            sync_choices()
            status.set(f"Opened {Path(path).name}: {report['placed']} parts on {report['plates']} plates")
            if report["missing"]:
                shown = ", ".join(report["missing"][:8]) + (" …" if len(report["missing"]) > 8 else "")
                messagebox.showwarning("nemnest", f"{len(report['missing'])} STL files of this project were not found "
                                                  f"and are left out:\n{shown}\n\nThey are looked for where they were, "
                                                  "and next to the project file.")
        state["plate"] = 0
        run("Opening the project…", lambda: session.load_project(path), done)

    def save_project():
        if state["busy"] or not session.placements:
            return
        start = Path(session.project) if session.project else None
        path = filedialog.asksaveasfilename(title="Save the project", defaultextension=".json",
                                            initialdir=str(start.parent) if start else None,
                                            initialfile=start.name if start else "project.json",
                                            filetypes=[("nemnest project", "*.json")])
        if not path:
            return
        try:
            session.save_project(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("nemnest", str(exc))
            return
        status.set(f"Project saved: {path}")

    buttons["save_project"] = ttk.Button(bar2, text="Save project…", command=save_project)
    buttons["save_project"].pack(side="right")
    buttons["open_project"] = ttk.Button(bar2, text="Open project…", command=open_project)
    buttons["open_project"].pack(side="right", padx=6)

    def whats_new():
        parts = changelog.upto(__version__)       # not the notes of a version still in the making
        if not parts:
            messagebox.showinfo("nemnest", "The notes of the versions are not in this installation.")
            return
        notes_window(root, tk, ttk, centre, "What's new", f"nemnest {__version__}", changelog.as_text(parts),
                     url="https://github.com/nemwiper/nemnest/releases")
    buttons["news"] = ttk.Button(bar2, text="What's new", command=whats_new)
    buttons["news"].pack(side="right", padx=(0, 6))

    def greet_after_update():
        try:
            had_config = cfg.config_path().is_file()
            parts = news_to_show(session.config, had_config)
            if session.config.get("last_version") != __version__:
                session.config["last_version"] = __version__
                cfg.save_config({"last_version": __version__})
        except Exception:
            return                          # never in the way of opening the window
        if not parts:
            return

        def keep(on):
            session.config["show_whats_new"] = on
            cfg.save_config({"show_whats_new": on})
        notes_window(root, tk, ttk, centre, "nemnest was updated", f"What's new in nemnest {__version__}",
                     changelog.as_text(parts) if len(parts) > 1 else parts[0]["notes"],
                     toggle=("Show this after each update", True, keep))


    # ---- plate navigation: wheel, arrows, page keys
    def wheel(event):
        go(-1 if (getattr(event, "delta", 0) > 0 or getattr(event, "num", 0) == 4) else +1)
    for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        canvas.bind(sequence, wheel)
    for keys, step in ((("<Left>", "<Up>", "<Prior>"), -1), (("<Right>", "<Down>", "<Next>"), +1)):
        for key in keys:
            root.bind(key, lambda _e, s=step: go(s) if not isinstance(root.focus_get(), (ttk.Entry, ttk.Combobox, ttk.Treeview)) else None)
    root.bind("<Home>", lambda _e: go(0, absolute=0))
    root.bind("<End>", lambda _e: go(0, absolute=session.n_plates - 1))
    tree.bind("<Delete>", lambda _e: remove_selected())

    def dropped(event):
        paths = root.tk.splitlist(event.data)
        if not paths:
            return
        if state["busy"]:
            status.set("Busy: drop the files again when this is done")
            return
        if not any(Path(p).is_dir() or str(p).lower().endswith(".stl") for p in paths):
            status.set("Nothing to import: drop STL files or folders")
            return
        importing(lambda: session.add_paths(paths))
    state["dropped"] = dropped        # also reachable without a real drag (tests)
    if can_drop:
        for widget in (root, canvas, tree):
            widget.drop_target_register(DND_FILES)
            widget.dnd_bind("<<Drop>>", dropped)

    def resized(_event):
        if state["resize"]:
            root.after_cancel(state["resize"])
        state["resize"] = root.after(120, draw)
    canvas.bind("<Configure>", resized)

    setup_updates(root, tk, ttk, messagebox, body, state, centre)
    root.after(600, greet_after_update)

    projects = [p for p in (argv or []) if str(p).lower().endswith(".json")]
    if projects:
        try:
            session.load_project(projects[0])
        except ValueError as exc:
            root.after(300, lambda: messagebox.showerror("nemnest", str(exc)))
    else:
        session.add_paths(argv or [])
        if session.files:
            session.layout()
            root.after(400, look_for_trims)
    root.after(50, refresh)
    root.after(80, poll)
    root.mainloop()
    return 0


def setup_updates(root, tk, ttk, messagebox, body, state, centre):
    """Look for a newer release in the background and offer it in a banner
    above the plate. Installing asks first, downloads with a progress bar,
    then closes the window; a script swaps the files and reopens nemnest."""
    import webbrowser
    from . import update

    config = cfg.load_config()
    if not config.get("check_updates", True) or os.environ.get("NEMNEST_NO_UPDATE_CHECK"):
        return
    found: queue.Queue = queue.Queue()

    def look():
        try:
            found.put(("check", update.check()))
        except Exception:
            found.put(("check", None))          # offline or GitHub unreachable: say nothing
    threading.Thread(target=look, daemon=True).start()

    banner = ttk.Frame(root, padding=(10, 6))
    message = tk.StringVar()
    ttk.Label(banner, textvariable=message).pack(side="left")
    buttons = ttk.Frame(banner)
    buttons.pack(side="right")

    def show(rel):
        tag = rel["tag"]
        for child in buttons.winfo_children():
            child.destroy()
        if rel["action"] == "install":
            message.set(f"nemnest {tag} is available (you have {__version__}).")
            ttk.Button(buttons, text="Update and restart…", command=lambda: install(rel)).pack(side="left", padx=4)
        elif rel["action"] == "pip":
            message.set(f"nemnest {tag} is available. Update with: "
                        f"pip install --upgrade git+https://github.com/{update.REPO}@{tag}")
        else:
            message.set(f"nemnest {tag} is available (you have {__version__}).")
        ttk.Button(buttons, text=f"What's new in {tag}", command=lambda: news(rel)).pack(side="left", padx=4)
        ttk.Button(buttons, text="Not now", command=banner.pack_forget).pack(side="left", padx=4)
        banner.pack(side="top", fill="x", before=body)

    def news(rel):
        if not rel.get("notes", "").strip():
            webbrowser.open(rel["url"])
            return
        notes_window(root, tk, ttk, centre, "What's new", f"nemnest {rel['tag']}", rel["notes"], url=rel["url"])

    def install(rel):
        if state["busy"]:
            messagebox.showinfo("nemnest", "Wait for the current task to finish, then update.")
            return
        if not messagebox.askyesno(
                "Update nemnest",
                f"Download nemnest {rel['tag']} and restart?\n\nParts in the window that are not "
                "exported will be lost. Exported plates and your settings are kept."):
            return
        win = tk.Toplevel(root)
        win.title("Updating nemnest")
        win.transient(root)
        win.resizable(False, False)
        win.protocol("WM_DELETE_WINDOW", lambda: None)      # nothing to cancel halfway safely
        frame = ttk.Frame(win, padding=14)
        frame.pack()
        text = tk.StringVar(value=f"Downloading nemnest {rel['tag']}…")
        ttk.Label(frame, textvariable=text, width=44).pack(anchor="w")
        bar_ = ttk.Progressbar(frame, length=360, maximum=1000, mode="determinate")
        bar_.pack(pady=8)
        centre(win)
        state["busy"] = True
        share = {"done": 0, "total": 0}

        def work():
            try:
                found.put(("ready", update.prepare(
                    rel, lambda d, t: share.update(done=d, total=t))))
            except Exception as exc:
                found.put(("failed", exc))
        threading.Thread(target=work, daemon=True).start()
        state["update_win"] = (win, bar_, text, share)
        root.after(150, poll_updates)       # the check's polling has stopped: restart it

    def poll_updates():
        try:
            kind, value = found.get_nowait()
        except queue.Empty:
            if state.get("update_win"):
                _, bar_, _, share = state["update_win"]
                if share["total"]:
                    bar_["value"] = int(1000 * share["done"] / share["total"])
            root.after(150, poll_updates)
            return
        if kind == "check":
            if value:
                show(value)
            return                          # nothing else will come unless the user installs
        win = state.pop("update_win")[0]
        win.destroy()
        state["busy"] = False
        if kind == "failed":
            messagebox.showerror("nemnest", f"The update was not installed.\n\n{value}")
            return
        new, target, work = value
        try:
            update.start_install(new, target, work)
        except Exception as exc:
            messagebox.showerror("nemnest", f"The update was not installed.\n\n{exc}")
            return
        root.destroy()

    root.after(150, poll_updates)


if __name__ == "__main__":
    raise SystemExit(main())
