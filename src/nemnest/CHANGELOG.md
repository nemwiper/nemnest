# What's new in nemnest

The newest version comes first. The window shows these notes when an update
is offered and once after it has been installed.

## 0.3.3 (unreleased)

- **A raft a little larger than the plate.** When a part fits the plate at no angle, nemnest looks for the angle at which the supports and the model fit and only the raft sticks out. If there is one, it asks whether to place the part that way: the strip outside the plate, a millimetre or two of raft, is cut off at the plate edge and everything else prints as it is. From the command line: `nemnest arrange --trim-oversize`.
- **Files with broken triangles load.** Some exporters write a few triangles whose coordinates are not numbers. nemnest stopped on such a file; now it leaves those triangles out, as slicers do, and they are not written to the plates either.

## 0.3.2 (2026-12-26)

- **Name your print files.** *Export and slice* asks for a name: the sliced files become `Name_01.goo`, `Name_02.goo` and so on, instead of `plate_01.goo`. Leave it empty to keep the old names. From the command line: `nemnest slice --name`.
- **Projects.** *Save project* stores the parts, their plates and positions, the printer and the resin in one file; *Open project* brings them back exactly as they were. The `layout.json` of any earlier export opens as a project too.
- **What's new.** The update bar shows what a new version brings before you install it, and nemnest shows these notes once after an update. They are always under the *What's new* button.

## 0.3.1 (2026-12-12)

- **Parts that only fit turned are turned.** A part that is too long for the plate as it stands, but fits after a small turn, is now turned by the smallest angle that works instead of being refused.
- **Fast slice check in the downloads.** The Windows and macOS programs now include the fast reader of sliced layers, which 0.3.0 left out by mistake.
- **Island size in mm².** The slice check takes its threshold in square millimetres, so it means the same on every printer. The default is 0.5 mm²: smaller islands are not reported.

## 0.3.0 (2026-11-18)

- **Check slices.** A new window looks for islands in sliced files: areas of a layer with nothing under them to hold on to. It lists them by layer and shows each layer with the island marked. A plate of about 3,000 layers at 16K takes a few seconds.
- **Printers and resins.** Add, change and remove printers and resin profiles from the window. A resin profile holds exposure, layer height, lift and price; the resin you choose is remembered for each printer.

## 0.2.4 (2026-11-16)

- Each download now carries proof that it was built by GitHub from the public source.

## 0.2.3 (2026-11-16)

- **Updates from inside the program.** The Windows and macOS programs tell you when a new version is out and can install it. An update is installed only if it is signed with the maintainer's key.

## 0.2.2 (2026-11-16)

- **macOS program.** A standalone nemnest for Apple Silicon and Intel Macs.

## 0.2.1 (2026-11-16)

- Plates that are not full are centred on the build plate.
- The gap between parts can be changed in the settings.

## 0.2.0 (2026-11-15)

- **A window.** Add STL files and see the plates from above, one plate per screen. Parts are placed as they come; *Optimise* searches for fewer plates, with a progress bar and the best result so far.
- Drag files and folders onto the window.
- A standalone Windows program: no Python needed.
- 36 more printer profiles for arranging.
- Part numbers in the previews sit on the part itself, not in the empty middle of a ring or a horseshoe.

## 0.1.0 (2026-11-15)

- First release: arranges pre-supported STL files on as few build plates as possible, from the command line or as an MCP server, and slices them for the Elegoo Saturn 4 Ultra 16K.
