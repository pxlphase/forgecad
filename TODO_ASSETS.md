# Asset Capture Checklist (`forgecad`)

`assets/overview.png` (multi-part diagnostic benchmark grid) and `assets/architecture.svg` (system pipeline diagram) are already generated and committed.

## Optional Screen Recording to Add Later

- **Target path:** `assets/demo.gif` (or `assets/demo.mp4` <= 8 MB)
- **Duration & resolution:** 10–15 seconds, `1280x720` @ 24 fps
- **Exact sequence to record:**
  1. Launch `forgecad serve --port 8000` and open `http://localhost:8000`.
  2. Enter a mechanical part prompt (e.g., *"Flanged shaft coupling with 100 mm outer flange, 52 mm raised hub, 28 mm central bore, and 6x 8 mm polar bolt holes on a 76 mm bolt circle"*) or drop a multi-view orthographic PNG.
  3. Capture the live B-Rep compilation (`BRepCheck_Analyzer: VALID`, `Solids: 1`, `Holes: 7`), orbit the WebGL 3D solid once, click the top planar face to trigger a direct `through_hole` or `fillet` operation, and show the `.STEP` export download.
  4. Once recorded, place at `assets/demo.gif` and replace `assets/overview.png` on line 5 of `README.md` if preferred.
