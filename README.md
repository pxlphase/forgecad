# ForgeCAD

Local-LLM and multi-view CAD pipeline that turns text briefs and orthographic views into single-solid `.STEP` files. Built around Sphere Energy's **Sphere Forge #1** hackathon in Munich (Nov 2026, co-developed with [`rumutaydin/sphere-forge-agent`](https://github.com/rumutaydin/sphere-forge-agent)) and packaged here as a standalone `CadQuery` / `OpenCascade` toolkit and FastAPI service.

<p>
  <img src="assets/sphere_forge_context.png" width="48%" alt="Sphere Forge hidden target part in V6 engine context" />
  <img src="assets/sphere_forge_pump.png" width="48%" alt="Sphere Forge hydraulic pump body target geometry" />
</p>

## Approach

Writing raw `CadQuery` from scratch with an LLM breaks frequently under strict B-Rep evaluation (non-manifold solids, `StdFail_NotDone` fillet crashes, flipped 2D sketch axes, or multi-body compounds that score `0.0`). `ForgeCAD` pairs a deterministic geometric floor with constrained open-weight synthesis:

- **Metrology & visual-hull floor (`forgecad/vision/`):** `OpenCV` silhouette/edge metrology and 6-view ray-SDF carving with orthogonal bore detection lock in envelope dimensions and through-hole counts before LLM refinement.
- **Global-frame DSL & self-healing kernel (`forgecad/kernel/`):** `SafeCADHelper` (`fc`) works directly in world `(X, Y, Z)` coordinates with an automatic `0.02 mm` boolean overcut. `safe_fillet` and `safe_chamfer` step down oversized radii whenever `BRepCheck_Analyzer` rejects a topological edit, and `inspector.py` separates cylindrical holes from bosses via UV-midpoint surface normals (`BRepAdaptor_Surface`).
- **Rigid `SE(3)` registration (`pose_normalizer.py`, `sphere_forge_scorer.py`):** Evaluates candidates across all 24 proper cube rotations (`SO(3)`) plus PCA axes with Kabsch ICP before `.STEP` export.

## Benchmarks

### Sphere Forge #1 Official 9-Part Evaluation
Rigid `SE(3)` alignment (no scaling, no mirroring): `0.30 * volume + 0.30 * surface + 0.20 * dimensions + 0.20 * holes`.

| Run | Valid STEP | Exact Holes | Mean (9 Parts) | Peak Part |
| :--- | :---: | :---: | :---: | :---: |
| Bounding-box baseline | 9 / 9 | 3 / 9 | `0.320` | `0.485` |
| Unconstrained open-weight LLM (`Qwen`, no floor) | 9 / 9 | 6 / 9 | `0.658` | `0.942` |
| Deterministic visual-hull + silhouette carving + bores | 9 / 9 | 9 / 9 | `0.856` | `0.985` |
| Hybrid visual-hull + local `Qwen` face/cut synthesis | 9 / 9 | 9 / 9 | `0.870` | `0.997` |
| **Hybrid VLM + pocket/chamfer synthesis (`14-pockets`)** | **9 / 9** | **9 / 9** | **`0.877`** | **`0.997`** |

Selected parts (`05-faces-qwen-think-cuts`): Crankshaft Bushing `0.997`, Camshaft Retainer `0.993`, Poppet Valve `0.939`, Hydraulic Pump Body `0.937`, Three-Throw Crankshaft `0.913`, V6 Engine Block `0.844`, Cylinder Head `0.840`, Angled-Bore Bracket `0.708`, Conical Finned Air Filter `0.658`.

### Local 10-Task Regression Suite (`benchmark_results/`)
- **Valid B-Rep & `CADTests` pass rate:** `10 / 10` (`100%`)
- **Mean 24-rotation ICP Volumetric IoU:** `95.5%` (median Chamfer $\times 10^3$: `0.280`, mean F1 @ 2%: `94.6%`)

## Usage

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .

pytest -q tests/

forgecad generate --name coupling \
  --prompt "Flanged coupling: 100 mm flange (12 mm thick), 52 mm hub (40 mm high), 28 mm bore, 6x 8 mm holes on 76 mm BCD" \
  --out-dir outputs

forgecad serve --host 0.0.0.0 --port 8000
# or: docker build -t forgecad . && docker run --rm -p 8000:8000 forgecad
```

## Known Failure Modes

- **Self-occluding radial fins (`0.658` on `part_6`):** Orthogonal silhouettes merge the gaps between radial cooling fins into a solid frustum unless an explicit `polarArray` cut is synthesized.
- **Off-axis oblique bores (`0.708` on `part_7`):** Non-orthogonal bores disappear in axis-aligned masks and require isometric ellipse fitting or learned depth/normal maps.
- **Blind-pocket depth ambiguity (`0.840` on `part_5`):** External RGB silhouettes saturate near `1.0` 2D IoU regardless of internal cavity depth without wireframe or depth supervision.
