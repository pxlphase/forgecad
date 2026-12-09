# ForgeCAD

Autonomous text- and multi-view-to-CAD pipeline that converts engineering prompts and orthographic projections into topology-verified `.STEP` boundary-representation (B-Rep) solids via `OpenCV` 2D metrology, open-weight vision-language/code models (`Qwen2.5-Coder`, `Qwen2-VL`), self-healing `CadQuery` (`OpenCascade`) verification, and 24-rotation $SO(3)$ ICP scoring.

![ForgeCAD Diagnostic Overview](assets/overview.png)

## System Architecture

![ForgeCAD System Architecture](assets/architecture.svg)

The system separates deterministic geometric guarantees from stochastic code generation across five stages:

1. **Prompt & Multi-View Parsing (`standards_kb.py`, `multiview_generator.py`):** Extracts dimensional constraints, ISO/DIN/NEMA fastener tolerances, and 8 canonical orthographic/isometric views (`front`, `right`, `back`, `left`, `top`, `bottom`, `iso1`, `iso2`) with known $4\times 4$ camera extrinsics.
2. **Deterministic Metrology & Visual-Hull Floor (`metrology.py`, `pixal3d_reconstructor.py`):** Computes silhouette aspect ratios, Canny edge maps, and ray-carved signed-distance fields (SDF) with orthogonal bore detection, establishing a valid single-solid baseline even before LLM refinement.
3. **Open-Weight Synthesis & Global-Coordinate DSL (`orchestrator.py`, `safe_cq.py`):** Prompts local models via `Ollama` or Hugging Face (`Qwen2.5-Coder`, `Qwen2-VL`) against `SafeCADHelper` (`fc`), a global-coordinate `CadQuery` wrapper that eliminates 2D sketch-plane axis inversions and injects an automatic `EPS = 0.02 mm` boolean overcut on subtractive cuts.
4. **Self-Healing OpenCascade Verifier (`safe_cq.py`, `inspector.py`, `param_optimizer.py`):** Transparently monkey-patches `cq.Workplane.fillet` and `chamfer` to step down oversized radii (`0.85x` down to `0.08x`) whenever `BRepCheck_Analyzer` rejects a topological mutation, classifies internal cylindrical holes vs. external bosses via UV-midpoint surface normal dot products (`BRepAdaptor_Surface`), and refines continuous `PARAMS` via derivative-free compass search (`CADFit`).
5. **Rigid `SE(3)` Registration & Export (`pose_normalizer.py`, `sphere_forge_scorer.py`):** Evaluates candidate solids across all 24 proper octahedral cube rotations ($\det(R) = +1$) plus PCA inertia axes with Kabsch SVD ICP refinement before exporting a single watertight `.STEP` solid.

## Quantitative Results

### 1. Sphere Forge #1 Competition Benchmark (Munich, Nov 2026)

Evaluated across the 9 official hidden-target mechanical parts from Sphere Energy's 44-hour Munich hackathon under the rigid $SE(3)$ competition metric (rotation and translation only; no scaling or mirroring; non-solid or multi-body STEP files score `0.000`):

$$\text{Score} = 0.30 \cdot \text{IoU}_{\text{vol}} + 0.30 \cdot \text{F1}_{\text{surf}} + 0.20 \cdot S_{\text{dim}} + 0.20 \cdot S_{\text{holes}}$$

*(Competition harness co-developed during the sprint in [`rumutaydin/sphere-forge-agent`](https://github.com/rumutaydin/sphere-forge-agent); consolidated into the standalone `forgecad` package and FastAPI/Docker service below.)*

| Pipeline Configuration | Valid STEP Solids | Exact Hole Match | Mean Score (9 Parts) | Peak Part Score |
| :--- | :---: | :---: | :---: | :---: |
| Envelope bounding-box baseline (`bbox_baseline`) | 9 / 9 | 3 / 9 | `0.320` | `0.485` |
| Unconstrained open-weight LLM CadQuery (`00-qwen-picked`, no floor) | 9 / 9 | 6 / 9 | `0.658` | `0.942` |
| Deterministic visual-hull + silhouette carving + bore drilling (`06-no-model-depth`) | 9 / 9 | 9 / 9 | `0.856` | `0.985` |
| Hybrid 2-pass visual-hull + local Qwen face/cut synthesis (`05-faces-qwen-think-cuts`) | 9 / 9 | 9 / 9 | `0.870` | `0.997` |
| **Hybrid 27B VLM + pocket/chamfer synthesis (`14-pockets`, best leaderboard run)** | **9 / 9** | **9 / 9** | **`0.877`** | **`0.997`** |

Per-part breakdown on the documented 9-part hybrid evaluation (`05-faces-qwen-think-cuts`, mean `0.870`):

| Part ID | Mechanical Part | Tier (Target Faces) | Score | Primary Geometric Driver / Residual Error |
| :---: | :--- | :--- | :---: | :--- |
| `part_1` | Camshaft Retainer Bracket | Simple (9 faces) | `0.993` | Exact planar envelope and through-bore registration |
| `part_2` | Poppet Valve | Simple (9 faces) | `0.939` | Stem-to-head fillet transition discretization |
| `part_3` | Crankshaft Bushing | Simple (14 faces) | **`0.997`** | Coaxial cylindrical bore and outer sleeve symmetry |
| `part_4` | Three-Throw Crankshaft | Medium (53 faces) | `0.913` | Multi-axis crank web silhouettes + axial journal cuts |
| `part_5` | Cylinder Head | Medium (66 faces) | `0.840` | Occluded internal valve-pocket depth ambiguity |
| `part_6` | Conical Finned Air Filter | Medium (88 faces) | `0.658` | Radial fin array (`N` spline/tapered fins) under-resolved by 6-axis carving |
| `part_7` | Angled-Bore Bracket | Complex (142 faces) | `0.708` | Off-axis oblique bore invisible to axis-aligned orthographic silhouettes |
| `part_8` | Hydraulic Pump Body | Complex (152 faces) | `0.937` | High volumetric compactness + exact orthogonal port counts |
| `part_9` | V6 Engine Block | Complex (180 faces) | `0.844` | V-bank valley pockets approximated via stepped boolean cuts |

### 2. ForgeCAD 10-Task Parametric & Image2CAD Suite

Local deterministic regression benchmark (`benchmark_results/benchmark_report.md`) evaluating `CADTests` topological assertions, 24-rotation ICP Volumetric IoU, bidirectional Chamfer Distance, and surface F1 @ 2%:

| Task ID | Modality | Valid B-Rep | `CADTests` | ICP-24 Volumetric IoU | Chamfer ($\times 10^3$) | F1 @ 2% | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1_filleted_mounting_plate` | Prompt | PASS | 100% | `0.950` | `0.176` | `96.5%` | 1,906 |
| `L2_flanged_hub_coupling` | Prompt | PASS | 100% | `0.935` | `0.299` | `93.0%` | 2,054 |
| `L2_reinforced_l_bracket` | Prompt | PASS | 100% | `0.955` | `0.312` | `92.2%` | 1,429 |
| `L3_counterbored_pillow_block` | Prompt | PASS | 100% | `0.974` | `0.139` | `99.6%` | 1,311 |
| `L3_conical_reducer_nozzle` | Prompt | PASS | 100% | `0.979` | `0.271` | `95.0%` | 1,357 |
| `L4_nema17_standard_mount_plate` | Prompt | PASS | 100% | `0.975` | `0.197` | `98.5%` | 1,503 |
| `L4_spur_gear_keyway` | Prompt | PASS | 100% | `0.958` | `0.319` | `92.5%` | 2,339 |
| `L5_extruded_fin_heatsink` | Prompt | PASS | 100% | `0.947` | `0.366` | `88.7%` | 1,428 |
| `Image2CAD_u_clevis_bracket` | Image + Prompt | PASS | 100% | `0.910` | `0.289` | `95.5%` | 11,783 |
| `Image2CAD_cross_pipe_manifold` | Image + Prompt | PASS | 100% | `0.968` | `0.272` | `94.9%` | 20,541 |
| **Mean / Median Summary** | **10 Tasks** | **10 / 10** | **100%** | **`0.955` (Mean)** | **`0.280` (Median)** | **`94.6%`** | **4,565** |

## Quickstart

```bash
# 1. Create virtual environment and install package
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e .

# 2. Run B-Rep kernel, 24-rotation ICP, Sphere Forge scorer, and FastAPI smoke tests
pytest -q tests/

# 3. Generate a verified STEP solid from the CLI
forgecad generate \
  --name flanged_coupling \
  --prompt "Flanged coupling: 100 mm outer flange (12 mm thick), 52 mm hub (40 mm height), 28 mm bore, 6x 8 mm holes on 76 mm BCD" \
  --out-dir outputs

# 4. Reproduce the 10-task hidden-target evaluation suite
forgecad benchmark --out-dir benchmark_results

# 5. Launch the FastAPI 3D Studio & REST evaluator (or run via Docker)
forgecad serve --host 0.0.0.0 --port 8000
# Docker alternative:
# docker build -t forgecad . && docker run --rm -p 8000:8000 forgecad
```

## Limitations & Failure Modes

- **Radial fin arrays and freeform B-splines (`part_6`, `0.658`):** Six-axis orthographic visual-hull carving cannot resolve closely spaced radial fins (`Conical Finned Air Filter`) because adjacent fins occlude one another across `front`/`right`/`back`/`left` projections, collapsing into a solid frustum unless an explicit `polarArray` fin loop is synthesized by the VLM.
- **Oblique off-axis bores (`part_7`, `0.708`):** Cylindrical through-holes drilled at non-orthogonal angles (e.g., $30^\circ$–$60^\circ$ relative to principal axes) project as foreshortened ellipses or disappear inside orthographic silhouettes. Recovering them requires cross-referencing isometric views (`iso1`, `iso2`) with learned depth/normal maps (`mv-adapter` / `CADReasoner`) rather than axis-aligned mask carving.
- **Occluded blind-pocket depths (`part_5`, `0.840`; `part_9`, `0.844`):** Without X-ray wireframe views or depth maps, internal blind cavities (`Cylinder Head` combustion pockets, `V6 Engine Block` valley) have under-determined depth from RGB silhouettes alone; the 2D surrogate scorer can saturate (`>0.95` silhouette IoU) while true 3D volumetric IoU lags due to internal mass offset.
- **OpenCascade boolean kernel fragility near tangent intersections:** Coplanar or nearly tangent cylinder-to-cylinder unions/cuts frequently trigger `StdFail_NotDone` or produce multi-body compounds (`num_solids > 1`). While `SafeCADHelper` (`EPS = 0.02 mm` overcut) and `safe_fillet` radius bisection eliminate crashes on standard prismatic/rotational features, complex multi-body sweeps still require fallback to the last `BRepCheck_Analyzer`-verified solid.
