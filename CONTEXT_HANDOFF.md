# ForgeCAD — Master Portable Context & LLM Handoff Bible (`CONTEXT_HANDOFF.md`)

> **HOW TO USE THIS FILE IN A NEW CHAT OR ANOTHER LLM (ChatGPT, Claude, Gemini, Cursor, Antigravity):**
> Attach or paste this file (`CONTEXT_HANDOFF.md`) at the start of any new conversation. It contains the complete context, competition specifications, 2025–2026 SOTA literature synthesis, mathematical formulas, OpenCascade/CadQuery edge-case defenses, 6-subagent architecture, 18 parametric industrial templates, engineering standards KB, ForgeCAD v3.0 6-Stage Segmented 3D-to-CAD Pipeline, StageVRAMOrchestrator, Sphere Forge official hackathon scorer, and live links to your GitHub repo (`https://github.com/pxlphase/forgecad`) and Google Drive (`TOY/` folder `1DLoY2GMyz_lu0NGpHD_yri1ghpad70Fm`).

---

## 1. Mission & Competition Context

- **Event**: **Sphere Forge #1: Prompt to CAD | Agentic CAD Hackathon** (`https://forge.sphere-intelligence.eu/`, Munich, Germany — keynotes by NVIDIA and BMW Group).
- **Challenge Statement**:
  *"Build an AI agent that turns a design brief and technical views (8 orthographic views: Front, Back, Left, Right, Top, Bottom, Iso 1, Iso 2) into a precise CAD solid (`outputs/<id>.step`, in mm). Position and orientation don't matter; shape, size, holes and handedness do."*
- **Deliverable**: Exactly **one solid per part** (`outputs/<id>.step`). A missing, broken, or non-solid file scores 0 for that part.
- **Official Scoring Formula**:
  $$\text{score} = 0.30 \cdot \text{volume} + 0.30 \cdot \text{surface} + 0.20 \cdot \text{dimensions} + 0.20 \cdot \text{holes}$$
  - **Volume overlap (30%)**: Overall form match.
  - **Surface match (30%)**: Distance to surface checked at 0.5–10% of part size after $SE(3)$ rigid alignment (rotation + translation only; NO scaling, NO mirroring).
  - **Dimensions (20%)**: Envelope accuracy (2% off loses 10%, 20% off loses all).
  - **Holes (20%)**: Exact through-hole count match from CAD topology.
- **Hardware & Infrastructure Available**:
  - **NVIDIA Brev Cloud Compute (`40 GB – 100 GB VRAM`)**: A100 (40/80GB), H100 (80GB), L40S (48GB) running concurrent diffusion and reconstruction stages via `StageVRAMOrchestrator(profile="ultra_brev_40_100gb")`.
  - **Hackathon Server GPU (`16 GB – 24 GB VRAM`)**: RTX 4090 / L4 / A10G running staged VRAM lifecycle offloading (`StageVRAMOrchestrator(profile="server_16_24gb")`).
  - **Local Windows Rig (`8 GB VRAM`)**: RTX 4060 (8GB) running sequential offload, Ollama 8B models, and deterministic geometric fallbacks (`StageVRAMOrchestrator(profile="local_8gb")`).
  - **Private GitHub Repository**: `https://github.com/pxlphase/forgecad`
  - **Google Drive Storage (5 TB)**: Folder `TOY/` (`https://drive.google.com/drive/folders/1DLoY2GMyz_lu0NGpHD_yri1ghpad70Fm`, ID: `1DLoY2GMyz_lu0NGpHD_yri1ghpad70Fm`).

---

## 2. 2025–2026 SOTA Literature Synthesis & What Existing Models Miss

| Research System | Date / Venue | Core Mechanism | Critical Flaw We Solved in `ForgeCAD` |
| :--- | :--- | :--- | :--- |
| **`cadrille`** (`maksimko123/cadrille-rl`) | May 2025 (`arXiv:2505.22914`) | `Qwen2-VL-2B` fine-tuned with Online RL (`Dr. CPPO`) on point clouds, multi-view images, and text. | Trained predominantly on legacy Sketch+Extrude shapes; struggles on explicit ISO/NEMA/DIN engineering standards and continuous dimension tuning. |
| **`CADEvolve`** (`kulibinai/cadevolve-rl1`) | Feb 2026 (`arXiv:2602.16317`) | Program evolution expanding `CadQuery` beyond extrude to revolve, loft, sweep, fillet, chamfer, and patterns (`93.1%` IoU on `CADEvolve-Bench`). | Direct one-shot generation still suffers from unguarded `.fillet(r)` crashes and slight aspect-ratio drift from 2D images. |
| **`CADReasoner`** (`kulibinai/cadreasoner`) | CVPR 2026 | Test-time iterative `CadQuery` program editing using target vs. rendered candidate image pairs (`96.65%` median IoU on `MV2Cyl`). | Lacks symbolic B-Rep topology introspection (cannot tell *why* a hole is blind vs. through or by how many millimeters a dimension is off). |
| **`CADENA`** (`kulibinai/cadena`) | Aug 2026 (`arXiv:2608.00799`) | Stepwise operation-by-operation CSG decomposition with residual visual feedback (`77.7%` mean IoU on 3,396 real mechanical parts in `CADENA-Bench`). | Requires 3D mesh/point-cloud residuals at each step; for single-image/text inputs, we adapted its CSG feature-tree decomposition into `TopologyPlannerSubAgent`. |
| **`CADFit`** | Mar 2026 (`arXiv:2603.16400`) | Separates **Discrete Program Structure Generation** from **Continuous Parameter Optimization** (`91.85%` IoU). | Standard `scipy.optimize.minimize(method="Powell")` wastes 15+ evaluations line-searching a single parameter. We replaced it with **Finite-Difference Bounding-Box Jacobian Jumping + Adaptive Compass Search**. |
| **`Vision2CAD` & `Ortho2CAD`** | Mar 2026 (`arXiv:2603.20545`, `2603.13339`) | Decouples VLM semantic planning from deterministic OpenCV 2D metrology (aspect ratio, Hough lines, Ransac ellipses). | Implemented in `forgecad/vision/metrology.py` (`analyze_input_image`) to seed exact geometric ratios before LLM generation. |
| **`CADTestBench` & `Text2CAD-Bench`** | Mar–May 2026 (`arXiv:2603.11226`, `2605.18430`) | Evaluates CAD via executable B-Rep unit tests (`CADTests`) across `L1`–`L4` difficulty levels. | Built directly into our self-verification critic (`forgecad/eval/cad_tests.py`) so the agent catches errors *without* needing access to the hidden target part. |

---

## 3. Critical OpenCascade & Geometric Scoring Traps Solved in `ForgeCAD`

1. **Silent OpenCascade Fillet Corruption (`BRepCheck_Analyzer` Trap)**:
   - *Flaw*: Calling `cq.Workplane.fillet(r)` with a borderline or slightly oversized radius on a subset of edges can return without raising `StdFail_NotDone`, yet silently produce a self-intersecting, invalid B-Rep (`BRepCheck_Analyzer(shape.wrapped).IsValid() == False`) whose bounding box explodes by $10\times$.
   - *Our Solution* ([`safe_cq.py`](file:///home/antigravity/forgecad/forgecad/kernel/safe_cq.py)): `safe_fillet` and `safe_chamfer` wrap `cq.Workplane.fillet` / `.chamfer`. Every candidate fillet (`[1.0, 0.85, 0.70, 0.55, 0.40, 0.25, 0.10] * r`) is validated via `_is_valid_modified_solid(orig_wp, mod_wp)`, which checks BOTH `BRepCheck_Analyzer(s).IsValid()` AND that bounding-box extents did not bloat by $>5\%$.
2. **Exact Internal Hole vs. External Cylindrical Boss Classification**:
   - *Flaw*: For a full $360^\circ$ cylindrical face in OpenCascade, `face.Center()` lies in empty space on the cylinder's central axis, making radial vectors from `face.Center()` equal to zero — causing naive inspectors to misclassify outer cylindrical hubs/bosses as holes.
   - *Our Solution* ([`inspector.py`](file:///home/antigravity/forgecad/forgecad/kernel/inspector.py)): We evaluate a point directly on the curved cylinder surface at UV midpoint `(0.5 * (u0 + u1), 0.5 * (v0 + v1))` via `BRepAdaptor_Surface.Value(u_mid, v_mid)`, compute the outward vector from the cylinder axis `radial_out = surf_pt - axis_proj_pt`, and take the dot product with the oriented B-Rep face normal `face.normalAt(surf_pt)`:
     $$\text{is\_internal\_hole} \iff \vec{n}_{\text{surf}} \cdot \vec{r}_{\text{out}} < 0$$
3. **Coplanar Boolean Slivers & Sketch-Plane 2D Axis Inversions**:
   - *Flaw*: Subtracting a cylinder of height $H$ from a plate of height $H$ leaves $0.000\text{ mm}$ coplanar caps that cause non-manifold STL exports; chaining `.faces(">X").workplane().hole(...)` frequently swaps local $(u,v)$ coordinates.
   - *Our Solution* ([`SafeCADHelper` (`fc`) in `safe_cq.py`](file:///home/antigravity/forgecad/forgecad/kernel/safe_cq.py)): Pre-injected into every `CadQuery` execution namespace with global 3D coordinates and automatic $\epsilon = 0.02\text{ mm}$ boolean overcut:
     - `fc.box(dx, dy, dz, center=(cx, cy, cz))`
     - `fc.cylinder(radius, height, center=(cx, cy, cz), axis=(ax, ay, az), centered=True)`
     - `fc.cut_through_hole(part, diameter, center=(cx, cy, cz), axis=(ax, ay, az))`
     - `fc.cut_blind_hole(part, diameter, depth, surface_point=(x, y, z), inward_normal=(nx, ny, nz))`
     - `fc.cut_counterbore_global(part, hole_diameter, cbore_diameter, cbore_depth, surface_point=(x, y, z), inward_normal=(nx, ny, nz))`
     - `fc.polar_holes(part, bolt_circle_diameter, hole_diameter, count, center=(0,0,0), axis=(0,0,1))`
     - `fc.rect_holes(part, hole_diameter, x_spacing, y_spacing, nx, ny, center=(0,0,0), axis=(0,0,1))`
4. **The `0.0 IoU` Origin / Orientation Mismatch Trap**:
   - *Flaw*: An exact part modeled at `Z >= 0` (`bottom_center`) scored against a hidden target centered at `(0,0,0)` (`center`) or rotated by $90^\circ$ gets near-zero raw Volumetric IoU.
   - *Our Solution* ([`pose_normalizer.py`](file:///home/antigravity/forgecad/forgecad/kernel/pose_normalizer.py) & [`metrics.py`](file:///home/antigravity/forgecad/forgecad/eval/metrics.py)): Canonicalizes all generated solids to `(0,0,0)` center-of-bounding-box by default (configurable to `bottom_center` or `min_corner`), and evaluates similarity across **3 alignment regimes**:
     1. `raw`: Direct world coordinates.
     2. `normalized`: Centered at `(0,0,0)` and scaled to unit cube.
     3. `icp_24`: Multi-start registration across all **24 proper octahedral cube rotations** ($SO(3)$ axis permutations) + **4 PCA principal-axis sign flips** + damped Kabsch point-to-point ICP.
5. **Small-Budget Continuous Parameter Optimization (`CADFit`)**:
   - *Our Solution* ([`param_optimizer.py`](file:///home/antigravity/forgecad/forgecad/vision/param_optimizer.py)): Every generated script uses a top-level `PARAMS = {...}` dict and `def build(p=PARAMS): ...`. When optimizing against a target mesh (`optimize_parameters_to_mesh`), Stage 1 runs $N$ finite-difference probes to compute the **Bounding-Box Jacobian** $\partial (\text{extents}, \text{volume}) / \partial p_i$ and jumps directly to the analytical dimension match in $N+1$ evaluations; Stage 2 refines internal features (bores, hole spacing, fillets) via **Adaptive Compass Pattern Search**.

---

## 4. Directory Structure & Module Inventory (`/home/antigravity/forgecad`)

```text
forgecad/
├── pyproject.toml                       # Package config & CLI entrypoint (`forgecad`)
├── README.md                            # Quickstart & architecture overview
├── CONTEXT_HANDOFF.md                   # THIS FILE — Master portable LLM context bible
├── scripts/
│   └── bootstrap_rtx4060.py             # Pre-pulls HF datasets & Qwen2-VL-2B checkpoints
├── forgecad/
│   ├── __init__.py
│   ├── cli.py                           # CLI: `generate`, `score`, `benchmark`, `serve`
│   ├── kernel/
│   │   ├── safe_cq.py                   # Sandbox, safe_fillet/chamfer, BRepCheck, SafeCADHelper (fc)
│   │   ├── inspector.py                 # BRepReport, UV-midpoint hole vs. boss classifier
│   │   ├── brep_tessellator.py          # extract_interactive_3d_scene, face picker, crisp edges
│   │   ├── direct_ops.py                # 13 direct interactive CAD feature operations
│   │   └── pose_normalizer.py           # Canonical pose normalizer + 24-Octahedral + PCA ICP
│   ├── eval/
│   │   ├── metrics.py                   # Exact manifold3d Volumetric IoU, CD, HD, F1, NC
│   │   ├── cad_tests.py                 # Executable B-Rep unit test suite (CADTestBench style)
│   │   └── sphere_forge_scorer.py       # Official hackathon scorer (volume*0.3 + surface*0.3 + dim*0.2 + holes*0.2)
│   ├── vision/
│   │   ├── renderer.py                  # ~3ms NumPy/OpenCV Z-buffer renderer & 7-view diagnostic sheet
│   │   ├── metrology.py                 # OpenCV contour/hole/symmetry/ellipse 2D metrology
│   │   ├── param_optimizer.py           # CADFit Bounding-Box Jacobian + Compass Search optimizer
│   │   ├── multiview_generator.py       # Stage 1: 4/8 orthogonal views via MV-Adapter + VLM spec extractor
│   │   ├── pixal3d_reconstructor.py     # Stage 2: Pixal3D / ray back-projection SDF voxel carver
│   │   ├── remesher.py                  # Stage 3: Manifold3D watertight repair + Taubin crease-preserving smooth
│   │   └── segvigen_segmenter.py        # Stage 4: SegviGen active-voxel colorizer + concave crease graph-cut
│   ├── agent/
│   │   ├── vram_orchestrator.py         # StageVRAMOrchestrator: Brev 40-100GB, 16-24GB, 8GB RTX 4060, CPU
│   │   ├── part_brep_fitter.py          # Stage 5: CAD-Recode v1.5 + CADFit reverse engineering & 3 variations
│   │   ├── segmented_assembly_merger.py # Stage 6: Modular CadQuery script synthesis & single-solid exporter
│   │   ├── pipeline_v3.py               # ForgeCADPipelineV3: master end-to-end 6-stage coordinator
│   │   ├── standards_kb.py              # ISO M2-M20, NEMA 14-34, Bearings, DIN 6885 Keyways, ISO Gears
│   │   ├── rag_library.py               # 18 parameterized industrial CadQuery templates + retriever
│   │   ├── backends.py                  # HybridEnsembleBackend (API VLM + Local 2B HF + Rule Compiler)
│   │   ├── free_llm_providers.py        # Pollinations, Ollama local, HF CAD Model Hub & Weight Downloader
│   │   ├── freeform_csg.py              # 26 parametric CSG archetypes + compositional parser
│   │   ├── subagents.py                 # 6 specialist CAD sub-agents + MultiAgentTelemetry + CSGFeaturePlan
│   │   └── orchestrator.py              # End-to-end ForgeCADOrchestrator wiring all sub-agents & reports
│   ├── reporting/
│   │   └── report_engine.py             # Per-part `<name>_report.md/.json` & `benchmark_dashboard.html`
│   ├── datasets/
│   │   ├── benchmark_suite.py           # 10-task hidden-target benchmark across L1-L5, Standards, Image2CAD
│   │   └── hf_bootstrapper.py           # HuggingFace Hub inspector & downloader
│   └── app/
│       ├── server.py                    # FastAPI REST endpoints (`/api/generate`, `/api/pipeline/v3/*`, etc.)
│       └── studio_ui.html               # WebGL 3D Studio: SegviGen coloring, Sub-Part Variations, 4-View Preview
└── tests/
    ├── test_forgecad.py                 # 9 integration & baseline test suites (100% passing)
    └── test_v3_pipeline.py              # 9 comprehensive tests for v3.0 6-stage pipeline & scorer (100% passing)
```

---

## 5. The 6 Specialist Sub-Agents (`forgecad/agent/subagents.py`)

Every call to `ForgeCADOrchestrator.run(req)` coordinates 6 specialized sub-agents and logs a full `MultiAgentTelemetry` trace into `<part_name>_report.md` and `<part_name>_report.json`:

1. **`MetrologyAndStandardsSubAgent`**: Extracts 2D CV metrology (`ImageMetrologyReport`), looks up engineering standards (`ISO_METRIC_FASTENERS`, `NEMA_MOUNTS`, `STANDARD_BEARINGS`, `DIN_6885_KEYWAYS`, `ISO_SPUR_GEAR_MODULES`), and compiles `CADSpecAssertions`.
2. **`TopologyPlannerSubAgent`**: Builds an explicit `CSGFeaturePlan` (`part_family`, `coordinate_datum`, `primary_stock`, `additive_features`, `subtractive_features`, `patterns`, `finishing_ops`, `engineering_standards_applied`) and retrieves top RAG templates.
3. **`ParametricSynthesisSubAgent`**: Queries `HybridEnsembleBackend` (`OpenAICompatibleBackend` + `LocalHFSpecialistBackend` + `RuleBasedParametricBackend`) to generate $K$ diverse `PARAMS + build(p)` candidate scripts.
4. **`BRepVerificationAndRepairSubAgent`**: Executes candidates in `execute_cad_script`, runs `inspect_shape` and `run_cad_tests`, renders 7-view diagnostic sheets, and executes self-healing repair loops if any `CADTests` assertion fails.
5. **`CADFitOptimizationSubAgent`**: Optimizes continuous `PARAMS` via `optimize_parameters_to_mesh` or `optimize_parameters_to_image`.
6. **`PoseCanonicalizerAndJudgeSubAgent`**: Normalizes origin/scale via `canonicalize_shape`, exports `.step`, `.stl`, `.py`, and `_diagnostic.png`, computes multi-regime similarity (`raw`, `normalized`, `icp_24`), and triggers `generate_part_audit_report`.

---

## 6. The 18 Parametric Industrial Templates (`forgecad/agent/rag_library.py`)

1. `rectangular_mounting_plate`: Filleted base plate with 4 rectangular corner holes + optional central bore.
2. `flanged_pipe_coupling`: Circular flange + raised cylindrical boss/hub + central through bore + polar bolt circle.
3. `l_bracket_reinforced`: Orthogonal L-bracket with base/wall mounting holes + optional triangular gusset rib + filleted outer edge.
4. `u_channel_bracket`: Symmetric U-clevis bracket with coaxial horizontal pin holes + bottom base mounting hole.
5. `counterbored_bearing_housing`: Pillow block base with central cylindrical boss + coaxial through-bore & counterbore + side bolt holes.
6. `hex_flange_nut_body`: Hexagonal prism body (`across_flats`) + bottom circular washer flange + central bore.
7. `stepped_drive_shaft`: 3-stage coaxial stepped cylinder (`d1`, `d2`, `d3`) + optional axial bore.
8. `conical_reducer_bushing`: Hollow conical frustum pipe reducer transitioning between `bottom_outer_d` and `top_outer_d`.
9. `slotted_adjustment_rail`: Filleted flat bar with central elongated stadium slot + end mounting holes.
10. `cross_manifold_fitting`: Orthogonal 4-way intersecting cylindrical pipe cross manifold with internal intersecting bores.
11. `t_profile_structural_block`: T-section extruded block with central vertical web + base mounting holes.
12. `hollow_enclosure_box`: Shelled rectangular electronics enclosure (`outer_length x outer_width x outer_height`, `wall_thickness`) with open top.
13. `spur_gear_with_keyway`: Parametric ISO module spur gear (`module_m`, `teeth_count`, `face_width`) + hub + shaft bore + DIN 6885 keyway slot.
14. `v_belt_pulley_sheave`: Grooved V-belt pulley wheel with outer rim, circumferential groove channel, hub, bore, and polar web lightening holes.
15. `slotted_shaft_clamp_collar`: Split clamping shaft collar with outer cylinder, central bore, radial clamping slit, and tangential cross-bolt hole.
16. `fin_heatsink_extrusion`: Extruded multi-fin aluminum heatsink (`length`, `width`, `base_thickness`, `fin_count`, `fin_height`, `fin_thickness`, `mount_hole_d`).
17. `flanged_90deg_pipe_elbow`: Orthogonal $90^\circ$ flanged pipe elbow with two perpendicular circular flanges, bolt circles, and internal bores.
18. `ribbed_standoff_insulator`: Stepped/ribbed cylindrical bushing/insulator with axial core, alternating radial discs (`rib_count`), and central through bore.

---

## 7. ForgeCAD Studio v2.1 — Interactive 3D WebGL CAD Workstation, Face Engraving & 2026 Model Hub

- **`forgecad/kernel/brep_tessellator.py` (`extract_interactive_3d_scene`)**:
  - Tessellates any `cq.Workplane` or `cq.Shape` using `BRepMesh_IncrementalMesh` and `BRepAdaptor_Curve`, extracting:
    - Per-face triangle ranges (`face_groups` + `face_ids_per_triangle`) with `face_id` (`Face_0..Face_N`), `geom_type` (`PLANE`, `CYLINDER`, `CONE`, `SPHERE`, `TORUS`, `BSPLINE`), surface area, 3D centroid, outward normal, cylinder diameter, and internal-hole classification.
    - Crisp 3D B-Rep edge polylines (`edge_segments` + `edges_meta`) for sharp CAD feature-edge rendering.
- **`forgecad/kernel/safe_cq.py` & `forgecad/kernel/direct_ops.py` (`apply_direct_cad_operation`)**:
  - Applies **13 SolidWorks/FreeCAD-style interactive CAD feature operations** (`engrave_text`, `emboss_text`, `through_hole`, `blind_hole`, `counterbore_hole`, `extrude_boss`, `cut_pocket`, `polar_holes`, `rect_holes`, `cut_slot`, `fillet`, `chamfer`, `shell`) either at a clicked 3D B-Rep face's `(center, normal)` or any named datum face (`top`, `bottom`, `front`, `back`, `left`, `right` via `fc.snap_to_surface_if_origin`), automatically injecting `feat{N}_*` parameters into `PARAMS` and verifying compilation in `execute_cad_script`.
- **`forgecad/agent/free_llm_providers.py` (`FreeAndLocalLLMManager` + `apply_nl_delta_offline`)**:
  - Connects 7 zero-cost / local / custom / Hugging Face providers (`pollinations_free` defaulting to live `openai-fast`, `ollama_local` with `qwen3:8b` / `deepseek-r1:8b` / `qwen2.5-coder:7b` / `gemma3:4b` / `llama3.2-vision:11b`, `huggingface_free`, `gemini_free`, `groq_free`, `openrouter_free`, `openai_custom`).
  - Includes a built-in **2025/2026 Model Hub & Weight Downloader** (`download_cad_model_weights`, `GET /api/models/catalog`, `POST /api/models/download`, and `Download_CAD_Models.bat`) supporting 1-click download of specialized Hugging Face CAD models (`ADSKAILab/Zero-To-CAD-Qwen3-VL-2B`, `gudo7208/CAD-Coder`, `filapro/cad-recode-v1.5`, `mradermacher/berkelium-qwen3-32b-cadquery-v1-merged-GGUF`) as well as gated multimodal models (`google/gemma-3-12b-it`, `meta-llama/Llama-3.2-11B-Vision-Instruct`) using `HF_TOKEN`.
  - Runs multi-round B-Rep self-correction (`generate_with_self_correction`) and conversational iterative CAD editing (`chat_edit_cad_code`) with full `selected_face` support for natural-language face engraving/embossing/drilling.
- **`forgecad/agent/freeform_csg.py` (`FreeformCSGCompiler`)**:
  - 26 parametric CSG archetypes + multi-clause compositional parser (`_parse_multi_clause_spec`) supporting arbitrary combinations of base solids, raised bosses, central/corner/polar/cross holes, slots, shells, fillets, and chamfers.
- **`forgecad/app/studio_ui.html` & `forgecad/app/server.py`**:
  - Zero-dependency hardware-accelerated WebGL 3D CAD Viewport (`Orbit`, `Pan`, `Zoom`, `Iso/Front/Back/Top/Bottom/Left/Right/Fit` presets, 4 render modes, real-time `Cut X/Y/Z` fragment-shader cross-section slicing plane, CPU raycast 3D Face Picker synced with a Target Face Selector, debounced `PARAMS` sliders, 13 Direct CAD Feature tools including `+ Engrave Text` and `+ Emboss Text`, Conversational Live Edit bar with 1-click quick chips, 2026 Model Hub & Weight Downloader Modal, Undo/Redo history stack, and collapsible 4-tab bottom dock).

---

## 8. ForgeCAD Studio v3.0 — 6-Stage Segmented 3D-to-CAD Pipeline & Hackathon Scorer

1. **Stage 1: Multi-View Generation & Spec Extractor (`forgecad/vision/multiview_generator.py`)**:
   - Accepts prompt or image input. Synthesizes canonical 4 or 8 views (`Front`, `Right`, `Back`, `Left`, `Top`, `Bottom`, `Iso 1`, `Iso 2`) in the part's own coordinate frame.
   - Fallback: deterministic orthographic CSG silhouette projection + VLM dimension spec extraction.
2. **Stage 2: Pixel-Aligned 3D Reconstruction (`forgecad/vision/pixal3d_reconstructor.py`)**:
   - `TencentARC/Pixal3D` / `Hunyuan3D-2mv` support with high-speed multi-view ray back-projection Signed Distance Field (SDF) carver and `skimage.measure.marching_cubes`.
3. **Stage 3: Manifold Remeshing & Canonical Pose (`forgecad/vision/remesher.py`)**:
   - 2-manifold topological repair via `manifold3d.Manifold`.
   - Feature-preserving non-shrinking Taubin smoothing preserving sharp mechanical creases ($>30^\circ$).
   - Canonical pose alignment centering at `(0, 0, 0)`.
4. **Stage 4: 3D Semantic Part Segmentation (`forgecad/vision/segvigen_segmenter.py`)**:
   - `fenghora/SegviGen` active-voxel part colorizer + deterministic concave dihedral crease cut ($>35^\circ$) face-graph partitioning.
   - RANSAC primitive grouping classifying sub-parts into `prismatic_box`, `cylinder_boss`, `flange`, `rib_gusset`, `hole_bore`.
5. **Stage 5: Per-Part B-Rep Reverse Engineering & Variations (`forgecad/agent/part_brep_fitter.py`)**:
   - Fits parametric `CadQuery` solid to each sub-part via `CAD-Recode v1.5` / analytical primitive CSG + `CADFit` Powell continuous dimension optimizer.
   - Generates 3 parametric design variations per sub-part: (1) Filleted Edges, (2) Chamfered Lead-in, (3) Central Bore / Weight Reduction.
   - Interactive sub-part modification (`modify_sub_part` with scale, translate, bore, text engrave).
6. **Stage 6: Boolean Assembly Merger & Exports (`forgecad/agent/segmented_assembly_merger.py`)**:
   - Synthesizes modular assembly script combining all sub-part builders with boolean unions and interface overlap.
   - **Single Solid Guarantee (`num_solids == 1`)**: Automatic bounding-core bridge defense ensuring zero disjoint or non-solid deliverables.
   - Exports `outputs/<id>.step`, `.py`, `.stl`, `<id>_segmented.glb` (multi-node colored scene), and `_diagnostic.png`.
7. **StageVRAMOrchestrator (`forgecad/agent/vram_orchestrator.py`)**:
   - Hardware profiles: `ultra_brev_40_100gb` (Brev Cloud A100/H100), `server_16_24gb` (RTX 4090/L4), `local_8gb` (RTX 4060), `cpu_only`.
   - Stage-by-stage VRAM allocation and proactive offloading with `torch.cuda.empty_cache()`.
8. **Official Sphere Forge Hackathon Scorer (`forgecad/eval/sphere_forge_scorer.py`)**:
   $$\text{score} = 0.30 \cdot \text{volume} + 0.30 \cdot \text{surface} + 0.20 \cdot \text{dimensions} + 0.20 \cdot \text{holes}$$
   - $SE(3)$ rigid alignment (rotation and translation only, no scaling, no mirroring).
   - Strict single solid deliverable enforcement.

---

## 9. Ready-to-Copy Prompt for Starting a New LLM Thread

Copy and paste the block below when starting a new chat in any LLM:

```markdown
I am working on **ForgeCAD Studio v3.0** (`https://github.com/pxlphase/forgecad`), a hybrid multi-agent Prompt & Image-to-CAD workstation built in Python (`CadQuery 2.8.0` / `OpenCascade`, `trimesh`, `manifold3d`, `scikit-image`, `FastAPI`, custom WebGL 3D CAD viewport) for the Sphere Forge #1 Agentic CAD Hackathon.
I have attached `CONTEXT_HANDOFF.md` and `MASTER_ARCHITECTURE_BLUEPRINT_2026.md` documenting our 6-Stage Segmented 3D-to-CAD Pipeline (`multiview_generator`, `pixal3d_reconstructor`, `remesher`, `segvigen_segmenter`, `part_brep_fitter`, `segmented_assembly_merger`), `StageVRAMOrchestrator` (supporting NVIDIA Brev 40-100GB, 16-24GB, and 8GB RTX 4060), and the official Sphere Forge Scorer (volume*0.3 + surface*0.3 + dimensions*0.2 + holes*0.2 with single solid STEP deliverable).
All 18/18 pytest suites are passing. Please preserve all architectural conventions (`PARAMS = {...}` + `def build(p=PARAMS): ...` + `fc` global-coordinate helpers + single-solid guarantee). My next task is: [DESCRIBE NEXT TASK HERE]
```



