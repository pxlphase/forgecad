# ForgeCAD: Hybrid Agentic Prompt & Image to Parametric CAD Toolkit

Built for the **Prompt / Image to CAD Challenge (Sphere Forge #1)** where every submission is scored on **3D geometric similarity to a hidden target part**.

## Key Architectural Innovations (Solving the 7 Fatal Edge Cases)

1. **Multi-Regime Geometric Similarity & 24-Octahedral ICP (`forgecad/eval/metrics.py` & `forgecad/kernel/pose_normalizer.py`)**
   - Evaluates **Volumetric IoU** (via exact `manifold3d` 3D boolean CSG + voxel occupancy fallback), **Bidirectional Chamfer Distance ($\times 10^3$)**, **Hausdorff Distance**, **F-Score @ 1% / 2%**, and **GMS** across three simultaneous coordinate regimes:
     - `icp_24`: Searches all 24 proper cube rotations in $SO(3)$ + PCA principal inertia axes before running Kabsch ICP (never gets trapped in $90^\circ / 180^\circ$ local minima!).
     - `normalized`: Unit-cube $[0, 1]^3$ centered pose.
     - `raw`: Direct world-space coordinates.

2. **Safe Auto-Bisecting Fillet/Chamfer & Global-Coordinate DSL (`forgecad/kernel/safe_cq.py`)**
   - Transparently patches `cq.Workplane.fillet` and `cq.Workplane.chamfer` so oversized fillet radii (`StdFail_NotDone: BRepFilletAPI_MakeFillet`) automatically binary-search down to a valid radius or apply per-edge fallback instead of crashing the part.
   - Provides `SafeCADHelper` (`fc`) to place boxes, cylinders, through-holes, counterbores, and polar/rectangular hole patterns directly in **global 3D coordinates** with automatic $\epsilon = 0.02\text{ mm}$ boolean overcut (solving the `Vision2CAD` sketch-plane 2D coordinate inversion problem).

3. **Explicit B-Rep Entity Table & Executable `CADTests` (`forgecad/kernel/inspector.py` & `forgecad/eval/cad_tests.py`)**
   - Extracts every `Face_i`, `Edge_j`, and internal `Hole_k` vs external `Boss_k` (by comparing outward B-Rep surface normals against radial cylinder vectors) and verifies candidate solids against `CADSpecAssertions` before accepting them.

4. **Computer Vision Metrology & `CADFit` Continuous Parameter Optimizer (`forgecad/vision/`)**
   - Measures 2D silhouette aspect ratios, symmetry, internal hole contours, and ellipse tilt angles ($\theta = \arcsin(b/a)$) on input images, then tunes `PARAMS = {...}` via Powell optimization against our ~3ms software silhouette/edge rasterizer.

5. **Hybrid Multi-Backend Compatibility (`forgecad/agent/backends.py`)**
   - Plug-and-play support for **Frontier VLM APIs** (OpenAI, OpenRouter, Gemini, Claude, vLLM, Ollama), **Local RTX 4060 (8GB VRAM) HuggingFace Specialist Checkpoints** (`maksimko123/cadrille-rl`, `kulibinai/cadevolve-rl1`, `kulibinai/cadena`, `kulibinai/cadreasoner`), and an offline **Deterministic Parametric Compiler + Engineering Standards KB (`ISO` M2–M20, `NEMA 14/17/23/34`, `608/6000` bearings)**.

---

## Quickstart Commands

```bash
# Activate environment
source /home/antigravity/forgecad/.venv/bin/activate

# 1. Run full unit & edge-case test suite
pytest tests/test_forgecad.py -v

# 2. Run the 8-part Hidden-Target Benchmark Suite (L1-L4 + Standards + Image2CAD)
forgecad benchmark --out-dir /tmp/forgecad_benchmark

# 3. Generate a CAD model (.STEP, .STL, .PY, and 7-View Diagnostic Sheet) from a prompt or image
forgecad generate --prompt "Create a NEMA 17 stepper motor mounting plate with 6mm thickness and 3mm corner fillets" --name nema17_plate

# 4. Launch the FastAPI Competition Server
forgecad serve --port 8000
```
