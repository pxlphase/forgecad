"""Hybrid Multi-Backend Model Interface (RTX 4060 Local Open-Weights + Free/Cloud VLM APIs + Parametric Synthesizer).

Designed for maximum compatibility at the hackathon:
1. `FreeAndLocalLLMManager` (`free_llm_providers.py`): Multi-provider connector supporting
   `pollinations_free` (zero API key), `ollama_local` (RTX 4060 8GB VRAM: `qwen2.5-coder:7b`,
   `deepseek-coder-v2:16b-lite-instruct-q4_0`, `llama3.2-vision:11b`), `gemini_free`, `groq_free`,
   `openrouter_free`, and `openai_custom`, with automatic B-Rep self-correction and conversational NL delta editing.
2. `OpenAICompatibleBackend`: Works with OpenAI (`gpt-4o`, `o3`), Anthropic (via OpenRouter/proxy),
   Google Gemini (via OpenAI-compat endpoint), local `vLLM`, or local `Ollama`.
3. `LocalHFSpecialistBackend`: Runs open-weight CAD specialist checkpoints directly on a local GPU
   (including an 8GB VRAM RTX 4060 in FP16/BF16 or 4-bit NF4!):
   - `maksimko123/cadrille-rl` (2B Qwen2-VL: Image / PointCloud / Text -> CadQuery)
   - `kulibinai/cadevolve-rl1` (2B Qwen2-VL: Multi-view Image -> Full-operator CadQuery)
   - `kulibinai/cadreasoner` (Iterative visual discrepancy -> Edited CadQuery)
   - `AdityaJoglekar/Ortho2CAD` (Orthographic drawing -> CadQuery)
4. `RuleBasedParametricBackend`: Deterministic natural-language & CV-metrology compiler that combines
   the 26+ archetype `FreeformCSGCompiler` (with multi-clause compositional parsing) and the 18 industrial
   parametric `RAGLibrary` templates with zero external API latency.
5. `HybridEnsembleBackend`: Runs all available backends and returns a diverse pool of verified
   executable candidate scripts for the B-Rep sandbox and `CADFit` optimizer to score!
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import httpx

from forgecad.agent.free_llm_providers import (
    FreeAndLocalLLMManager,
    apply_nl_delta_offline,
    get_default_llm_manager,
    normalize_cadquery_code,
)
from forgecad.agent.freeform_csg import FreeformCSGCompiler
from forgecad.agent.rag_library import ParametricTemplate, RAGLibrary, get_default_rag_library
from forgecad.agent.standards_kb import extract_engineering_standards
from forgecad.vision.metrology import ImageMetrologyReport


SYSTEM_ARCHITECT_PROMPT = """You are ForgeCAD, an elite Principal Mechanical & Parametric CAD Engineer.
Your task is to write a 100% valid, watertight, parametric Python `CadQuery` script that constructs the exact 3D solid described by the prompt and/or input image.

CRITICAL RULES TO MAXIMIZE GEOMETRIC SIMILARITY SCORE:
1. ALWAYS structure your script with a top-level `PARAMS = {...}` dictionary of float dimensions and a `def build(p=PARAMS): ...` function ending with `result = build(PARAMS)`.
2. ALWAYS center the overall part around the global origin `(0, 0, 0)` unless explicitly instructed otherwise.
3. Prefer using the pre-injected `fc` (`SafeCADHelper`) global-coordinate primitives to avoid OpenCascade sketch-plane 2D coordinate inversions:
   - `fc.box(dx, dy, dz, center=(cx, cy, cz))`
   - `fc.cylinder(radius, height, center=(cx, cy, cz), axis=(ax, ay, az), centered=True)`
   - `fc.cut_through_hole(part, diameter, center=(cx, cy, cz), axis=(ax, ay, az))`
   - `fc.cut_blind_hole(part, diameter, depth, surface_point=(x, y, z), inward_normal=(nx, ny, nz))`
   - `fc.cut_counterbore_global(part, hole_diameter, cbore_diameter, cbore_depth, surface_point=(x, y, z), inward_normal=(nx, ny, nz))`
   - `fc.polar_holes(part, bolt_circle_diameter, hole_diameter, count, center=(0,0,0), axis=(0,0,1))`
   - `fc.rect_holes(part, hole_diameter, x_spacing, y_spacing, nx, ny, center=(0,0,0), axis=(0,0,1))`
4. Apply `.fillet(r)` or `.chamfer(d)` LAST after all boolean unions and cuts.
5. Output ONLY executable Python code inside a single ```python ... ``` block.
"""


class ModelBackend:
    """Abstract base class for CAD code generation & refinement backends."""

    name: str = "base"

    def is_available(self) -> bool:
        return True

    def generate_candidates(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        n_candidates: int = 1,
    ) -> List[Tuple[str, str]]:
        """Return list of `(source_tag, cadquery_code)` tuples."""
        raise NotImplementedError

    def refine_candidate(
        self,
        code: str,
        prompt: str,
        feedback_text: str,
        diagnostic_sheet_path: Optional[Path] = None,
        target_image_path: Optional[Path] = None,
    ) -> Optional[str]:
        """Return an improved `cadquery_code` conditioned on execution/test/visual feedback."""
        return None


class RuleBasedParametricBackend(ModelBackend):
    """Deterministic NL + CV Metrology Parametric Compiler (Always Available, 0ms Latency).

    Parses numeric dimensions, engineering standards (ISO/NEMA/Bearings), hole counts, and
    geometric feature keywords from the prompt and/or CV metrology report, selects the best
    structural template from `RAGLibrary` or `FreeformCSGCompiler`, and customizes its `PARAMS`.
    """

    name: str = "parametric_compiler"

    def __init__(self, rag_lib: Optional[RAGLibrary] = None) -> None:
        self.rag = rag_lib or get_default_rag_library()
        self.freeform = FreeformCSGCompiler()

    def _extract_numbers_with_context(self, prompt: str) -> Dict[str, float]:
        extracted: Dict[str, float] = {}
        p_low = prompt.lower()

        # 1. Explicit 3D box dimensions: "100 x 60 x 10"
        m_box = re.search(
            r"(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(?:mm|cm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)",
            p_low,
        )
        if m_box:
            extracted["dim_1"] = float(m_box.group(1))
            extracted["dim_2"] = float(m_box.group(2))
            extracted["dim_3"] = float(m_box.group(3))

        # 2. Named parameter patterns
        patterns = {
            "length": r"(?:length|long|span|arm length)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "width": r"(?:(?<!face\s)(?<!slot\s)(?<!keyway\s)(?<!groove\s)(?<!rim\s)width|wide)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "height": r"(?:(?<!fin\s)(?<!hub\s)(?<!boss\s)height|high|tall|total height)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "thickness": r"(?:(?<!fin\s)(?<!base\s)(?<!rib\s)thickness|thick|wall thickness|wall)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "flange_diameter": r"(?:flange diameter|outer diameter|od|diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "hub_diameter": r"(?:hub diameter|boss diameter|neck diameter|core diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "hub_height": r"(?:hub height|boss height|neck height|hub total height)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "bore_diameter": r"(?:central bore|center bore|inner bore|through bore|bore diameter|bore|id)\s*(?:of|diameter|=|:)?\s*(?:ø)?(\d+(?:\.\d+)?)",
            "bolt_circle_d": r"(?:bolt circle|bcd|pitch circle|pcd)\s*(?:diameter|of|=|:)?\s*(?:ø)?(\d+(?:\.\d+)?)",
            "hole_d": r"(?:mounting holes?|bolt holes?|corner holes?|pin holes?|clamp bolt|holes?)\s*(?:of|with)?\s*(?:diameter|ø|=|:)?\s*(\d+(?:\.\d+)?)\s*mm",
            "fillet": r"(?:fillet|corner radius|rounded corners?)\s*(?:of|radius|r|=|:)?\s*(\d+(?:\.\d+)?)",
            "spacing_x": r"(?:spacing|spaced)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:mm)?\s*[x×by]+\s*(\d+(?:\.\d+)?)",
            "counterbore_d": r"(?:counterbore|cbore)\s*(?:diameter|ø|of|=|:)?\s*(\d+(?:\.\d+)?)",
            "counterbore_depth": r"(?:counterbore|cbore).*?(?:depth|deep)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "across_flats": r"(?:across flats|af|hex width)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "bottom_outer_d": r"(?:bottom diameter|base diameter|large diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "top_outer_d": r"(?:top diameter|small diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "module_m": r"(?:module|mod)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)|\bm\s*[=:]\s*(\d+(?:\.\d+)?)",
            "teeth_count": r"(\d+)\s*[- ]?(?:teeth|tooth)\b|\bz\s*[=:]\s*(\d+)",
            "face_width": r"(?:face width|gear thickness|rim width)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "keyway_width": r"(?:keyway width|key width)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "keyway_depth": r"(?:keyway depth|key depth)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "slot_width": r"(?:slot width|clamping slot|split slot)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "fin_height": r"(?:fin height)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "fin_thickness": r"(?:fin thickness|rib thickness)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "base_thickness": r"(?:base thickness|baseplate thickness)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "fin_count": r"(\d+)\s*(?:vertical\s+|cooling\s+|radial\s+|aluminum\s+)*(?:fins?|ribs?|sheds?)\b",
            "groove_depth": r"(?:groove depth)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "groove_width": r"(?:groove width)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "pipe_outer_d": r"(?:pipe outer diameter|pipe od|pipe diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
            "rib_outer_d": r"(?:rib outer diameter|rib diameter|shed diameter)\s*(?:of|=|:)?\s*(\d+(?:\.\d+)?)",
        }
        for key, pat in patterns.items():
            m = re.search(pat, p_low)
            if m:
                val_str = next((g for g in m.groups() if g is not None), None)
                if val_str is not None:
                    extracted[key] = float(val_str)
                if key == "spacing_x" and m.lastindex and m.lastindex >= 2 and m.group(2):
                    extracted["spacing_y"] = float(m.group(2))

        # 3. Hole count
        word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "six": 6, "eight": 8, "twelve": 12}
        m_hc = re.search(
            r"\b(\d+|one|two|three|four|six|eight|twelve)\s+(?:(?:\w+[- ]){0,2})?(?:bolt|mounting|corner|radial|polar|through|pin|lightening|web)?\s*holes?\b",
            p_low,
        )
        if m_hc:
            tok = m_hc.group(1)
            extracted["hole_count"] = float(int(tok) if tok.isdigit() else word_map.get(tok, 4))

        return extracted

    def _customize_template(
        self,
        tmpl: ParametricTemplate,
        prompt: str,
        metrology: Optional[ImageMetrologyReport] = None,
    ) -> str:
        params = dict(tmpl.default_params)
        nums = self._extract_numbers_with_context(prompt)
        stds = extract_engineering_standards(prompt)
        p_low = prompt.lower()

        # Apply NEMA standards if detected
        if stds.get("nema"):
            nema_spec = next(iter(stds["nema"].values()))
            if "length" in params and "width" in params:
                params["length"] = nema_spec["frame_width"]
                params["width"] = nema_spec["frame_width"]
                params["hole_spacing_x"] = nema_spec["hole_spacing"]
                params["hole_spacing_y"] = nema_spec["hole_spacing"]
                params["mount_hole_d"] = nema_spec["mount_hole_d"]
                params["center_bore_d"] = nema_spec["pilot_bore_d"]

        # Apply Fastener standards if detected
        if stds.get("fasteners"):
            f_spec = next(iter(stds["fasteners"].values()))
            for hk in ("mount_hole_d", "bolt_hole_d", "base_hole_d", "wall_hole_d", "hole_d", "end_hole_d", "clamp_bolt_d"):
                if hk in params:
                    params[hk] = f_spec["clearance_close"]

        # Apply ISO Spur Gear & DIN 6885 Keyway standards if detected
        if stds.get("gears"):
            g_spec = next(iter(stds["gears"].values()))
            if "module_m" in params:
                params["module_m"] = g_spec["module_m"]
            if "teeth_count" in params:
                params["teeth_count"] = int(g_spec["teeth_z"])
        if stds.get("keyways"):
            kw_spec = next(iter(stds["keyways"].values()))
            if "keyway_width" in params:
                params["keyway_width"] = kw_spec["width_mm"]
            if "keyway_depth" in params:
                params["keyway_depth"] = kw_spec["hub_depth_mm"]

        # Apply explicit 3D box dimensions (dim_1, dim_2, dim_3)
        if "dim_1" in nums and "dim_2" in nums and "dim_3" in nums:
            d1, d2, d3 = nums["dim_1"], nums["dim_2"], nums["dim_3"]
            if tmpl.template_id == "rectangular_mounting_plate":
                params["length"] = d1
                params["width"] = d2
                params["thickness"] = d3
                if "spacing_x" not in nums:
                    params["hole_spacing_x"] = round(d1 * 0.75, 2)
                    params["hole_spacing_y"] = round(d2 * 0.65, 2)
            elif tmpl.template_id == "l_bracket_reinforced":
                params["base_length"] = d1
                params["width"] = d2
                params["vertical_height"] = d3
            elif tmpl.template_id == "u_channel_bracket":
                params["outer_span_x"] = d1
                params["width_y"] = d2
                params["height_z"] = d3
            elif tmpl.template_id == "hollow_enclosure_box":
                params["outer_length"] = d1
                params["outer_width"] = d2
                params["outer_height"] = d3
            elif tmpl.template_id == "t_profile_structural_block":
                params["base_length"] = d1
                params["width"] = d2
                params["total_height"] = d3
            elif tmpl.template_id == "counterbored_bearing_housing":
                params["base_length"] = d1
                params["base_width"] = d2
                params["base_height"] = d3
            elif tmpl.template_id == "fin_heatsink_extrusion":
                params["length"] = d1
                params["width"] = d2
                base_t = nums.get("base_thickness", params.get("base_thickness", 6.0))
                params["base_thickness"] = base_t
                params["fin_height"] = max(4.0, d3 - base_t)

        # Apply direct named parameters
        key_aliases = {
            "length": ["length", "base_length", "outer_length", "outer_span_x", "center_to_center", "arm_span", "arm_length"],
            "width": ["width", "base_width", "outer_width", "width_y"],
            "height": ["height", "vertical_height", "height_z", "outer_height", "total_height", "boss_height", "hex_height", "hub_total_height"],
            "thickness": ["thickness", "flange_thickness", "wall_thickness", "base_thickness", "face_width", "rim_width"],
            "flange_diameter": ["flange_diameter", "outer_diameter", "bottom_outer_d", "d1_large", "boss_outer_d", "rib_outer_d"],
            "hub_diameter": ["hub_diameter", "boss_outer_d", "d2_mid", "core_diameter"],
            "hub_height": ["hub_height", "hub_total_height", "boss_height"],
            "bore_diameter": ["bore_diameter", "center_bore_d", "through_bore_d", "inner_bore_d", "bore_d", "axial_bore_d"],
            "bolt_circle_d": ["bolt_circle_d", "web_hole_bcd"],
            "hole_d": ["mount_hole_d", "bolt_hole_d", "base_hole_d", "wall_hole_d", "pin_hole_d", "end_hole_d", "hole_d", "clamp_bolt_d", "web_hole_d"],
            "fillet": ["corner_fillet", "outer_fillet"],
            "spacing_x": ["hole_spacing_x", "bolt_spacing_x", "hole_spacing"],
            "spacing_y": ["hole_spacing_y"],
            "hole_count": ["bolt_count", "web_hole_count"],
            "counterbore_d": ["counterbore_d"],
            "counterbore_depth": ["counterbore_depth"],
            "across_flats": ["across_flats"],
            "bottom_outer_d": ["bottom_outer_d"],
            "top_outer_d": ["top_outer_d"],
            "module_m": ["module_m"],
            "teeth_count": ["teeth_count"],
            "face_width": ["face_width", "rim_width"],
            "keyway_width": ["keyway_width"],
            "keyway_depth": ["keyway_depth"],
            "slot_width": ["slot_width"],
            "fin_height": ["fin_height"],
            "fin_thickness": ["fin_thickness", "rib_thickness"],
            "base_thickness": ["base_thickness", "base_height"],
            "fin_count": ["fin_count", "rib_count"],
            "groove_depth": ["groove_depth"],
            "groove_width": ["groove_width"],
            "pipe_outer_d": ["pipe_outer_d"],
            "rib_outer_d": ["rib_outer_d"],
        }
        for src_key, val in nums.items():
            for target_param in key_aliases.get(src_key, []):
                if target_param in params:
                    params[target_param] = val

        # Check negative cues (e.g. "no central bore", "without center hole", "no fillet")
        if "no central" in p_low or "without central" in p_low or ("central" not in p_low and "bore" not in p_low and tmpl.template_id == "rectangular_mounting_plate"):
            if "center_bore_d" in params and "bore_diameter" not in nums and not stds.get("nema"):
                params["center_bore_d"] = 0.0
        if "rib" in p_low or "gusset" in p_low:
            if "rib_thickness" in params and params["rib_thickness"] == 0.0:
                params["rib_thickness"] = params.get("thickness", 8.0)

        # If CV metrology is provided (Image-to-CAD without explicit prompt dimensions),
        # use the 2D bounding-box aspect ratio and internal hole detections to seed `params`!
        if metrology is not None and not nums:
            ar = metrology.fg_aspect_width_over_height
            if ar > 1.35 and "length" in params and "thickness" in params:
                params["thickness"] = round(params["length"] / max(ar * 2.2, 2.5), 2)

        # Replace PARAMS block in template code
        params_formatted = json.dumps(params, indent=4)
        updated_code = re.sub(
            r"PARAMS\s*=\s*\{[^}]*\}",
            f"PARAMS = {params_formatted}",
            tmpl.code,
            count=1,
        )
        return updated_code

    def generate_candidates(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        n_candidates: int = 3,
    ) -> List[Tuple[str, str]]:
        search_query = prompt or ""
        if not search_query.strip() and metrology is not None:
            # Infer likely structural families from CV metrology when only an image is given!
            if len(metrology.detected_ellipses) >= 3 or metrology.estimated_internal_holes >= 4:
                search_query = "flange circular bolt circle holes plate"
            elif metrology.fg_fill_ratio < 0.58:
                search_query = "l-bracket u-channel bracket angle"
            else:
                search_query = "rectangular plate housing cylinder"

        top_templates = self.rag.retrieve(search_query, top_k=max(n_candidates, 3))
        results: List[Tuple[str, str]] = []
        is_ind = self.freeform.is_strong_industrial_template_match(prompt) or (not prompt.strip() and metrology is not None)

        if not is_ind and prompt.strip():
            ff_tag, ff_code = self.freeform.compile(prompt)
            results.append((ff_tag, ff_code))

        for tmpl in top_templates:
            if len(results) >= max(n_candidates, 1):
                break
            code = self._customize_template(tmpl, prompt, metrology)
            results.append((f"{self.name}:{tmpl.template_id}", code))

        if is_ind and prompt.strip() and len(results) < max(n_candidates, 2):
            ff_tag, ff_code = self.freeform.compile(prompt)
            results.append((ff_tag, ff_code))

        return results[: max(n_candidates, 1)]

    def refine_candidate(
        self,
        code: str,
        prompt: str,
        feedback_text: str,
        diagnostic_sheet_path: Optional[Path] = None,
        target_image_path: Optional[Path] = None,
    ) -> Optional[str]:
        """Deterministically repair common CADTests failures (e.g., bounding-box mismatch or missing holes)."""
        # If bounding_box_dimensions failed, parse expected vs actual from feedback_text and rescale PARAMS
        m_bbox = re.search(
            r"bounding_box_dimensions:\s*expected=\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\).*?actual=\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\)",
            feedback_text,
        )
        if m_bbox:
            ex, ey, ez = float(m_bbox.group(1)), float(m_bbox.group(2)), float(m_bbox.group(3))
            ax, ay, az = float(m_bbox.group(4)), float(m_bbox.group(5)), float(m_bbox.group(6))
            if ax > 1e-3 and ay > 1e-3 and az > 1e-3:
                sx, sy, sz = ex / ax, ey / ay, ez / az
                if abs(sx - sy) < 0.05 and abs(sy - sz) < 0.05:
                    return code + f"\nresult = cq.Workplane('XY').newObject([result.val().scale({sx:.6f})])\n"
        return None


class OpenAICompatibleBackend(ModelBackend):
    """Cloud or Local VLM Backend speaking the OpenAI Chat Completions API (OpenAI, OpenRouter, Gemini, vLLM, Ollama)."""

    name: str = "vlm_api"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("FORGECAD_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GROQ_API_KEY")
        )
        self.base_url = (
            base_url
            or os.environ.get("FORGECAD_BASE_URL")
            or (
                "https://openrouter.ai/api/v1"
                if os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY")
                else (
                    "https://generativelanguage.googleapis.com/v1beta/openai"
                    if os.environ.get("GEMINI_API_KEY") and not os.environ.get("OPENAI_API_KEY")
                    else (
                        "https://api.groq.com/openai/v1"
                        if os.environ.get("GROQ_API_KEY") and not os.environ.get("OPENAI_API_KEY")
                        else "https://api.openai.com/v1"
                    )
                )
            )
        )
        self.model = model or os.environ.get("FORGECAD_MODEL", "gpt-4o")

    def is_available(self) -> bool:
        return bool(self.api_key) or ("localhost" in self.base_url or "127.0.0.1" in self.base_url)

    @staticmethod
    def _encode_image_b64(path: Path) -> str:
        return base64.b64encode(path.read_bytes()).decode("ascii")

    @staticmethod
    def _extract_code(text: str) -> str:
        return normalize_cadquery_code(text)

    def _chat(self, user_content: List[Dict[str, Any]], temperature: float = 0.2) -> Optional[str]:
        if not self.is_available():
            return None
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "ForgeCAD/2.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_ARCHITECT_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                raw = data["choices"][0]["message"]["content"]
                return self._extract_code(raw)
        except Exception:
            try:
                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(url, headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    raw = data["choices"][0]["message"]["content"]
                    return self._extract_code(raw)
            except Exception:
                return None

    def generate_candidates(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        n_candidates: int = 1,
    ) -> List[Tuple[str, str]]:
        if not self.is_available():
            return []

        text_parts = [f"USER DESIGN SPECIFICATION:\n{prompt or '(Reconstruct the 3D CAD model shown in the input image)'}"]
        if standards_notes:
            text_parts.append("EXACT ENGINEERING STANDARD DIMENSIONS:\n" + "\n".join(standards_notes))
        if metrology is not None:
            text_parts.append(metrology.to_prompt_summary())
        if rag_context:
            text_parts.append(rag_context)

        content: List[Dict[str, Any]] = [{"type": "text", "text": "\n\n".join(text_parts)}]
        if image_path is not None and image_path.exists():
            b64 = self._encode_image_b64(image_path)
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            )

        out: List[Tuple[str, str]] = []
        for i in range(n_candidates):
            temp = 0.15 if i == 0 else 0.45
            code = self._chat(content, temperature=temp)
            if code:
                out.append((f"{self.name}:{self.model}#{i}", code))
        return out

    def refine_candidate(
        self,
        code: str,
        prompt: str,
        feedback_text: str,
        diagnostic_sheet_path: Optional[Path] = None,
        target_image_path: Optional[Path] = None,
    ) -> Optional[str]:
        if not self.is_available():
            return None
        msg = (
            f"ORIGINAL SPECIFICATION:\n{prompt}\n\n"
            f"CURRENT CADQUERY SCRIPT:\n```python\n{code}\n```\n\n"
            f"EXECUTION, B-REP TOPOLOGY & CADTests FEEDBACK:\n{feedback_text}\n\n"
            "Fix all failed assertions or visual discrepancies while preserving working features and the `PARAMS` + `build(PARAMS)` structure. Return ONLY the corrected Python script."
        )
        content: List[Dict[str, Any]] = [{"type": "text", "text": msg}]
        if diagnostic_sheet_path is not None and diagnostic_sheet_path.exists():
            b64 = self._encode_image_b64(diagnostic_sheet_path)
            content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            )
        return self._chat(content, temperature=0.15)


class LocalHFSpecialistBackend(ModelBackend):
    """Local GPU HuggingFace Specialist Backend (Optimized for RTX 4060 8GB VRAM + Larger Server GPUs).

    Supports open-weight 2B-7B Qwen2-VL / Qwen2.5-VL CAD checkpoints:
    - `maksimko123/cadrille-rl`
    - `kulibinai/cadevolve-rl1`
    - `kulibinai/cadreasoner`
    - `AdityaJoglekar/Ortho2CAD`
    """

    name: str = "hf_specialist_gpu"

    def __init__(
        self,
        model_id: Optional[str] = None,
        load_in_4bit: bool = False,
    ) -> None:
        self.model_id = model_id or os.environ.get("FORGECAD_HF_MODEL", "maksimko123/cadrille-rl")
        self.load_in_4bit = load_in_4bit
        self._model: Any = None
        self._processor: Any = None

    def is_available(self) -> bool:
        if os.environ.get("FORGECAD_ENABLE_LOCAL_HF", "0") != "1":
            return False
        try:
            import torch  # type: ignore

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def _lazy_load(self) -> bool:
        if self._model is not None:
            return True
        if not self.is_available():
            return False
        try:
            import torch  # type: ignore
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration  # type: ignore

            kwargs: Dict[str, Any] = {"device_map": "auto"}
            if self.load_in_4bit:
                kwargs["load_in_4bit"] = True
            else:
                kwargs["torch_dtype"] = torch.bfloat16
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            self._model = Qwen2VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
            self._model.eval()
            return True
        except Exception:
            return False

    def generate_candidates(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        n_candidates: int = 1,
    ) -> List[Tuple[str, str]]:
        if not self._lazy_load():
            return []
        try:
            from PIL import Image
            import torch  # type: ignore

            messages: List[Dict[str, Any]] = [{"role": "user", "content": []}]
            if image_path is not None and image_path.exists():
                messages[0]["content"].append({"type": "image", "image": str(image_path)})
            messages[0]["content"].append(
                {
                    "type": "text",
                    "text": prompt or "Generate executable CadQuery Python code reconstructing this 3D CAD part.",
                }
            )
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            img_inputs = [Image.open(image_path).convert("RGB")] if (image_path and image_path.exists()) else None
            inputs = self._processor(
                text=[text_input], images=img_inputs, padding=True, return_tensors="pt"
            ).to(self._model.device)
            with torch.no_grad():
                out_ids = self._model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            generated = self._processor.batch_decode(
                out_ids[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )[0]
            code = OpenAICompatibleBackend._extract_code(generated)
            return [(f"{self.name}:{self.model_id}", code)]
        except Exception:
            return []


class HybridEnsembleBackend(ModelBackend):
    """Combines Multi-Provider Free/Local LLM Manager + Frontier VLM API + Local GPU Specialist + Deterministic Parametric Compiler."""

    name: str = "hybrid_ensemble"

    def __init__(
        self,
        vlm_backend: Optional[OpenAICompatibleBackend] = None,
        hf_backend: Optional[LocalHFSpecialistBackend] = None,
        rule_backend: Optional[RuleBasedParametricBackend] = None,
        llm_manager: Optional[FreeAndLocalLLMManager] = None,
    ) -> None:
        self.vlm = vlm_backend or OpenAICompatibleBackend()
        self.hf = hf_backend or LocalHFSpecialistBackend()
        self.rule = rule_backend or RuleBasedParametricBackend()
        self.llm_manager = llm_manager or get_default_llm_manager()

    def generate_with_self_correction(
        self,
        prompt: str,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        max_attempts: int = 3,
        image_path: Optional[Path] = None,
    ) -> Optional[Tuple[str, str, List[str]]]:
        """Generate a verified CadQuery script via `FreeAndLocalLLMManager` with B-Rep self-correction."""
        return self.llm_manager.generate_with_self_correction(
            prompt=prompt,
            rag_context=rag_context,
            standards_notes=standards_notes,
            max_attempts=max_attempts,
            image_path=image_path,
        )

    def chat_edit_cad_code(
        self,
        current_code: str,
        instruction: str,
        prompt_context: str = "",
        prefer_llm: bool = False,
        selected_face: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, List[str]]:
        """Edit an existing parametric CadQuery script using `FreeAndLocalLLMManager` + `apply_nl_delta_offline`."""
        return self.llm_manager.chat_edit_cad_code(
            current_code=current_code,
            instruction=instruction,
            prompt_context=prompt_context,
            prefer_llm=prefer_llm,
            selected_face=selected_face,
        )

    def generate_candidates(
        self,
        prompt: str,
        image_path: Optional[Path] = None,
        metrology: Optional[ImageMetrologyReport] = None,
        rag_context: str = "",
        standards_notes: Optional[List[str]] = None,
        n_candidates: int = 3,
    ) -> List[Tuple[str, str]]:
        candidates: List[Tuple[str, str]] = []

        # 1. Always generate deterministic Parametric Compiler candidates (26+ FreeformCSGCompiler archetypes
        #    + 18 industrial RAG templates) so the ensemble has an instant, verified baseline!
        rule_cands = self.rule.generate_candidates(
            prompt=prompt,
            image_path=image_path,
            metrology=metrology,
            rag_context=rag_context,
            standards_notes=standards_notes,
            n_candidates=max(1, n_candidates),
        )
        candidates.extend(rule_cands)

        # 2. Local GPU Specialist (if enabled and GPU present)
        if self.hf.is_available():
            candidates.extend(
                self.hf.generate_candidates(
                    prompt=prompt,
                    image_path=image_path,
                    metrology=metrology,
                    rag_context=rag_context,
                    standards_notes=standards_notes,
                    n_candidates=1,
                )
            )

        # 3. Free/Local LLM Manager with Self-Correction (if local Ollama, API key, or FORGECAD_ENABLE_FREE_LLM=1)
        use_free_llm = (
            os.environ.get("FORGECAD_ENABLE_FREE_LLM", "0") == "1"
            or (self.llm_manager.provider_id != "pollinations_free" and self.llm_manager.is_provider_ready())
        )
        if use_free_llm:
            sc_res = self.llm_manager.generate_with_self_correction(
                prompt=prompt,
                rag_context=rag_context,
                standards_notes=standards_notes,
                max_attempts=2,
                image_path=image_path,
            )
            if sc_res is not None:
                sc_tag, sc_code, _ = sc_res
                candidates.insert(0, (f"self_correcting_llm:{sc_tag}", sc_code))

        # 4. Frontier VLM API (if API key or local vLLM endpoint configured and not already run above)
        elif self.vlm.is_available():
            vlm_cands = self.vlm.generate_candidates(
                prompt=prompt,
                image_path=image_path,
                metrology=metrology,
                rag_context=rag_context,
                standards_notes=standards_notes,
                n_candidates=1,
            )
            candidates = vlm_cands + candidates

        return candidates[: max(n_candidates, len(candidates))]

    def refine_candidate(
        self,
        code: str,
        prompt: str,
        feedback_text: str,
        diagnostic_sheet_path: Optional[Path] = None,
        target_image_path: Optional[Path] = None,
    ) -> Optional[str]:
        if self.vlm.is_available():
            refined = self.vlm.refine_candidate(
                code=code,
                prompt=prompt,
                feedback_text=feedback_text,
                diagnostic_sheet_path=diagnostic_sheet_path,
                target_image_path=target_image_path,
            )
            if refined:
                return refined
        det_refined = self.rule.refine_candidate(
            code=code,
            prompt=prompt,
            feedback_text=feedback_text,
            diagnostic_sheet_path=diagnostic_sheet_path,
            target_image_path=target_image_path,
        )
        if det_refined:
            return det_refined
        # Also attempt offline NL delta repair if prompt specifies dimensions/holes missing from candidate
        _, delta_code, delta_logs = apply_nl_delta_offline(code, prompt)
        if delta_code != code and not any("Preserved last valid" in lg for lg in delta_logs):
            return delta_code
        return None
