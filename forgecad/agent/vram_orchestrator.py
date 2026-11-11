"""ForgeCAD v3.0 Stage VRAM Orchestrator (`StageVRAMOrchestrator`).

Architected according to Section 4.2 of `MASTER_ARCHITECTURE_BLUEPRINT_2026.md`:
- Manages GPU memory lifecycles across the 6-stage pipeline to prevent CUDA Out Of Memory errors.
- Tailored for:
  1. Ultra-Compute Tier (40–100 GB VRAM: NVIDIA Brev A100 / H100 / L40S): Keeps all models warm in VRAM.
  2. Production Server Tier (16–24 GB VRAM: RTX 4090 / L4 / A10G): Pinned CPU memory + sequential loading
     with stage-boundary garbage collection and cache flushes.
  3. Local Developer Tier (8 GB VRAM: RTX 4060): Aggressive offloading + 4-bit NF4/FP8 quantization +
     deterministic geometric fallbacks.
  4. CPU Fallback Tier: High-speed NumPy/OpenCV/manifold3d algorithms with zero GPU dependence.
"""

from __future__ import annotations

import gc
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class HardwareProfile:
    """Hardware environment detection and capacity metrics."""

    device_type: str  # "cuda", "cpu"
    device_name: str
    total_vram_gb: float
    free_vram_gb: float
    hardware_tier: str  # "ultra_brev_40_100gb", "server_16_24gb", "local_8gb", "cpu_only"
    recommended_strategy: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StageVRAMOrchestrator:
    """Coordinates memory allocation, staged model loading, and cache flushes between stages."""

    _instance: Optional[StageVRAMOrchestrator] = None

    def __init__(self):
        self.profile = self.detect_hardware()
        self.current_stage: Optional[str] = None
        self.loaded_models: Dict[str, Any] = {}
        self.stage_history: List[Dict[str, Any]] = []

    @classmethod
    def get_instance(cls) -> StageVRAMOrchestrator:
        if cls._instance is None:
            cls._instance = StageVRAMOrchestrator()
        return cls._instance

    def detect_hardware(self) -> HardwareProfile:
        """Detect available GPU, VRAM capacity, and assign hardware execution tier."""
        try:
            import torch
            if torch.cuda.is_available():
                dev_idx = torch.cuda.current_device()
                name = torch.cuda.get_device_name(dev_idx)
                total_mem = torch.cuda.get_device_properties(dev_idx).total_memory / (1024**3)
                free_mem = torch.cuda.mem_get_info(dev_idx)[0] / (1024**3)

                if total_mem >= 38.0:
                    tier = "ultra_brev_40_100gb"
                    strategy = "warm_persistent_gpu"
                elif total_mem >= 15.0:
                    tier = "server_16_24gb"
                    strategy = "sequential_staged_offload"
                else:
                    tier = "local_8gb"
                    strategy = "quantized_nf4_with_geometric_fallbacks"

                return HardwareProfile(
                    device_type="cuda",
                    device_name=name,
                    total_vram_gb=round(total_mem, 2),
                    free_vram_gb=round(free_mem, 2),
                    hardware_tier=tier,
                    recommended_strategy=strategy,
                )
        except Exception:
            pass

        return HardwareProfile(
            device_type="cpu",
            device_name="Host CPU",
            total_vram_gb=0.0,
            free_vram_gb=0.0,
            hardware_tier="cpu_only",
            recommended_strategy="deterministic_geometric_engines",
        )

    def enter_stage(self, stage_name: str, required_vram_gb: float = 8.0) -> None:
        """Prepare GPU environment for a new stage, flushing VRAM if needed."""
        self.current_stage = stage_name
        tier = self.profile.hardware_tier

        # On 16-24GB GPU or 8GB GPU, flush cache between heavy stages
        if tier in ("server_16_24gb", "local_8gb"):
            self.flush_gpu_memory()

        self.stage_history.append({
            "stage": stage_name,
            "action": "enter",
            "tier": tier,
        })

    def exit_stage(self, stage_name: str, unload_model: bool = False) -> None:
        """Complete a stage, optionally moving models to CPU or unloading weights."""
        if unload_model and stage_name in self.loaded_models:
            del self.loaded_models[stage_name]

        if self.profile.hardware_tier != "ultra_brev_40_100gb":
            self.flush_gpu_memory()

        self.stage_history.append({
            "stage": stage_name,
            "action": "exit",
        })
        self.current_stage = None

    def flush_gpu_memory(self) -> None:
        """Force Python garbage collection and CUDA cache release."""
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        """Return live telemetry of VRAM usage and active stage."""
        self.profile = self.detect_hardware()
        return {
            "hardware": self.profile.to_dict(),
            "current_stage": self.current_stage,
            "loaded_models_count": len(self.loaded_models),
            "loaded_models": list(self.loaded_models.keys()),
        }
