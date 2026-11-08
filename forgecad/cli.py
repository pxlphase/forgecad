"""ForgeCAD Command-Line Interface (`forgecad generate`, `forgecad benchmark`, `forgecad serve`, `forgecad catalog`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from forgecad.agent.orchestrator import ForgeCADOrchestrator, GenerationRequest
from forgecad.datasets.benchmark_suite import run_hidden_target_benchmark
from forgecad.datasets.hf_bootstrapper import (
    RECOMMENDED_DATASETS,
    RECOMMENDED_MODELS_RTX4060,
    RECOMMENDED_MODELS_SERVER_GPU,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="forgecad",
        description="ForgeCAD: Hybrid Agentic Prompt & Image to CAD Toolkit",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. `forgecad generate`
    p_gen = sub.add_parser("generate", help="Generate a verified CAD model (.STEP, .STL, .PY) from prompt/image")
    p_gen.add_argument("--prompt", "-p", type=str, default="", help="Natural language CAD prompt")
    p_gen.add_argument("--image", "-i", type=str, default=None, help="Path to input image / blueprint")
    p_gen.add_argument("--out-dir", "-o", type=str, default="/tmp/forgecad_out", help="Output directory")
    p_gen.add_argument("--name", "-n", type=str, default="part", help="Output part base filename")
    p_gen.add_argument("--candidates", "-k", type=int, default=3, help="Number of swarm candidates")
    p_gen.add_argument("--no-opt", action="store_true", help="Disable CADFit continuous parameter optimization")

    # 2. `forgecad benchmark`
    p_bench = sub.add_parser("benchmark", help="Run the L1-L4 + Image2CAD Hidden-Target Benchmark Suite")
    p_bench.add_argument("--out-dir", "-o", type=str, default="/tmp/forgecad_benchmark", help="Benchmark output dir")

    # 3. `forgecad catalog`
    sub.add_parser("catalog", help="Print recommended HuggingFace datasets and RTX 4060 / Server GPU specialist models")

    # 4. `forgecad serve`
    p_serve = sub.add_parser("serve", help="Start the FastAPI server")
    p_serve.add_argument("--host", type=str, default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "generate":
        orch = ForgeCADOrchestrator()
        req = GenerationRequest(
            prompt=args.prompt,
            image_path=args.image,
            output_dir=Path(args.out_dir),
            part_name=args.name,
            n_candidates=args.candidates,
            enable_param_optimization=not args.no_opt,
        )
        resp = orch.run(req)
        print(json.dumps(resp.to_summary_dict(), indent=2))
        if not resp.success:
            sys.exit(1)

    elif args.command == "benchmark":
        summary = run_hidden_target_benchmark(output_dir=Path(args.out_dir))
        print(summary.to_markdown_table())

    elif args.command == "catalog":
        print(
            json.dumps(
                {
                    "datasets": RECOMMENDED_DATASETS,
                    "rtx4060_8gb_models": RECOMMENDED_MODELS_RTX4060,
                    "server_gpu_models": RECOMMENDED_MODELS_SERVER_GPU,
                },
                indent=2,
            )
        )

    elif args.command == "serve":
        import uvicorn

        uvicorn.run("forgecad.app.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
