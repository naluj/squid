"""Launch a drop-in Jev / System One compatible HTTP server backed by Tinker or local Unsloth LoRA."""
from __future__ import annotations

import argparse
import uvicorn

from decisions.server import load_local_unsloth_app, load_tinker_app


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve Inkling-2-Mini System One decision model")
    ap.add_argument("--backend", choices=("tinker", "local"), default="tinker")
    ap.add_argument("--checkpoint-json", type=str, default="runs/tinker_v1/best_checkpoint.json")
    ap.add_argument("--lora-dir", type=str, default=None)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    if args.backend == "local":
        if not args.lora_dir:
            raise SystemExit("--lora-dir is required for --backend local")
        app = load_local_unsloth_app(args.lora_dir)
    else:
        app = load_tinker_app(checkpoint_json_path=args.checkpoint_json)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
