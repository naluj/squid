"""Drop-in Jev / System One compatible FastAPI server for Inkling-2-Mini decision models."""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from decisions.metrics import TemperatureCalibrator, softmax_np
from decisions.schema import DecisionExample


class QuestionSpec(BaseModel):
    type: Literal["choice", "noul", "score"]
    instructions: str
    criteria: dict[str, str | None] | list[str] | None = None
    options: list[str] | None = None


class SystemOneRequest(BaseModel):
    state: Any
    questions: dict[str, QuestionSpec] = Field(..., min_length=1)


class DecisionOutput(BaseModel):
    type: Literal["choice", "noul", "score"]
    answer: Any
    confidence: float
    probabilities: dict[str, float]
    expected_score: float | None = None


class SystemOneResponse(BaseModel):
    model: str
    latency_ms: float
    decisions: dict[str, DecisionOutput]


LogitScorer = Callable[[DecisionExample], list[float]]


def spec_to_example(qid: str, state: Any, spec: QuestionSpec) -> tuple[DecisionExample, list[str]]:
    state_str = state if isinstance(state, str) else str(state)
    if spec.type == "noul":
        raw_labels = ["no", "yes"]
        options = ["no", "yes"]
        criteria = {k: str(v) for k, v in spec.criteria.items() if v} if isinstance(spec.criteria, dict) else None
    elif spec.type == "score":
        if isinstance(spec.criteria, list):
            raw_labels = [str(i) for i in range(len(spec.criteria))]
            options = [f"{i} — {c}" for i, c in enumerate(spec.criteria)]
        elif isinstance(spec.criteria, dict):
            raw_labels = list(spec.criteria.keys())
            options = [f"{k} — {v}" if v else k for k, v in spec.criteria.items()]
        elif spec.options:
            raw_labels = [str(i) for i in range(len(spec.options))]
            options = list(spec.options)
        else:
            raise ValueError("score question requires criteria or options")
        criteria = None
    else:  # choice
        if isinstance(spec.criteria, dict):
            raw_labels = list(spec.criteria.keys())
            options = [f"{k}: {v}" if v else k for k, v in spec.criteria.items()]
        elif spec.options:
            raw_labels = list(spec.options)
            options = list(spec.options)
        else:
            raise ValueError("choice question requires criteria or options")
        criteria = None

    ex = DecisionExample(
        id=qid,
        source="api",
        split="inference",
        decision_type=spec.type,
        state=state_str,
        question=spec.instructions,
        options=options,
        criteria=criteria,
    )
    return ex, raw_labels


def create_app(
    scorer: LogitScorer,
    calibrator: TemperatureCalibrator | None = None,
    model_id: str = "inkling-2-mini-decision-v1",
) -> FastAPI:
    app = FastAPI(title="Decisions System One API", version="0.1.0")
    cal = calibrator or TemperatureCalibrator()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model": model_id, "temperatures": cal.temperatures}

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    def systemone(req: SystemOneRequest) -> SystemOneResponse:
        from concurrent.futures import ThreadPoolExecutor

        t0 = time.perf_counter()
        prepared: list[tuple[str, QuestionSpec, DecisionExample, list[str]]] = []
        for qid, spec in req.questions.items():
            try:
                ex, raw_labels = spec_to_example(qid, req.state, spec)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            prepared.append((qid, spec, ex, raw_labels))

        if len(prepared) == 1:
            logits_list = [scorer(prepared[0][2])]
        else:
            with ThreadPoolExecutor(max_workers=min(len(prepared), 8)) as pool:
                logits_list = list(pool.map(lambda item: scorer(item[2]), prepared))

        decisions: dict[str, DecisionOutput] = {}
        for (qid, spec, _ex, raw_labels), raw_logits in zip(prepared, logits_list):
            temp = cal.get_temperature(spec.type)
            probs = softmax_np(np.asarray(raw_logits, dtype=np.float64), temperature=temp).tolist()
            prob_map = {lbl: round(float(p), 6) for lbl, p in zip(raw_labels, probs)}
            top_idx = int(np.argmax(probs))

            if spec.type == "noul":
                answer: Any = bool(raw_labels[top_idx] == "yes")
                exp_score = None
            elif spec.type == "score":
                answer = int(raw_labels[top_idx]) if raw_labels[top_idx].isdigit() else raw_labels[top_idx]
                if all(lbl.isdigit() for lbl in raw_labels):
                    exp_score = round(sum(int(lbl) * p for lbl, p in zip(raw_labels, probs)), 5)
                else:
                    exp_score = None
            else:
                answer = raw_labels[top_idx]
                exp_score = None

            decisions[qid] = DecisionOutput(
                type=spec.type,
                answer=answer,
                confidence=round(float(probs[top_idx]), 6),
                probabilities=prob_map,
                expected_score=exp_score,
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return SystemOneResponse(model=model_id, latency_ms=latency_ms, decisions=decisions)

    return app


def load_local_unsloth_app(
    lora_dir: str,
    base_model: str = "unsloth/Inkling-2-Mini",
    max_seq_len: int = 3584,
) -> FastAPI:
    """Load a trained Inkling-2-Mini decision LoRA + calibration.json into a live FastAPI app."""
    import json
    from pathlib import Path
    import torch
    from unsloth import FastModel
    from decisions.train_inkling_g4 import (
        encode_decision_prompt,
        forward_last_logits,
        resolve_option_token_ids,
    )

    lora_path = Path(lora_dir)
    cal_file = lora_path / "calibration.json"
    cal_data = json.loads(cal_file.read_text(encoding="utf-8")) if cal_file.exists() else {}
    calibrator = TemperatureCalibrator(cal_data.get("temperatures"))

    model, tokenizer = FastModel.from_pretrained(
        model_name=str(lora_path),
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        full_finetuning=False,
    )
    model.eval()
    device = next(model.parameters()).device
    opt_map = resolve_option_token_ids(tokenizer)

    @torch.no_grad()
    def scorer(ex: DecisionExample) -> list[float]:
        ids = encode_decision_prompt(tokenizer, ex, max_seq_len=max_seq_len)
        logits = forward_last_logits(model, torch.tensor([ids], dtype=torch.long, device=device))
        opt_ids = [opt_map[ltr] for ltr in ex.letters()]
        return logits.float()[opt_ids].cpu().tolist()

    return create_app(scorer=scorer, calibrator=calibrator, model_id=f"{base_model}::{lora_path.name}")


def load_tinker_app(
    checkpoint_json_path: str | None = None,
    tinker_model_path: str | None = None,
    base_model: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free",
    max_seq_len: int = 8192,
) -> FastAPI:
    """Create a FastAPI System One server backed by a Tinker Inkling-2-Mini checkpoint."""
    import asyncio
    import json
    from pathlib import Path
    from dotenv import load_dotenv
    import tinker
    from tinker import types
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    from decisions.schema import OPTION_LETTERS
    from decisions.train_tinker import build_inkling_prompt_tokens

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    temps: dict[str, float] | None = None
    if checkpoint_json_path is not None:
        meta = json.loads(Path(checkpoint_json_path).read_text(encoding="utf-8"))
        tinker_model_path = tinker_model_path or meta.get("tinker_checkpoint")
        base_model = meta.get("model_name", base_model)
        temps = meta.get("temperatures")

    calibrator = TemperatureCalibrator(temps)
    tokenizer = get_tokenizer(base_model)
    renderer = get_renderer(model_info.get_recommended_renderer_name(base_model), tokenizer)
    opt_map = {ch: int(tokenizer.encode(ch, add_special_tokens=False)[0]) for ch in OPTION_LETTERS}

    sc = tinker.ServiceClient()
    if tinker_model_path:
        sampler = sc.create_sampling_client(model_path=tinker_model_path).result()
        model_id = tinker_model_path
    else:
        sampler = sc.create_sampling_client(base_model=base_model).result()
        model_id = base_model

    def scorer(ex: DecisionExample) -> list[float]:
        prompt_ids = build_inkling_prompt_tokens(renderer, ex, max_seq_len=max_seq_len)
        opt_ids = [opt_map[ltr] for ltr in ex.letters()]
        probe = types.ModelInput.from_ints(prompt_ids + [opt_ids[0]])
        resp = sampler.sample(
            prompt=probe,
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0),
            include_prompt_logprobs=True,
            topk_prompt_logprobs=20,
        ).result()
        topk = dict(resp.topk_prompt_logprobs[-1] or [])
        floor_lp = min(topk.values()) - 2.0 if topk else -20.0
        return [float(topk.get(tid, floor_lp)) for tid in opt_ids]

    return create_app(scorer=scorer, calibrator=calibrator, model_id=model_id)


