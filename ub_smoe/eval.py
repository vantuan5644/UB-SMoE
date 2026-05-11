"""Commonsense reasoning evaluation for UB-SMoE.

The eight Commonsense datasets follow a fixed prompt template and a small,
dataset-specific answer vocabulary. We generate up to 32 tokens with greedy-ish
sampling and extract the answer with simple regexes (LLM-Adapters convention).

We always use HuggingFace ``model.generate`` (not vLLM). vLLM cannot accept a
custom ``num_experts_per_tok`` at runtime, which UB-SMoE relies on for
heterogeneous-K_c inference.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from typing import Iterable

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import PROMPT_WITH_INPUT, PROMPT_WITHOUT_INPUT

logger = logging.getLogger(__name__)


_ANSWER_PATTERNS = {
    "boolq": r"true|false",
    "piqa": r"solution1|solution2",
    "social_i_qa": r"answer1|answer2|answer3|answer4|answer5",
    "ARC-Challenge": r"answer1|answer2|answer3|answer4|answer5",
    "ARC-Easy": r"answer1|answer2|answer3|answer4|answer5",
    "openbookqa": r"answer1|answer2|answer3|answer4|answer5",
    "hellaswag": r"ending1|ending2|ending3|ending4",
    "winogrande": r"option1|option2",
}


def extract_answer(dataset: str, completion: str) -> str:
    pattern = _ANSWER_PATTERNS.get(dataset)
    if pattern is None:
        raise ValueError(f"Unsupported dataset: {dataset}")
    matches = re.findall(pattern, completion.strip().lower())
    return matches[0] if matches else ""


def _format_eval_prompt(instruction: str, input_text: str | None = None) -> str:
    """Prompt template used for evaluation -- identical to the training format with empty output."""
    if input_text:
        return PROMPT_WITH_INPUT.format(instruction=instruction, input=input_text, output="")
    return PROMPT_WITHOUT_INPUT.format(instruction=instruction, output="")


def _batched(items: list, batch_size: int) -> Iterable[list]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def evaluate_commonsense(
    model_path: str,
    dataset_name: str,
    data_path: str,
    *,
    batch_size: int = 16,
    max_new_tokens: int = 32,
    client_top_k: int | None = None,
    device: str = "auto",
    output_csv: str | None = None,
    limit: int | None = None,
) -> float:
    """Greedy-ish HF generation, regex answer extraction, accuracy.

    Args:
        model_path: directory with a HF-saved checkpoint (config.json + weights).
        dataset_name: one of :data:`_ANSWER_PATTERNS`.
        data_path: JSON file with a list of ``{"instruction", "input", "answer"}``.
        batch_size, max_new_tokens: generation params.
        client_top_k: override ``config.num_experts_per_tok`` at inference time
            so we can evaluate at a different K_c than was used in training.
        device: ``device_map`` passed to ``from_pretrained``.
        output_csv: optional CSV path; one row per ``(model_path, dataset, accuracy, top_k)``.
        limit: optionally truncate the dataset for quick sanity runs.

    Returns:
        Accuracy in ``[0, 1]``.
    """
    with open(data_path) as f:
        dataset = json.load(f)
    if limit is not None:
        dataset = dataset[:limit]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    model_kwargs: dict = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16,
        "device_map": device,
    }
    if client_top_k is not None:
        # Force config override so DMR uses the requested K_c.
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        config.num_experts_per_tok = int(client_top_k)
        model_kwargs["config"] = config

    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)
    model.eval()

    instructions = [d.get("instruction", "") for d in dataset]
    inputs = [d.get("input", "") for d in dataset]
    answers = [d.get("answer", "") for d in dataset]

    completions: list[str] = []
    for batch in tqdm(list(_batched(list(zip(instructions, inputs)), batch_size)), desc=f"Generating ({dataset_name})"):
        prompts = [_format_eval_prompt(instr, inp) for instr, inp in batch]
        toks = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **toks,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_only = gen[:, toks.input_ids.shape[1] :]
        completions.extend(tokenizer.batch_decode(gen_only, skip_special_tokens=True))

    correct = 0
    for completion, gold in zip(completions, answers):
        if extract_answer(dataset_name, completion) == gold:
            correct += 1
    acc = correct / max(1, len(answers))
    logger.info("[%s] accuracy = %.4f (%d / %d)", dataset_name, acc, correct, len(answers))

    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        new_file = not os.path.exists(output_csv)
        with open(output_csv, "a", newline="") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["model_path", "dataset", "accuracy", "client_top_k"])
            writer.writerow([model_path, dataset_name, f"{acc:.4f}", client_top_k if client_top_k is not None else ""])

    # Free GPU memory between datasets.
    del model
    torch.cuda.empty_cache()
    return acc
