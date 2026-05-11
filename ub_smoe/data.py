"""Data loading and federated splitting for Commonsense-15K.

Commonsense-15K follows the LLM-Adapters Alpaca-style format:
``{"instruction": str, "input": str, "output": str}``. The full benchmark
contains eight datasets (boolq, piqa, social_i_qa, hellaswag, winogrande,
ARC-Challenge, ARC-Easy, openbookqa) sampled to ~15k total training examples.

This module provides:

* :func:`load_commonsense` — loads the training JSON, tokenizes with Alpaca
  prompts, and masks the prompt tokens in the labels (i.e. only the response
  contributes to the loss).
* :func:`split_for_clients` — random IID split of the tokenized dataset into
  ``num_clients`` shards.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)


PROMPT_WITH_INPUT = """\
Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}"""

PROMPT_WITHOUT_INPUT = """\
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
{output}"""


def _format_prompt(example: dict[str, Any]) -> str:
    if example.get("input"):
        return PROMPT_WITH_INPUT.format(
            instruction=example["instruction"],
            input=example["input"],
            output=example.get("output", ""),
        )
    return PROMPT_WITHOUT_INPUT.format(
        instruction=example["instruction"],
        output=example.get("output", ""),
    )


def _format_prompt_no_output(example: dict[str, Any]) -> str:
    """Same prompt but with an empty output -- used to compute the prompt length so we can mask it in the labels."""
    if example.get("input"):
        return PROMPT_WITH_INPUT.format(
            instruction=example["instruction"],
            input=example["input"],
            output="",
        )
    return PROMPT_WITHOUT_INPUT.format(
        instruction=example["instruction"],
        output="",
    )


def _tokenize(prompt: str, tokenizer, max_seq_length: int, add_eos: bool = True) -> dict[str, list[int]]:
    out = tokenizer(prompt, truncation=True, max_length=max_seq_length, padding=False, return_tensors=None)
    if (
        add_eos
        and out["input_ids"][-1] != tokenizer.eos_token_id
        and len(out["input_ids"]) < max_seq_length
    ):
        out["input_ids"].append(tokenizer.eos_token_id)
        out["attention_mask"].append(1)
    return out


def _build_example(example: dict[str, Any], tokenizer, max_seq_length: int) -> dict[str, Any]:
    full = _tokenize(_format_prompt(example), tokenizer, max_seq_length, add_eos=True)
    prompt_only = _tokenize(
        _format_prompt_no_output(example), tokenizer, max_seq_length, add_eos=False
    )
    prompt_len = len(prompt_only["input_ids"])

    labels = list(full["input_ids"])
    # Mask the prompt tokens so loss is only on the response.
    for i in range(min(prompt_len, len(labels))):
        labels[i] = -100

    return {
        "input_ids": full["input_ids"],
        "attention_mask": full["attention_mask"],
        "labels": labels,
    }


def load_commonsense(
    data_path: str,
    tokenizer,
    max_seq_length: int = 512,
    seed: int | None = 42,
    num_proc: int = 4,
) -> Dataset:
    """Load and tokenize the Commonsense-15K training set.

    Args:
        data_path: path to a local JSON file (Alpaca format) or an HF dataset id.
        tokenizer: tokenizer to use (must have ``eos_token_id`` set).
        max_seq_length: truncate sequences to this length.
        seed: shuffle seed.
        num_proc: parallelism for ``Dataset.map``.

    Returns:
        Tokenized ``Dataset`` with ``input_ids``, ``attention_mask``, ``labels``.
    """
    if data_path.endswith(".json") or data_path.endswith(".jsonl"):
        raw = load_dataset("json", data_files=data_path)["train"]
    else:
        raw = load_dataset(data_path, split="train")

    if seed is not None:
        raw = raw.shuffle(seed=seed)

    def _map(example: dict[str, Any]) -> dict[str, Any]:
        return _build_example(example, tokenizer, max_seq_length)

    tokenized = raw.map(
        _map,
        num_proc=num_proc,
        remove_columns=raw.column_names,
        desc="Tokenizing commonsense-15K",
    )
    logger.info("Loaded %d tokenized examples from %s", len(tokenized), data_path)
    return tokenized


def split_for_clients(
    dataset: Dataset, num_clients: int, seed: int | None = 42
) -> list[Dataset]:
    """Random IID split of ``dataset`` into ``num_clients`` shards.

    Each example is assigned to a client uniformly at random. Heterogeneity in
    UB-SMoE is created via differing per-client K_c, not via non-IID data
    splits (see ``hetero_top_k`` in :class:`UBSMoEConfig`).
    """
    if num_clients <= 0:
        raise ValueError(f"num_clients must be positive, got {num_clients}")
    n = len(dataset)
    if n == 0:
        return [dataset.select([]) for _ in range(num_clients)]

    rng = np.random.default_rng(seed)
    assignments = rng.integers(0, num_clients, size=n)
    shards: list[Dataset] = []
    for c in range(num_clients):
        idx = np.where(assignments == c)[0].tolist()
        shards.append(dataset.select(idx))
        logger.info("Client %d: %d examples", c, len(idx))
    return shards
