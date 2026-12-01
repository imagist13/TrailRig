"""TrailRig-native ToolRL training and evaluation."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trailrig.contracts import to_jsonable
from trailrig.integrations.pytrio_backend import PyTRIOOptimizer
from trailrig.provenance import collect_provenance
from trailrig.storage import RunStore
from trailrig.toolrl.data import ToolExample, load_examples
from trailrig.toolrl.protocol import build_prompt, completion_to_response, stop_sequences
from trailrig.toolrl.reward import RewardConfig, ToolRewardResult, score_response
from trailrig.tracking import build_metrics_sink
from trailrig.trainers.grpo import TokenTrainingExample, TrainingBatch

PPO_CONFIG = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}


@dataclass(slots=True)
class ToolSample:
    prompt_tokens: list[int]
    response_tokens: list[int]
    logprobs: list[float]
    response: str
    stop_reason: str
    reward: ToolRewardResult
    advantage: float = 0.0


def _read_sequence(
    sequence: Any,
    tokenizer: Any,
    *,
    think_prefill: bool,
) -> tuple[list[int], list[float], str]:
    tokens = [int(token) for token in sequence.tokens]
    logprobs = [float(value) for value in sequence.logprobs]
    if len(tokens) != len(logprobs):
        raise ValueError("response tokens and logprobs have different lengths")
    text = sequence.text
    if text is None:
        text = tokenizer.decode(tokens, skip_special_tokens=False)
    return (
        tokens,
        logprobs,
        completion_to_response(
            str(text),
            tokenizer,
            think_prefill=think_prefill,
        ),
    )


def _assign_advantages(
    samples: list[ToolSample],
    group_size: int,
) -> None:
    for start in range(0, len(samples), group_size):
        group = samples[start : start + group_size]
        rewards = [sample.reward.reward for sample in group]
        mean = sum(rewards) / len(rewards)
        variance = sum((value - mean) ** 2 for value in rewards) / len(rewards)
        std = math.sqrt(variance)
        for sample in group:
            sample.advantage = 0.0 if std < 1e-6 else (sample.reward.reward - mean) / std


def _metrics(samples: list[ToolSample], examples: list[ToolExample]) -> dict[str, float]:
    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    tool_pairs = [
        sample for sample, example in zip(samples, examples, strict=True) if example.has_tool_call
    ]
    response_pairs = [
        sample
        for sample, example in zip(samples, examples, strict=True)
        if not example.has_tool_call
    ]
    degenerate_groups = 0
    for start in range(0, len(samples), 4):
        group = samples[start : start + 4]
        rewards = {sample.reward.reward for sample in group}
        degenerate_groups += len(rewards) == 1
    return {
        "reward/mean": avg([sample.reward.reward for sample in samples]),
        "reward/format": avg([sample.reward.format_reward for sample in samples]),
        "reward/correct": avg([sample.reward.correct_reward for sample in samples]),
        "reward/format_pass_rate": avg(
            [float(sample.reward.format_reward > 0) for sample in samples]
        ),
        "reward/exact_match": avg([float(sample.reward.exact_match) for sample in tool_pairs]),
        "reward/response_format_pass_rate": avg(
            [float(sample.reward.format_reward > 0) for sample in response_pairs]
        ),
        "rollout/gen_tokens": avg([len(sample.response_tokens) for sample in samples]),
        "rollout/truncated_rate": avg(
            [float(sample.stop_reason.lower() == "length") for sample in samples]
        ),
        "train/degenerate_group_rate": (degenerate_groups / max(1, math.ceil(len(samples) / 4))),
    }


def train_toolrl(
    *,
    data_path: Path,
    output_dir: Path,
    base_model: str,
    max_steps: int,
    questions_per_batch: int,
    group_size: int,
    max_prompt_tokens: int,
    max_tokens: int,
    learning_rate: float,
    rank: int,
    seed: int,
    run_name: str | None,
    tracking_mode: str,
) -> dict[str, Any]:
    try:
        import pytrio
    except ImportError as exc:
        raise RuntimeError("pytrio is required for ToolRL") from exc
    examples = load_examples(data_path)
    random.Random(seed).shuffle(examples)
    store = RunStore.create(output_dir, run_name or f"toolrl-{time.strftime('%Y%m%d-%H%M%S')}")
    config = {
        "recipe": "toolrl",
        "base_model": base_model,
        "data_path": str(data_path),
        "max_steps": max_steps,
        "questions_per_batch": questions_per_batch,
        "group_size": group_size,
        "max_prompt_tokens": max_prompt_tokens,
        "max_tokens": max_tokens,
        "learning_rate": learning_rate,
        "rank": rank,
        "seed": seed,
    }
    store.write_config(config)
    store.write_json(
        "provenance.json",
        collect_provenance(
            project_root=Path.cwd().resolve(),
            task_file=data_path,
            extra=config,
        ),
    )
    sink = build_metrics_sink(
        store,
        tracking={
            "kind": "swanlab",
            "project": "TrailRig-ToolRL",
            "mode": tracking_mode,
            "tags": ["toolrl", "pytrio"],
        }
        if tracking_mode != "disabled"
        else None,
        run_config=config,
    )

    service = pytrio.ServiceClient()
    training_client = service.create_lora_training_client(
        base_model=base_model,
        rank=rank,
        seed=seed,
    )
    tokenizer = training_client.get_tokenizer()
    prepared: list[tuple[ToolExample, list[int]]] = []
    for example in examples:
        prompt = build_prompt(tokenizer, example.instruction, example.input)
        if len(prompt) <= max_prompt_tokens:
            prepared.append((example, prompt))
    if not prepared:
        raise RuntimeError("no ToolRL examples fit the prompt limit")

    reward_config = RewardConfig()
    sampling_params = pytrio.SamplingParams(
        max_tokens=max_tokens,
        seed=seed,
        temperature=1.0,
        top_p=1.0,
        stop=stop_sequences(tokenizer),
    )
    checkpoint = None
    step_summaries = []
    try:
        for step in range(max_steps):
            sampling_client = training_client.save_weights_and_get_sampling_client()
            batch = [
                prepared[(step * questions_per_batch + index) % len(prepared)]
                for index in range(questions_per_batch)
            ]
            samples: list[ToolSample] = []
            sample_examples: list[ToolExample] = []
            for example, prompt in batch:
                response = sampling_client.sample(
                    prompt=pytrio.ModelInput.from_ints(prompt),
                    num_samples=group_size,
                    sampling_params=sampling_params,
                    return_text=True,
                ).result()
                for sequence in response.sequences:
                    tokens, logprobs, text = _read_sequence(
                        sequence,
                        tokenizer,
                        think_prefill=False,
                    )
                    samples.append(
                        ToolSample(
                            prompt_tokens=prompt,
                            response_tokens=tokens,
                            logprobs=logprobs,
                            response=text,
                            stop_reason=str(getattr(sequence, "stop_reason", "")),
                            reward=score_response(
                                text,
                                example.ground_truth,
                                reward_config,
                            ),
                        )
                    )
                    sample_examples.append(example)
            _assign_advantages(samples, group_size)
            training_examples = []
            for index, sample in enumerate(samples):
                if abs(sample.advantage) < 1e-12:
                    continue
                prompt_count = len(sample.prompt_tokens)
                training_examples.append(
                    TokenTrainingExample(
                        group_id=f"q{index // group_size}",
                        episode_id=f"step-{step}-q{index // group_size}",
                        turn_index=index,
                        sequence_ids=tuple(sample.prompt_tokens + sample.response_tokens),
                        old_logprobs=tuple([0.0] * prompt_count + sample.logprobs),
                        loss_mask=tuple([0] * prompt_count + [1] * len(sample.response_tokens)),
                        advantage=sample.advantage,
                        reward=sample.reward.reward,
                        metadata={
                            "sample_id": sample_examples[index].id,
                            "format_reward": sample.reward.format_reward,
                            "correct_reward": sample.reward.correct_reward,
                            "exact_match": sample.reward.exact_match,
                        },
                    )
                )
            update = None
            if training_examples:
                batch_data = TrainingBatch(
                    examples=tuple(training_examples),
                    group_reward_means={},
                    metadata={"recipe": "toolrl"},
                )
                optimizer = PyTRIOOptimizer(
                    training_client,
                    learning_rate=learning_rate,
                    loss_fn="ppo",
                    loss_fn_config=PPO_CONFIG,
                    max_examples=questions_per_batch * group_size,
                    max_sequence_tokens=max_prompt_tokens + max_tokens,
                    sdk=pytrio,
                )
                update = optimizer.update(batch_data).to_dict()
            metrics = _metrics(samples, sample_examples)
            metrics["train/trainable_samples"] = len(training_examples)
            metrics["train/step"] = step + 1
            if update is not None:
                metrics["train/objective_proxy"] = update["objective_proxy"]
            sink.log(metrics, step=step + 1)
            store.append_jsonl(
                "rollouts.jsonl",
                (
                    {
                        "step": step + 1,
                        "sample_id": sample_examples[index].id,
                        "response": sample.response,
                        "reward": to_jsonable(sample.reward),
                        "advantage": sample.advantage,
                    }
                    for index, sample in enumerate(samples)
                ),
            )
            step_summaries.append(
                {
                    "step": step + 1,
                    "metrics": metrics,
                    "update": update,
                }
            )
        saved = training_client.save_weights_for_sampler(
            name=f"{store.run_dir.name}-final"
        ).result()
        checkpoint = getattr(saved, "path", None)
    except Exception as exc:
        sink.finish(state="crashed", error=str(exc))
        raise
    sink.log({"train/checkpoint": checkpoint or ""}, step=max_steps + 1)
    sink.finish()
    summary = {
        "run_dir": str(store.run_dir),
        "checkpoint": checkpoint,
        "steps": step_summaries,
    }
    store.write_json("training/summary.json", summary)
    return summary


def evaluate_toolrl(
    *,
    data_path: Path,
    output_dir: Path,
    base_model: str,
    model_path: str | None,
    limit: int,
    samples_per_example: int,
    temperature: float,
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    try:
        import pytrio
    except ImportError as exc:
        raise RuntimeError("pytrio is required for ToolRL") from exc
    examples = load_examples(data_path)[:limit] if limit > 0 else load_examples(data_path)
    service = pytrio.ServiceClient()
    sampling_client = service.create_sampling_client(
        base_model=base_model,
        model_path=model_path,
    )
    tokenizer = sampling_client.get_tokenizer()
    params = pytrio.SamplingParams(
        max_tokens=max_tokens,
        seed=seed,
        temperature=temperature,
        top_p=1.0,
        stop=stop_sequences(tokenizer),
    )
    store = RunStore.create(output_dir, f"toolrl-eval-{time.strftime('%Y%m%d-%H%M%S')}")
    rows = []
    samples: list[ToolSample] = []
    sample_examples: list[ToolExample] = []
    for example in examples:
        prompt = build_prompt(tokenizer, example.instruction, example.input)
        response = sampling_client.sample(
            prompt=pytrio.ModelInput.from_ints(prompt),
            num_samples=samples_per_example,
            sampling_params=params,
            return_text=True,
        ).result()
        for sequence in response.sequences:
            tokens, logprobs, text = _read_sequence(
                sequence,
                tokenizer,
                think_prefill=False,
            )
            reward = score_response(text, example.ground_truth)
            sample = ToolSample(
                prompt_tokens=prompt,
                response_tokens=tokens,
                logprobs=logprobs,
                response=text,
                stop_reason=str(getattr(sequence, "stop_reason", "")),
                reward=reward,
            )
            samples.append(sample)
            sample_examples.append(example)
            rows.append(
                {
                    "id": example.id,
                    "has_tool_call": example.has_tool_call,
                    "response": text,
                    "reward": to_jsonable(reward),
                }
            )
    metrics = _metrics(samples, sample_examples)
    store.append_jsonl("evaluations.jsonl", rows)
    store.write_json("summary.json", metrics)
    return {"run_dir": str(store.run_dir), "metrics": metrics}
