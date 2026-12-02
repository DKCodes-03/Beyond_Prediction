"""Measure paired SELR output sensitivity to controlled latent interventions."""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from src.ingestion.artifact_store import _atomic_write
from src.llm.answer_decoder import CandidateAnswerDecoder, CandidateScores
from src.training.trainer import SELRAnswerModel, _batch_tensors
from src.utils.seed import set_seed


@torch.inference_mode()
def build_latent_perturbation_report(
    model: SELRAnswerModel,
    batch: Mapping[str, Tensor],
    *,
    qa_ids: Sequence[str],
    candidate_ids: Sequence[Sequence[str]],
    start_token_id: int,
    end_token_id: int,
) -> dict[str, Any]:
    """Perturb post-reasoner states shared by the answer and explanation heads."""
    decoder = model.explanation_decoder
    if model.training or decoder is None or decoder.training:
        raise ValueError("use an evaluation-mode model with an active explanation decoder")
    inputs = _batch_tensors(batch, device=None)
    states, mask = model._reason(inputs)
    batch_size = states.shape[0]
    candidate_mask = inputs["candidate_mask"]
    if len(qa_ids) != batch_size or len(candidate_ids) != batch_size:
        raise ValueError("provide QA IDs and candidate IDs for every batch row")
    if len(set(qa_ids)) != batch_size:
        raise ValueError("QA IDs must be unique")
    if [len(ids) for ids in candidate_ids] != candidate_mask.sum(dim=1).tolist():
        raise ValueError("candidate IDs must align with each row's valid candidate slots")
    if decoder.pad_token_id in (start_token_id, end_token_id):
        raise ValueError("start and end tokens must differ from padding")

    # Only the decoder's standard threshold/fallback rule is used here.
    with torch.random.fork_rng(devices=[]):
        answer_decoder = CandidateAnswerDecoder(model.encoder_dim)
    start_ids = torch.full(
        (batch_size, 1), start_token_id, dtype=torch.long, device=states.device,
    )

    def readouts(memory: Tensor) -> list[dict[str, Any]]:
        logits = model.answer_head(
            memory, mask, inputs["candidate_embeddings"], candidate_mask,
        )
        generated = decoder.generate(memory, mask, start_token_id, end_token_id)
        first_token_scores = decoder(memory, mask, start_ids)[:, 0]
        rows = []
        for index, (qa_id, ids) in enumerate(zip(qa_ids, candidate_ids, strict=True)):
            answer = answer_decoder.decode(
                CandidateScores(tuple(ids), logits[index, candidate_mask[index]]),
                qa_id=qa_id, model_variant="selr",
            )
            token_ids = generated[index, 1:].tolist()
            if end_token_id in token_ids:
                token_ids = token_ids[:token_ids.index(end_token_id) + 1]
            rows.append({
                "qa_id": qa_id,
                "answer_ids": answer["predicted_answer_ids"],
                "answer_scores": answer["answer_scores"],
                "explanation_token_ids": token_ids,
                "first_explanation_token_logits": first_token_scores[index].tolist(),
            })
        return rows

    original = readouts(states)
    first_zeroed = states.clone()
    first_zeroed[:, 0] = 0
    conditions = {}
    for name, changed_states in (
        ("identity_control", states.clone()),
        ("zero_first_valid_state", first_zeroed),
        ("negate_valid_states", torch.where(mask.unsqueeze(-1), -states, states)),
    ):
        changes = readouts(changed_states)
        paired = []
        for before, after in zip(original, changes, strict=True):
            paired.append({
                **after,
                "answer_set_changed": set(before["answer_ids"]) != set(after["answer_ids"]),
                "max_answer_probability_change": max(
                    abs(left["score"] - right["score"])
                    for left, right in zip(before["answer_scores"], after["answer_scores"], strict=True)
                ),
                "explanation_sequence_changed": (
                    before["explanation_token_ids"] != after["explanation_token_ids"]
                ),
                "max_first_explanation_token_logit_change": max(
                    abs(left - right)
                    for left, right in zip(
                        before["first_explanation_token_logits"],
                        after["first_explanation_token_logits"],
                        strict=True,
                    )
                ),
            })
        conditions[name] = {
            "answer_set_changes": sum(row["answer_set_changed"] for row in paired),
            "explanation_sequence_changes": sum(
                row["explanation_sequence_changed"] for row in paired
            ),
            "max_answer_probability_change": max(
                row["max_answer_probability_change"] for row in paired
            ),
            "max_first_explanation_token_logit_change": max(
                row["max_first_explanation_token_logit_change"] for row in paired
            ),
            "max_valid_latent_change": float((changed_states - states).abs()[mask].max().item()),
            "per_example": paired,
        }
    return {
        "schema_version": 1,
        "report": "task102_latent_perturbation",
        "intervention_site": "post_reasoner_states_before_both_heads",
        "model": model.model_metadata(),
        "device": str(states.device),
        "torch_version": str(torch.__version__),
        "start_token_id": start_token_id,
        "end_token_id": end_token_id,
        "example_count": batch_size,
        "baseline": original,
        "conditions": conditions,
    }


def run_fixture(seed: int) -> dict[str, Any]:
    """Run the seeded, untrained SELR diagnostic on a fixed synthetic CPU batch."""
    set_seed(seed, deterministic=True, num_threads=1)
    model = SELRAnswerModel(encoder_dim=4, latent_dim=3, max_steps=2)
    model.enable_explanation_decoder(vocab_size=8, max_decode_steps=3, pad_token_id=0)
    model.eval()
    generator = torch.Generator().manual_seed(102)
    batch = {
        "encoder_memory": torch.randn((2, 3, 4), generator=generator),
        "encoder_memory_mask": torch.tensor([[True, True, True], [True, True, False]]),
        "candidate_embeddings": torch.randn((2, 3, 4), generator=generator),
        "candidate_mask": torch.tensor([[True, True, True], [True, True, False]]),
        "answer_targets": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    }
    report = build_latent_perturbation_report(
        model, batch, qa_ids=("fixture-1", "fixture-2"),
        candidate_ids=(("a", "b", "c"), ("d", "e")), start_token_id=1, end_token_id=2,
    )
    report["fixture"] = {
        "model_weights": "seeded_initialization",
        "model_seed": seed,
        "input_seed": 102,
        "threads": 1,
        "deterministic": True,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Task 102 CPU diagnostic.")
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_fixture(args.seed)
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
