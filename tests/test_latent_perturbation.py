import pytest
import torch

from src.evaluation.latent_perturbation import build_latent_perturbation_report
from src.training.trainer import SELRAnswerModel


def test_paired_latent_interventions_report_both_heads_and_preserve_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(53)
        model = SELRAnswerModel(encoder_dim=4, latent_dim=3, max_steps=2)
        model.enable_explanation_decoder(vocab_size=8, max_decode_steps=3, pad_token_id=0)
        model.eval()
    generator = torch.Generator().manual_seed(102)
    batch = {
        "encoder_memory": torch.randn((1, 3, 4), generator=generator),
        "encoder_memory_mask": torch.tensor([[True, True, True]]),
        "candidate_embeddings": torch.randn((1, 3, 4), generator=generator),
        "candidate_mask": torch.tensor([[True, False, True]]),
        "answer_targets": torch.tensor([[1.0, 0.0, 0.0]]),
    }
    inputs_before = {key: tensor.clone() for key, tensor in batch.items()}
    weights_before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    report = build_latent_perturbation_report(
        model, batch, qa_ids=("q",), candidate_ids=(("a", "c"),),
        start_token_id=1, end_token_id=2,
    )

    identity = report["conditions"]["identity_control"]
    assert identity["answer_set_changes"] == identity["explanation_sequence_changes"] == 0
    assert identity["max_answer_probability_change"] == 0
    assert identity["max_first_explanation_token_logit_change"] == 0
    for name in ("zero_first_valid_state", "negate_valid_states"):
        result = report["conditions"][name]
        assert result["max_valid_latent_change"] > 0
        assert result["max_answer_probability_change"] > 0
        assert result["max_first_explanation_token_logit_change"] > 0
        row, = result["per_example"]
        assert [score["answer_id"] for score in row["answer_scores"]] == ["a", "c"]
        assert len(row["explanation_token_ids"]) <= 3
    for key, tensor in batch.items():
        torch.testing.assert_close(tensor, inputs_before[key], rtol=0, atol=0)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, weights_before[key], rtol=0, atol=0)


def test_requires_eval_mode_and_explanation_decoder():
    model = SELRAnswerModel(encoder_dim=4, latent_dim=3, max_steps=2).eval()
    with pytest.raises(ValueError, match="active explanation decoder"):
        build_latent_perturbation_report(
            model, {}, qa_ids=(), candidate_ids=(), start_token_id=1, end_token_id=2,
        )
