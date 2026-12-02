from src.evaluation.expanded_oracle_comparison import (
    build_task81_expanded_configurations,
)


def test_task81_freezes_all_requested_latent_step_variants():
    model_config = {
        "variant": "baseline",
        "selr": {"enabled": False, "latent_dim": 64, "max_steps": 3},
    }

    configurations = build_task81_expanded_configurations(model_config)

    assert [
        (item["configuration_id"], item["max_steps"])
        for item in configurations
    ] == [
        ("matched_non_selr_baseline", None),
        ("matched_selr", 3),
        ("selr_latent_steps_1", 1),
        ("selr_latent_steps_2", 2),
        ("selr_latent_steps_4", 4),
        ("selr_bottleneck_disabled", 3),
    ]
