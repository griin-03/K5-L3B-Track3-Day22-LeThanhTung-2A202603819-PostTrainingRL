"""Build default GRPO and DAPO trainer configuration."""


def _common_fields() -> dict:
    return {
        "beta": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": True,
        "importance_sampling_level": "token",
        "learning_rate": 2e-05,
        "logging_steps": 1,
        "max_completion_length": 128,
        "max_steps": 60,
        "num_generations": 8,
        "num_iterations": 2,
        "optim": "adamw_torch",
        "per_device_train_batch_size": 8,
        "remove_unused_columns": False,
        "report_to": "none",
        "scale_rewards": "group",
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 1.0,
        "use_vllm": False,
    }


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81."""
    if name not in ("grpo", "dapo"):
        raise ValueError(f"profile name must be 'grpo' or 'dapo', got {name!r}")
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError("out_dir must be a non-empty str")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative int")

    cfg = _common_fields()
    cfg["output_dir"] = out_dir
    cfg["seed"] = seed
    cfg["fp16"] = False
    cfg["bf16"] = False

    if name == "grpo":
        cfg["loss_type"] = "grpo"
        cfg["epsilon"] = 0.2
        cfg["epsilon_high"] = 0.2
        cfg["mask_truncated_completions"] = False
    else:
        cfg["loss_type"] = "dapo"
        cfg["epsilon"] = 0.2
        cfg["epsilon_high"] = 0.28
        cfg["mask_truncated_completions"] = True
    return cfg


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81."""
    if name not in ("grpo", "dapo"):
        raise ValueError(f"profile name must be 'grpo' or 'dapo', got {name!r}")
    if name == "grpo":
        names = ["correctness_reward", "format_reward"]
    else:
        names = ["correctness_reward", "format_reward", "overlong_penalty"]
    return (names, [1.0] * len(names))
