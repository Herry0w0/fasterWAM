#!/usr/bin/env python
"""Unit tests for Galbot One G1 parcel_gapping Faster-WAM patches."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("transformers", reason="fastwam requires transformers")
pytest.importorskip("diffusers", reason="fastwam requires diffusers")

from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.configs.parser import (
    _config_path_args,
    _config_yaml_overrides,
    extract_path_fields_from_config,
    get_yaml_overrides,
)
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies import FastWAMConfig, make_pre_post_processors
from lerobot.policies.fastwam.modeling_fastwam import FastWAMPolicy
from lerobot.policies.fastwam.wan import ActionDiT, FastWAM, LiteKVFusion, MoT, WanVideoDiT
from lerobot.policies.fastwam.wan.components import _resolve_local_or_hub_subfolder, load_pretrained_wan_vae
from lerobot.transforms import BatchedImageTransforms
from lerobot.utils.constants import ACTION, OBS_STATE

REPO_ROOT = Path(__file__).resolve().parents[3]
GALBOT_YAML = REPO_ROOT / "configs/parcel_gapping/fasterwam_parcel_gapping_rel48_3cam.yaml"


def test_local_vae_path_resolution_without_hub(tmp_path, monkeypatch):
    # Case 1: local repo directory containing a `vae/` subfolder
    repo_dir = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    (repo_dir / "vae").mkdir(parents=True)
    path_arg, rev_arg, subfolder_arg = _resolve_local_or_hub_subfolder(str(repo_dir), "vae")
    assert path_arg == str(repo_dir.resolve())
    assert rev_arg is None
    assert subfolder_arg == "vae"

    # Case 2: local directory already pointing directly at the vae folder
    direct_dir = tmp_path / "vae_only"
    direct_dir.mkdir()
    (direct_dir / "config.json").write_text("{}")
    path_arg, rev_arg, subfolder_arg = _resolve_local_or_hub_subfolder(str(direct_dir), "vae")
    assert path_arg == str(direct_dir.resolve())
    assert rev_arg is None
    assert subfolder_arg is None

    # Case 3: load_pretrained_wan_vae passes resolved local paths cleanly to diffusers
    captured = {}

    class DummyVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                z_dim=48,
                latents_mean=[0.0] * 48,
                latents_std=[1.0] * 48,
            )

    def fake_from_pretrained(pretrained_model_name_or_path, **kwargs):
        captured["path"] = pretrained_model_name_or_path
        captured["kwargs"] = kwargs
        return DummyVAE()

    import diffusers

    monkeypatch.setattr(diffusers.AutoencoderKLWan, "from_pretrained", staticmethod(fake_from_pretrained))
    load_pretrained_wan_vae(model_id=str(repo_dir), subfolder="vae", torch_dtype=torch.bfloat16, device="cpu")
    assert captured["path"] == str(repo_dir.resolve())
    assert captured["kwargs"]["subfolder"] == "vae"

    captured.clear()
    load_pretrained_wan_vae(model_id=str(direct_dir), subfolder="vae", torch_dtype=torch.bfloat16, device="cpu")
    assert captured["path"] == str(direct_dir.resolve())
    assert "subfolder" not in captured["kwargs"]


def test_cross_embodiment_override_and_action_conditioned_validation(tmp_path):
    # Save a 7-DoF / 2-cam base config (like lerobot/fastwam_base)
    base_cfg = FastWAMConfig(
        action_dim=7,
        proprio_dim=8,
        image_size=(224, 448),
        action_horizon=32,
        num_video_frames=33,
        action_video_freq_ratio=4,
        base_model_id=None,
    )
    base_cfg.save_pretrained(tmp_path)

    # Override to Galbot 16-DoF / 3-cam 224x672 / 48-action / action_conditioned=True
    galbot_cfg = PreTrainedConfig.from_pretrained(
        tmp_path,
        cli_overrides=[
            "--action_dim=16",
            "--proprio_dim=16",
            "--image_size=[224, 672]",
            "--action_horizon=48",
            "--num_video_frames=49",
            "--action_video_freq_ratio=4",
            "--n_action_steps=16",
            "--video_action_conditioned=true",
            "--action_expert_layers=1",
            "--lite_kv_fusion=true",
            "--retracted_1d_rope=true",
            "--world_model_only_conditioning=true",
            "--proprio_dropout_prob=0.75",
        ],
    )
    assert isinstance(galbot_cfg, FastWAMConfig)
    assert galbot_cfg.action_dim == 16
    assert galbot_cfg.proprio_dim == 16
    assert galbot_cfg.image_size == (224, 672)
    assert galbot_cfg.model_video_frames == 13
    assert galbot_cfg.video_dit_config["action_dim"] == 16
    assert galbot_cfg.action_dit_config["action_dim"] == 16
    assert galbot_cfg.video_dit_config["action_conditioned"] is True
    assert galbot_cfg.output_features[ACTION].shape == (16,)
    assert galbot_cfg.input_features[OBS_STATE].shape == (16,)

    # Invalid action_horizon (50 is not divisible by 12 transitions or 3 latent groups) must fail
    with pytest.raises(ValueError, match="divisible"):
        FastWAMConfig(
            action_dim=16,
            proprio_dim=16,
            image_size=(224, 672),
            action_horizon=50,
            num_video_frames=49,
            action_video_freq_ratio=4,
            video_action_conditioned=True,
            base_model_id=None,
        )

    cfg_valid = FastWAMConfig(
        action_dim=4,
        proprio_dim=4,
        image_size=(16, 16),
        action_horizon=8,
        n_action_steps=4,
        num_video_frames=9,
        action_video_freq_ratio=1,
        video_action_conditioned=True,
        base_model_id=None,
    )
    assert cfg_valid.video_dit_config["action_conditioned"] is True


def test_multi_camera_image_is_pad_aggregation(monkeypatch):
    class CaptureCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = nn.Linear(2, 2)
            self.last_sample = None

        def encode_prompt(self, prompts):
            return torch.zeros(len(prompts), 3, 8), torch.ones(len(prompts), 3, dtype=torch.bool)

        def training_loss(self, sample, reduction="mean"):
            self.last_sample = sample
            return sample[ACTION].sum() * 0.0, {"loss_action": 0.0}

    cfg = FastWAMConfig(
        action_dim=4,
        proprio_dim=4,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(8, 24),
        input_features={
            "observation.images.head_right": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
            "observation.images.left_arm": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
            "observation.images.right_arm": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 8, 8)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(4,))},
        base_model_id=None,
    )
    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CaptureCore())
    policy = FastWAMPolicy(cfg)

    B, T = 2, 5
    pad_head = torch.tensor([[False, False, False, False, True], [False, False, False, False, False]])
    pad_left = torch.tensor([[False, False, False, False, False], [False, False, False, True, True]])
    pad_right = torch.tensor([[False, False, False, False, False], [False, False, False, False, False]])

    batch = {
        "observation.images.head_right": torch.zeros(B, T, 3, 8, 8),
        "observation.images.left_arm": torch.zeros(B, T, 3, 8, 8),
        "observation.images.right_arm": torch.zeros(B, T, 3, 8, 8),
        "observation.images.head_right_is_pad": pad_head,
        "observation.images.left_arm_is_pad": pad_left,
        "observation.images.right_arm_is_pad": pad_right,
        OBS_STATE: torch.zeros(B, 4),
        ACTION: torch.zeros(B, 4, 4),
        "action_is_pad": torch.zeros(B, 4, dtype=torch.bool),
        "task": ["gapping", "gapping"],
    }
    policy.forward(batch)
    assert "image_is_pad" in policy.model.last_sample
    expected = pad_head | pad_left | pad_right
    torch.testing.assert_close(policy.model.last_sample["image_is_pad"], expected)


def test_external_relative_anchor_and_proprio_masking(monkeypatch):
    # 1. Verify RelativeActionsProcessorStep keeps left/right gripper (indices 7, 15) absolute
    #    and makes joints 0..6 and 8..14 relative even when pass_proprio_to_backbone=False.
    names = [
        "left_arm_joint1", "left_arm_joint2", "left_arm_joint3", "left_arm_joint4",
        "left_arm_joint5", "left_arm_joint6", "left_arm_joint7", "left_arm_gripper",
        "right_arm_joint1", "right_arm_joint2", "right_arm_joint3", "right_arm_joint4",
        "right_arm_joint5", "right_arm_joint6", "right_arm_joint7", "right_arm_gripper",
    ]
    galbot_cfg = FastWAMConfig(
        action_dim=16,
        proprio_dim=16,
        action_horizon=48,
        n_action_steps=16,
        num_video_frames=49,
        action_video_freq_ratio=4,
        image_size=(224, 672),
        use_relative_actions=True,
        relative_exclude_joints=["gripper"],
        pass_proprio_to_backbone=False,
        proprio_dropout_prob=0.75,
        device="cpu",
        base_model_id=None,
    )
    galbot_cfg.action_feature_names = names
    dataset_stats = {
        OBS_STATE: {"mean": torch.zeros(16), "std": torch.ones(16)},
        ACTION: {"mean": torch.zeros(16), "std": torch.ones(16)},
    }
    preprocessor, _postprocessor = make_pre_post_processors(
        galbot_cfg,
        dataset_stats=dataset_stats,
    )
    state = torch.arange(1, 17, dtype=torch.float32)
    action = state.unsqueeze(0).repeat(48, 1) + 0.5
    batch_in = {
        "observation.images.image": torch.zeros(1, 3, 224, 672),
        OBS_STATE: state.unsqueeze(0),
        ACTION: action.unsqueeze(0),
    }
    proc = preprocessor(batch_in)
    rel_act = proc[ACTION][0, 0]
    # Non-gripper joints should be +0.5; grippers (7, 15) should stay absolute (state + 0.5)
    for i in range(16):
        if i in (7, 15):
            assert torch.isclose(rel_act[i], state[i] + 0.5)
        else:
            assert torch.isclose(rel_act[i], torch.tensor(0.5))

    # 2. Verify pass_proprio_to_backbone=False omits sample["proprio"]
    class CaptureCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = nn.Linear(2, 2)
            self.last_sample = None

        def encode_prompt(self, prompts):
            return torch.zeros(len(prompts), 2, 8), torch.ones(len(prompts), 2, dtype=torch.bool)

        def training_loss(self, sample, reduction="mean"):
            self.last_sample = sample
            return sample[ACTION].sum() * 0.0, {}

    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CaptureCore())
    policy = FastWAMPolicy(galbot_cfg)
    policy.forward(
        {
            "observation.images.image": torch.zeros(1, 13, 3, 224, 672),
            OBS_STATE: state.unsqueeze(0),
            ACTION: action.unsqueeze(0),
            "task": ["gap"],
        }
    )
    assert "proprio" not in policy.model.last_sample

    # 3. Verify proprio_dropout_prob=1.0 zeros proprio token & mask in train mode, keeps grad flow (FSDP2-safe)
    expert_kwargs = {
        "hidden_dim": 8,
        "action_dim": 4,
        "ffn_dim": 16,
        "text_dim": 8,
        "freq_dim": 8,
        "eps": 1.0e-6,
        "num_heads": 2,
        "attn_head_dim": 4,
        "num_layers": 1,
        "fp32_attention": False,
    }
    video_expert = ActionDiT(**expert_kwargs)
    action_expert = ActionDiT(**expert_kwargs)
    mot = MoT(mixtures={"video": video_expert, "action": action_expert}, mot_checkpoint_mixed_attn=False)
    core = FastWAM(
        video_expert=video_expert,
        action_expert=action_expert,
        mot=mot,
        vae=nn.Identity(),
        text_dim=8,
        proprio_dim=4,
        proprio_dropout_prob=1.0,
    )
    ctx = torch.randn(3, 5, 8)
    mask = torch.ones(3, 5, dtype=torch.bool)
    proprio = torch.randn(3, 4)

    core.train()
    out_ctx, out_mask = core._append_proprio_to_context(ctx, mask, proprio)
    assert out_ctx.shape == (3, 6, 8)
    assert torch.all(out_ctx[:, -1, :] == 0.0)
    assert torch.all(~out_mask[:, -1])
    # Ensure proprio_encoder stays connected to autograd graph (FSDP2-safe)
    out_ctx.sum().backward()
    assert core.proprio_encoder.weight.grad is not None

    core.eval()
    out_ctx_eval, out_mask_eval = core._append_proprio_to_context(ctx, mask, proprio)
    assert torch.all(out_mask_eval[:, -1])
    assert out_ctx_eval[:, -1, :].abs().sum() > 0

    # 4. Verify continuous Gaussian noise injection on proprio (train-only, eval clean, negative rejected)
    with pytest.raises(ValueError, match="proprio_noise_std"):
        FastWAMConfig(proprio_noise_std=-0.1, base_model_id=None)

    core_noisy = FastWAM(
        video_expert=video_expert,
        action_expert=action_expert,
        mot=mot,
        vae=nn.Identity(),
        text_dim=8,
        proprio_dim=4,
        proprio_dropout_prob=0.0,
        proprio_noise_std=0.5,
    )
    core_noisy.train()
    noisy_ctx_1, noisy_mask_1 = core_noisy._append_proprio_to_context(ctx, mask, proprio)
    noisy_ctx_2, noisy_mask_2 = core_noisy._append_proprio_to_context(ctx, mask, proprio)
    assert torch.all(noisy_mask_1[:, -1]) and torch.all(noisy_mask_2[:, -1])
    assert not torch.allclose(noisy_ctx_1[:, -1, :], noisy_ctx_2[:, -1, :])
    noisy_ctx_1.sum().backward()
    assert core_noisy.proprio_encoder.weight.grad is not None

    core_noisy.eval()
    eval_ctx_1, eval_mask_1 = core_noisy._append_proprio_to_context(ctx, mask, proprio)
    eval_ctx_2, eval_mask_2 = core_noisy._append_proprio_to_context(ctx, mask, proprio)
    assert torch.all(eval_mask_1[:, -1]) and torch.all(eval_mask_2[:, -1])
    torch.testing.assert_close(eval_ctx_1[:, -1, :], eval_ctx_2[:, -1, :])


def test_video_action_conditioned_train_and_infer_parity():
    """Tiny FastWAM with video_action_conditioned=True runs both training_loss and infer_action cleanly."""
    torch.manual_seed(0)

    class TinyWanVAE(nn.Module):
        temporal_downsample_factor = 4

        def encode(self, video, **kwargs):
            if isinstance(video, list):
                video = torch.stack(video, dim=0)
            # video: (B, 3, T, H, W) -> latent (B, 4, (T-1)//4 + 1, H//8, W//8)
            B, _, T, H, W = video.shape
            f = (T - 1) // 4 + 1
            return torch.zeros(B, 4, f, H // 8, W // 8, device=video.device, dtype=video.dtype)

    video_expert = WanVideoDiT(
        patch_size=(1, 2, 2),
        in_dim=4,
        out_dim=4,
        hidden_dim=16,
        action_dim=6,
        ffn_dim=32,
        text_dim=8,
        freq_dim=8,
        eps=1.0e-6,
        num_heads=2,
        attn_head_dim=8,
        num_layers=2,
        fp32_attention=False,
        seperated_timestep=True,
        video_attention_mask_mode="first_frame_causal",
        action_conditioned=True,
    )
    action_expert = ActionDiT(
        hidden_dim=16,
        action_dim=6,
        ffn_dim=32,
        text_dim=8,
        freq_dim=8,
        eps=1.0e-6,
        num_heads=2,
        attn_head_dim=8,
        num_layers=1,
        fp32_attention=False,
        use_text_cross_attention=False,
    )
    mot = MoT(
        mixtures={"video": video_expert, "action": action_expert},
        mot_checkpoint_mixed_attn=False,
        lite_kv_fusion=LiteKVFusion(num_video_layers=2, num_action_layers=1, num_heads=2),
        retracted_1d_rope=True,
    )
    core = FastWAM(
        video_expert=video_expert,
        action_expert=action_expert,
        mot=mot,
        vae=TinyWanVAE(),
        text_dim=8,
        proprio_dim=6,
        proprio_dropout_prob=0.5,
        world_model_only_conditioning=True,
    )

    # 13 video frames -> f=4 latent frames -> 3 latent groups -> 48 actions (16 actions/group)
    sample = {
        "video": torch.randn(2, 3, 13, 16, 16),
        "action": torch.randn(2, 48, 6),
        "context": torch.randn(2, 4, 8),
        "context_mask": torch.ones(2, 4, dtype=torch.bool),
        "proprio": torch.randn(2, 1, 6),
        "image_is_pad": torch.zeros(2, 13, dtype=torch.bool),
        "action_is_pad": torch.zeros(2, 48, dtype=torch.bool),
    }
    loss, metrics = core.training_loss(sample)
    assert torch.isfinite(loss)
    assert "loss_video" in metrics and "loss_action" in metrics

    core.eval()
    with torch.no_grad():
        pred = core.infer_action(
            prompt=None,
            input_image=torch.randn(1, 3, 16, 16),
            action_horizon=48,
            context=torch.randn(1, 4, 8),
            context_mask=torch.ones(1, 4, dtype=torch.bool),
            proprio=torch.randn(1, 6),
            num_inference_steps=2,
        )
    assert pred["action"].shape == (48, 6)
    assert torch.isfinite(pred["action"]).all()


def test_galbot_yaml_photometric_transforms_and_config_parsing(tmp_path):
    assert GALBOT_YAML.exists(), f"Missing YAML config: {GALBOT_YAML}"
    _config_path_args.clear()
    _config_yaml_overrides.clear()
    cleaned_path = None
    try:
        cleaned_path = extract_path_fields_from_config(str(GALBOT_YAML), ["policy", "reward_model"])
        policy_overrides = get_yaml_overrides("policy")
        cfg = TrainPipelineConfig.from_pretrained(cleaned_path, cli_args=[])
    finally:
        _config_path_args.clear()
        _config_yaml_overrides.clear()
        if cleaned_path and cleaned_path != str(GALBOT_YAML) and os.path.exists(cleaned_path):
            os.remove(cleaned_path)

    # Verify dataset & pipeline settings
    assert cfg.dataset.eval_split == 0.0
    assert cfg.env_eval_freq == 0
    assert cfg.eval_steps == 0
    assert cfg.dataset.image_transforms.enable is True
    assert cfg.dataset.image_transforms.backend == "gpu"
    assert cfg.dataset.image_transforms.max_num_transforms == 2
    assert cfg.dataset.image_transforms.random_order is False

    # Critical check: affine and contrast MUST NOT be active in BatchedImageTransforms
    bt = BatchedImageTransforms(cfg.dataset.image_transforms)
    active_tfs = set(bt.transforms.keys())
    assert active_tfs == {"brightness", "saturation", "hue", "sharpness"}, (
        f"Unexpected active image_transforms: {active_tfs}"
    )

    # Verify temporal consistency: identical frames across T=13 remain identical after augmentation
    frame = torch.rand(1, 1, 3, 32, 32)
    clip = frame.repeat(1, 13, 1, 1, 1)
    aug = bt(clip, generator=torch.Generator().manual_seed(42))
    assert aug.shape == clip.shape
    for t in range(1, 13):
        torch.testing.assert_close(aug[:, t], aug[:, 0])

    # Verify YAML policy overrides apply cleanly on top of a 7-DoF base checkpoint config
    base_cfg = FastWAMConfig(base_model_id=None)
    base_cfg.save_pretrained(tmp_path)
    galbot_policy = PreTrainedConfig.from_pretrained(tmp_path, cli_overrides=policy_overrides)
    assert isinstance(galbot_policy, FastWAMConfig)
    assert galbot_policy.action_dim == 16
    assert galbot_policy.proprio_dim == 16
    assert galbot_policy.image_size == (224, 672)
    assert galbot_policy.action_horizon == 48
    assert galbot_policy.num_video_frames == 49
    assert galbot_policy.use_relative_actions is True
    assert galbot_policy.proprio_noise_std == 0.2
    assert galbot_policy.proprio_dropout_prob == 0.25
    assert galbot_policy.freeze_video_expert is False
    assert galbot_policy.loss == {"lambda_video": 1.0, "lambda_action": 1.0}
    assert galbot_policy.video_dit_config["action_conditioned"] is True
    assert galbot_policy.action_expert_layers == 1
    assert galbot_policy.lite_kv_fusion is True
    assert galbot_policy.retracted_1d_rope is True
    assert galbot_policy.world_model_only_conditioning is True


def test_training_prompt_cache_avoids_redundant_umt5_calls(monkeypatch):
    class CountingCore(nn.Module):
        def __init__(self):
            super().__init__()
            self.dit = nn.Linear(2, 2)
            self.calls: list[list[str]] = []

        def encode_prompt(self, prompts):
            prompts = [prompts] if isinstance(prompts, str) else list(prompts)
            self.calls.append(prompts)
            n = len(prompts)
            return torch.randn(n, 4, 8), torch.ones(n, 4, dtype=torch.bool)

        def training_loss(self, sample, reduction="mean"):
            return sample[ACTION].sum() * 0.0, {}

    cfg = FastWAMConfig(
        action_dim=4,
        proprio_dim=4,
        action_horizon=4,
        n_action_steps=2,
        num_video_frames=5,
        action_video_freq_ratio=1,
        image_size=(8, 8),
        device="cpu",
        base_model_id=None,
    )
    monkeypatch.setattr(FastWAMPolicy, "_build_core_model", lambda self, config: CountingCore())
    policy = FastWAMPolicy(cfg)

    batch = {
        "observation.images.image": torch.zeros(2, 5, 3, 8, 8),
        OBS_STATE: torch.zeros(2, 4),
        ACTION: torch.zeros(2, 4, 4),
        "task": ["gap parcels", "gap parcels"],
    }
    policy.forward(batch)
    policy.forward(batch)
    # Only 1 unique prompt encoded across 2 calls x batch_size 2
    assert len(policy.model.calls) == 1
    assert len(policy.model.calls[0]) == 1

    # New task string triggers exactly 1 additional call for the unseen string only
    batch_mixed = {**batch, "task": ["gap parcels", "other task"]}
    policy.forward(batch_mixed)
    assert len(policy.model.calls) == 2
    assert len(policy.model.calls[1]) == 1
