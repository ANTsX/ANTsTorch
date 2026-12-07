import pytest
import torch
import torch.nn as nn
from antstorch.lamnr_flows.scripts.train_lamnr_glow_2d import LAMNrGlow2DTrainer
from antstorch.lamnr_flows.scripts.train_lamnr_glow_3d import LAMNrGlow3DTrainer

# 1. Mock minimal pour le modèle et le loader
class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)
    def forward(self, x): return self.conv(x)
    def forward_and_log_det(self, x): return x, torch.zeros(x.shape[0])

@pytest.fixture
def dummy_args():
    class Args:
        def __init__(self):
            self.num_views = 2
            self.H, self.W = 32, 32
            self.D = 32 # Pour le 3D
            self.device = "cpu"
    return Args()

# 2. Test unitaire pour le Trainer 2D
def test_glow_trainer_2d(dummy_args):
    # Instanciation à vide, puis injection
    trainer = LAMNrGlow2DTrainer() 
    trainer.args = dummy_args
    trainer.models = [DummyModel(), DummyModel()]

    # Mock d'un batch simple
    batch = [torch.randn(1, 1, 32, 32), torch.randn(1, 1, 32, 32)]
    
    # Test d'extraction de vue
    from antstorch.lamnr_flows.core.train_lamnr_glow_base import _extract_views_from_batch
    views = _extract_views_from_batch(batch, num_views=2)

    assert len(views) == 2
    assert views[0].shape == (1, 1, 32, 32)
    
    print("Test 2D: Extraction réussie.")


def test_glow_trainer_2d_infers_channels_after_splitting_packed_views(
    dummy_args, monkeypatch
):
    """Packed NIfTI views are not input channels of each Glow model."""
    from antstorch.lamnr_flows.scripts import train_lamnr_glow_2d as trainer_module

    packed_batch = torch.randn(4, 2, 32, 32)
    loader = [packed_batch]
    monkeypatch.setattr(
        trainer_module,
        "build_loaders_from_globs",
        lambda **kwargs: (loader, loader, object()),
    )

    dummy_args.view = [["view0"], ["view1"]]
    dummy_args.train_samples = 4
    dummy_args.val_samples = 4
    dummy_args.batch = 4
    dummy_args.num_workers = 0
    dummy_args.slice_idx = 0
    dummy_args.val_frac = 0.1
    dummy_args.subject_limit = 0
    dummy_args.aug_schedules = None
    dummy_args.disable_aug_anneal = False
    dummy_args.seed = 0

    trainer = LAMNrGlow2DTrainer()
    trainer.is_ddp = False
    trainer.rank = 0
    trainer.world_size = 1
    trainer.build_loaders(dummy_args)

    assert trainer.input_shape == (1, 32, 32)
    assert dummy_args.C == 1

# 3. Test unitaire pour le Trainer 3D
def test_glow_trainer_3d(dummy_args):
    # Instanciation à vide, puis injection
    trainer = LAMNrGlow3DTrainer() 
    trainer.args = dummy_args
    trainer.models = [DummyModel(), DummyModel()]  

    # Mock d'un batch simple
    batch = [torch.randn(1, 1, 32, 32, 32), torch.randn(1, 1, 32, 32, 32)]
    
    # Test d'extraction de vue
    from antstorch.lamnr_flows.core.train_lamnr_glow_base import _extract_views_from_batch
    views = _extract_views_from_batch(batch, num_views=2)

    assert len(views) == 2
    assert views[0].shape == (1, 1, 32, 32, 32)

    print("Test 3D: Initialisation réussie.")


def test_split_seed_cli_and_forwarding_across_glow_and_temporal(tmp_path, monkeypatch):
    from antstorch.lamnr_flows.scripts import train_lamnr_glow_2d as g2
    from antstorch.lamnr_flows.scripts import train_lamnr_glow_3d as g3
    from antstorch.lamnr_flows.scripts import train_lamnr_flows_hybrid_temporal as ht

    # CLI defaults and explicit overrides across 2D, 3D, and temporal trainers
    a2_def = g2._build_args(["--view", "a", "--view", "b", "--seed", "3"])
    a2_set = g2._build_args(["--view", "a", "--view", "b", "--seed", "3", "--split-seed", "0"])
    assert a2_def.split_seed is None and a2_set.split_seed == 0

    a3_def = g3._build_args(["--view", "a", "--view", "b", "--seed", "3"])
    a3_set = g3._build_args(["--view", "a", "--view", "b", "--seed", "3", "--split-seed", "0"])
    assert a3_def.split_seed is None and a3_set.split_seed == 0

    at_def = ht._build_args(["--manifest", "m.csv", "--config", "c.json", "--seed", "3"])
    at_set = ht._build_args(["--manifest", "m.csv", "--config", "c.json", "--seed", "3", "--split-seed", "0"])
    assert at_def.split_seed is None and at_set.split_seed == 0

    # Verify build_loaders forwards split_seed on 2D and 3D trainers
    seen = {}
    packed_2d = [torch.randn(2, 2, 8, 8)]
    packed_3d = [torch.randn(2, 2, 8, 8, 8)]

    def fake_2d(**kwargs):
        seen["2d"] = (kwargs["seed"], kwargs["split_seed"])
        return packed_2d, packed_2d, object()

    def fake_3d(**kwargs):
        seen["3d"] = (kwargs["seed"], kwargs["split_seed"])
        return packed_3d, packed_3d, object()

    monkeypatch.setattr(g2, "build_loaders_from_globs", fake_2d)
    monkeypatch.setattr(g3, "build_loaders_from_globs_3d", fake_3d)

    t2 = LAMNrGlow2DTrainer()
    t2.is_ddp, t2.rank, t2.world_size = False, 0, 1
    a2_set.num_views = 2
    t2.build_loaders(a2_set)

    t3 = LAMNrGlow3DTrainer()
    t3.is_ddp, t3.rank, t3.world_size = False, 0, 1
    a3_set.num_views = 2
    t3.build_loaders(a3_set)

    assert seen["2d"] == (3, 0)
    assert seen["3d"] == (3, 0)

    # Verify build_channel_loaders honours split_seed independently of seed
    from antstorch.lamnr_flows.core.image_channel_loaders import build_channel_loaders
    from tests.lamnr_flows.core.test_glow_image_channels import cohort

    views, _, _, _ = cohort(tmp_path)
    tr0, val0, _ = build_channel_loaders(
        views, (8, 8), train_samples=2, val_samples=2, batch=1, num_workers=0,
        val_frac=0.4, subject_limit=None, channels_per_view=1, slice_idx=5,
        do_aug=False, seed=0,
    )
    tr1_fixed, val1_fixed, _ = build_channel_loaders(
        views, (8, 8), train_samples=2, val_samples=2, batch=1, num_workers=0,
        val_frac=0.4, subject_limit=None, channels_per_view=1, slice_idx=5,
        do_aug=False, seed=1, split_seed=0,
    )
    assert tr1_fixed.dataset.used_subject_ids == tr0.dataset.used_subject_ids
    assert val1_fixed.dataset.used_subject_ids == val0.dataset.used_subject_ids

