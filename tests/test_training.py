"""End-to-end smoke tests for GANTrainer, checkpointing, FID, and model export."""

from __future__ import annotations

from pathlib import Path

from pixelpersona.config import ExperimentConfig, ModelConfig, TrainingConfig
from pixelpersona.inference.engine import FaceSynthesizer
from pixelpersona.training.dataset import SyntheticFaceDataset, create_dataloader
from pixelpersona.training.trainer import GANTrainer


def test_trainer_end_to_end_smoke_and_export(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        name="smoke_v2",
        model=ModelConfig(
            image_size=64,
            latent_dim=32,
            base_channels=16,
            max_channels=64,
            attributes=["Smiling", "Eyeglasses", "Male"],
            use_attention=True,
            attention_resolution=32,
        ),
        training=TrainingConfig(
            epochs=2,
            batch_size=4,
            num_workers=0,
            use_amp=False,
            use_diff_augment=True,
            use_ema=True,
            eval_fid_interval=2,
            fid_num_samples=8,
            sample_interval=1,
            checkpoint_interval=1,
            output_dir=str(tmp_path / "run"),
        ),
    )

    dataset = SyntheticFaceDataset(num_samples=8, image_size=64, num_attributes=3, seed=7)
    loader = create_dataloader(dataset, batch_size=4, num_workers=0)

    trainer = GANTrainer(cfg, device="cpu", allow_fid_download=False)
    history = trainer.fit(loader, epochs=2, show_progress=False)

    assert len(history.records) == 2
    assert history.records[-1].fid is not None
    assert (tmp_path / "run" / "training_history.json").is_file()
    assert (tmp_path / "run" / "samples" / "epoch_0002.png").is_file()

    # Verify resume works cleanly
    ckpt_file = tmp_path / "run" / "checkpoints" / "checkpoint_epoch_0002.pt"
    assert ckpt_file.is_file()
    resumed = GANTrainer(cfg, device="cpu", allow_fid_download=False)
    resumed.load_checkpoint(ckpt_file)
    assert resumed.start_epoch == 3

    # Verify exported inference checkpoint loads seamlessly in FaceSynthesizer
    exported = trainer.export_inference_model(tmp_path / "pixelpersona_v2_test.pt")
    engine = FaceSynthesizer.from_checkpoint(exported, device="cpu")
    assert engine.supports_attributes
    result = engine.generate_single(
        seed=42,
        attr_values={"Smiling": 1.0, "Eyeglasses": -1.0, "Male": 1.0},
        upscale=2,
    )
    assert result.images[0].size == (128, 128)
