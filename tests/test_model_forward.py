import torch

from models.pytorch_suicide.config import ExperimentConfig, PreprocessingMode
from models.pytorch_suicide.data import build_datasets, build_dataloaders
from models.pytorch_suicide.model import build_model


def test_model_forward_shapes() -> None:
    config = ExperimentConfig()
    config.data.preprocessing_mode = PreprocessingMode.HYBRID
    config.data.batch_size = 64
    config.data.num_workers = 0

    train_dataset, val_dataset, sample_weights, in_features = build_datasets(config, fit_preprocessor=True)
    train_loader, _ = build_dataloaders(train_dataset, val_dataset, sample_weights, config)

    model = build_model(config.model, in_features)
    batch_features, batch_targets = next(iter(train_loader))

    outputs = model(batch_features)
    assert outputs.shape == batch_targets.shape
    loss = torch.nn.functional.binary_cross_entropy_with_logits(outputs, batch_targets)
    loss.backward()
