"""Train (or evaluate) the solubility model and save everything Flask needs."""

import argparse

import deepchem as dc
import numpy as np
import torch
import truststore

from model_utils import MODEL_FOLDER, create_model, has_saved_model, save_metadata


def train_or_restore_model(epochs, force_training):
    """Train a model, or restore the checkpoint when one already exists."""
    truststore.inject_into_ssl()
    np.random.seed(0)
    torch.manual_seed(0)

    print("Loading and preparing the ESOL dataset...")
    _, datasets, transformers = dc.molnet.load_delaney(
        featurizer="ECFP",
        splitter="scaffold",
    )
    train_dataset, _, test_dataset = datasets
    model = create_model()

    if has_saved_model() and not force_training:
        print("Restoring the existing model checkpoint...")
        model.restore()
    else:
        print(f"Training the model for {epochs} epochs...")
        model.fit(train_dataset, nb_epoch=epochs)
        model.save_checkpoint()
        print(f"Saved the trained model in {MODEL_FOLDER}")

    metrics = [
        dc.metrics.Metric(dc.metrics.rms_score, name="RMSE"),
        dc.metrics.Metric(dc.metrics.mae_score, name="MAE"),
        dc.metrics.Metric(dc.metrics.r2_score, name="R2"),
    ]
    print("Evaluating the model...")
    train_scores = model.evaluate(train_dataset, metrics, transformers)
    test_scores = model.evaluate(test_dataset, metrics, transformers)

    target_transformer = next(
        transformer
        for transformer in transformers
        if getattr(transformer, "transform_y", False)
    )
    metadata = {
        "target_mean": float(target_transformer.y_means[0]),
        "target_standard_deviation": float(target_transformer.y_stds[0]),
        "training_molecules": int(len(train_dataset)),
        "test_molecules": int(len(test_dataset)),
        "epochs": int(epochs),
        "test_metrics": {
            name: float(value) for name, value in test_scores.items()
        },
        "training_metrics": {
            name: float(value) for name, value in train_scores.items()
        },
    }
    save_metadata(metadata)

    print("\nTest-set performance")
    print(f"  RMSE: {test_scores['RMSE']:.3f}")
    print(f"  MAE:  {test_scores['MAE']:.3f}")
    print(f"  R2:   {test_scores['R2']:.3f}")
    print("Saved model metadata.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="number of training epochs (default: 30)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="train a new model even when a checkpoint already exists",
    )
    arguments = parser.parse_args()
    train_or_restore_model(arguments.epochs, arguments.force)
