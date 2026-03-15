from __future__ import annotations

import torch

from incident_forecasting.models.tcn import TCNClassifier
from incident_forecasting.models.transformer import TransformerClassifier
from incident_forecasting.models.lstm import LSTMClassifier


def test_tcn_classifier_output_shape() -> None:
    model = TCNClassifier(input_channels=4, channels=[8, 8], kernel_size=3, dropout=0.1)
    batch = torch.randn(5, 4, 12)
    logits = model(batch)
    assert logits.shape == (5,)


def test_transformer_classifier_output_shape() -> None:
    model = TransformerClassifier(
        input_channels=4,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.1,
        pooling="last",
    )
    batch = torch.randn(5, 4, 12)
    logits = model(batch)
    assert logits.shape == (5,)


def test_lstm_classifier_output_shape() -> None:
    model = LSTMClassifier(
        input_channels=4,
        hidden_size=8,
        num_layers=2,
        dropout=0.1,
        bidirectional=False,
    )
    batch = torch.randn(5, 4, 12)
    logits = model(batch)
    assert logits.shape == (5,)
