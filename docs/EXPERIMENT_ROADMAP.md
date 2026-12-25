# Experiment Roadmap

| Exp ID | Model | Backbone Init | Training Mode | Sequence Modeling | Status | Test Acc | Test Macro F1 |
|---|---|---|---|---|---|---:|---:|
| EXP-00 | Legacy `ModelBrain` (`models/model_brain.pth`) | Historical | Pre-existing | `seq_len=1` LSTM | EVALUATED (LEAKED) | 98.70% | 0.9860 |
| EXP-01 | Majority-Class Baseline | N/A | Analytical | None | COMPLETED | 26.36% | 0.1043 |
| EXP-02 | `LightweightCNN` | Random | 8 epochs (`lr=1e-3`) | None | COMPLETED | 85.66% | 0.8548 |
| EXP-03 | `ResNet50Classifier` | ImageNet | 2 frozen + 3 fine-tune | GAP + Linear | COMPLETED | **97.58%** | **0.9753** |
| EXP-04 | `LegacyModelBrain` | ImageNet | 2 frozen + 3 fine-tune | `seq_len=1` LSTM | COMPLETED | 97.07% | 0.9699 |
| EXP-05 | `SpatialResLSTM` | ImageNet | 2 frozen + 3 fine-tune | `seq_len=49` LSTM | COMPLETED | 97.07% | 0.9698 |
| EXP-06 | `SpatialResBiLSTM` | ImageNet | 2 frozen + 3 fine-tune | `seq_len=49` BiLSTM | COMPLETED | 96.57% | 0.9645 |
