# Model Architecture Documentation (RBN-06 & RBN-07)

## 1. Why the Original `ModelBrain` LSTM Was Limited
In the historical `scripts/model_brain.py`:
- `resnet50` was sliced with `list(resnet.children())[:-1]`, which **retains `AdaptiveAvgPool2d((1, 1))`**.
- The output `(B, 2048, 1, 1)` was flattened to `(B, 2048)`, projected to `(B, 512)`, and unsqueezed to `(B, 1, 512)`.
- Feeding a sequence of length `1` into a 2-layer `nn.LSTM` prevents any spatial or sequential recurrence across image regions.

## 2. Improved `SpatialResLSTM` Architecture
`SpatialResLSTM` (`src/reslstm_brainnet/models/architectures.py`) removes `AdaptiveAvgPool2d((1, 1))` (`list(resnet.children())[:-2]`) to preserve the `7x7` spatial feature map for `224x224` inputs:

```mermaid
flowchart LR
    X["Input MRI (B, 3, 224, 224)"] --> R["ResNet50 Conv Backbone (B, 2048, 7, 7)"]
    R --> P["1x1 Conv + BN + GELU (B, 256, 7, 7)"]
    P --> F["Row-Major Flatten + PosEmbed (B, 49, 256)"]
    F --> D1["Dropout (p=0.3)"]
    D1 --> L["LSTM / BiLSTM (49 spatial tokens)"]
    L --> M["Mean Sequence Pooling (B, H_out)"]
    M --> H["LayerNorm + Dropout + Linear (B, 4)"]
```

### Spatial Token Ordering & Interpretation
- **Ordering**: The `7x7` feature map is flattened in **row-major order** (`top-left -> top-right -> ... -> bottom-right`), yielding `49` spatial tokens (`seq_len = 49`), each representing a `32x32` pixel receptive-field region of the `224x224` input.
- **Important Clarification**: These `49` tokens represent **2D spatial grid patches of a single 2D MRI slice**, **not** temporal frames or 3D volumetric MRI slices.

## 3. Compared Model Variants
| Model ID | Architecture | Sequence Length | Pretrained | Total Params |
|---|---|---:|---|---:|
| `lightweight_cnn` | 4-block Scratch CNN + GAP + Linear | N/A | No | 389,060 |
| `resnet50_cnn` | ResNet50 + GAP + Dropout + Linear | N/A | Yes (`DEFAULT`) | 23,516,228 |
| `legacy_reslstm` | ResNet50 + GAP + Linear(512) + 2L LSTM | `1` | Yes (`DEFAULT`) | 25,872,964 |
| `spatial_reslstm` | ResNet50 (`7x7`) + Proj(256) + PosEmbed + 1L LSTM | `49` | Yes (`DEFAULT`) | 24,243,268 |
| `spatial_resbilstm` | ResNet50 (`7x7`) + Proj(256) + PosEmbed + 1L BiLSTM | `49` | Yes (`DEFAULT`) | 24,441,412 |
