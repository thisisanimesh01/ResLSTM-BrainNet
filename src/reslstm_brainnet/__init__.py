"""ResLSTM-BrainNet: Reproducible Brain MRI Classification Research Package."""

__version__ = "0.2.0"

CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}
