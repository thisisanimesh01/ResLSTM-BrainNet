import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

class ModelBrain(nn.Module):
    def __init__(self, lstm_hidden_size=256, lstm_num_layers=2, num_classes=4):
        super(ModelBrain, self).__init__()

        # Load pretrained ResNet50 and remove last fc layer
        resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])  # output: (batch, 2048, 1, 1)

        # Linear layer to reduce 2048 features to 512
        self.fc_reduce = nn.Linear(2048, 512)

        # LSTM expects input size = 512
        self.lstm = nn.LSTM(input_size=512, hidden_size=lstm_hidden_size,
                            num_layers=lstm_num_layers, batch_first=True)

        # Final classifier
        self.classifier = nn.Linear(lstm_hidden_size, num_classes)

    def forward(self, x):
        batch_size = x.size(0)

        # Extract features with ResNet (shape: batch_size, 2048, 1, 1)
        features = self.feature_extractor(x)

        # Flatten features (batch_size, 2048)
        features = features.view(batch_size, -1)

        # Reduce dimensionality to 512
        features = self.fc_reduce(features)  # (batch_size, 512)

        # LSTM expects 3D input: (batch_size, seq_len, input_size)
        # If you have no sequence dimension, add one with seq_len=1
        features = features.unsqueeze(1)  # (batch_size, 1, 512)

        # Pass through LSTM
        lstm_out, (hn, cn) = self.lstm(features)  # lstm_out: (batch_size, 1, hidden_size)

        # Use the output of the last time step
        out = lstm_out[:, -1, :]  # (batch_size, hidden_size)

        # Classifier
        out = self.classifier(out)  # (batch_size, num_classes)

        return out
