# import torch
# import torch.nn as nn


# class StressCNNLSTM(nn.Module):
#     """
#     CNN-LSTM hybrid model for stress detection
#     """

#     def __init__(self, input_channels=6, num_classes=4, hidden_size=64, lstm_layers=1):
#         super(StressCNNLSTM, self).__init__()

#         self.dropout = nn.Dropout(0.5)

#         # CNN Feature Extractor
#         self.cnn = nn.Sequential(

#             nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.MaxPool1d(2),

#             nn.Conv1d(32, 64, kernel_size=5, padding=2),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.MaxPool1d(2),

#             nn.Conv1d(64, 96, kernel_size=5, padding=2),
#             nn.BatchNorm1d(96),
#             nn.ReLU(),
#             nn.MaxPool1d(2)
#         )

#         # LSTM
#         self.lstm = nn.LSTM(
#             input_size=96,
#             hidden_size=hidden_size,
#             num_layers=lstm_layers,
#             batch_first=True,
#             bidirectional=True
#         )

#         # Classifier
#         self.classifier = nn.Sequential(
#             nn.Linear(hidden_size * 2, 64),
#             nn.ReLU(),
#             nn.Dropout(0.3),
#             nn.Linear(64, num_classes)
#         )

#     def forward(self, x):

#         # CNN
#         features = self.cnn(x)

#         # Dropout after CNN
#         features = self.dropout(features)

#         # Prepare for LSTM
#         features = features.transpose(1, 2)

#         # LSTM
#         out, _ = self.lstm(features)

#         # Last timestep
#         last_out = out[:, -1, :]

#         logits = self.classifier(last_out)

#         return logits


# if __name__ == "__main__":

#     model = StressCNNLSTM(input_channels=6, num_classes=4)

#     dummy_input = torch.randn(2, 6, 3840)

#     output = model(dummy_input)

#     print("Model output shape:", output.shape)
















import torch
import torch.nn as nn


class StressCNNLSTM(nn.Module):
    """
    CNN-LSTM hybrid model for stress detection
    """

    def __init__(self, input_channels=6, num_classes=2, hidden_size=64, lstm_layers=2):
        super(StressCNNLSTM, self).__init__()

        self.dropout = nn.Dropout(0.4)        # was 0.5 — stronger regularization

        # CNN Feature Extractor
        self.cnn = nn.Sequential(

            nn.Conv1d(input_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )

        # LSTM — 2 layers enables internal dropout between layers
        self.lstm = nn.LSTM(
            input_size=96,
            hidden_size=hidden_size,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3            # active because lstm_layers=2
        )

        # Classifier
        self.classifier = nn.Sequential(
        nn.Linear(hidden_size * 2, 64),
        nn.ReLU(),
        nn.Dropout(0.3),                  # was 0.5 — too aggressive
        nn.Linear(64, num_classes)
    )

    def forward(self, x):

        # CNN
        features = self.cnn(x)

        # Dropout after CNN
        features = self.dropout(features)

        # Prepare for LSTM: (batch, channels, time) → (batch, time, channels)
        features = features.transpose(1, 2)

        # LSTM
        out, _ = self.lstm(features)

        # Last timestep + dropout before classifier
        last_out = self.dropout(out[:, -1, :])

        logits = self.classifier(last_out)

        return logits


if __name__ == "__main__":

    model = StressCNNLSTM(input_channels=6, num_classes=2)

    dummy_input = torch.randn(2, 6, 3840)

    output = model(dummy_input)

    print("Model output shape:", output.shape)