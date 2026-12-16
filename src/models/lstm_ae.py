"""Physics-informed LSTM Sequence-to-Sequence Autoencoder."""

import torch
import torch.nn as nn


class LSTMSeq2SeqAutoencoder(nn.Module):
    """Sequence-to-sequence LSTM autoencoder for multivariate ICS time series."""

    def __init__(
        self,
        input_size: int = 41,
        hidden_size: int = 64,
        latent_size: int = 32,
        window_size: int = 60,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.encoder_lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.enc_to_latent = nn.Linear(hidden_size, latent_size)
        self.latent_to_dec = nn.Linear(latent_size, hidden_size)
        self.decoder_lstm = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.encoder_lstm(x)
        latent = torch.relu(self.enc_to_latent(h_n[-1]))
        dec_init = torch.relu(self.latent_to_dec(latent)).unsqueeze(1)
        dec_input = dec_init.repeat(1, self.window_size, 1)
        dec_out, _ = self.decoder_lstm(dec_input)
        return self.output_layer(dec_out)
