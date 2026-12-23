import torch
import unittest

import numpy as np
import random

from src.user_history_encoder import UserHistoryEncoder


class TestUserHistoryEncoder(unittest.TestCase):
    def setUp(self):
        # Set the random seed for PyTorch
        torch.manual_seed(42)

        # Set the random seed for Numpy
        np.random.seed(42)

        # Set the random seed for Python's built-in random module
        random.seed(42)

    def test_forward(self):
        item_id_embedding_dim = 64
        history_len = 128
        num_attention_heads = 4
        num_attention_layers = 12

        batch_size = 32
        user_history = torch.randn(batch_size, history_len, item_id_embedding_dim)

        model = UserHistoryEncoder(
            item_id_embedding_dim=item_id_embedding_dim,
            history_len=history_len,
            num_attention_heads=num_attention_heads,
            num_attention_layers=num_attention_layers,
            use_positional_encoding=True,
        )

        output = model(user_history)

        # Check output shape
        expected_output_shape = (
            batch_size,
            model.get_output_dim() // item_id_embedding_dim,
            item_id_embedding_dim,
        )
        self.assertEqual(output.shape, expected_output_shape)

    def test_mean_pooling_and_padding_mask(self):
        encoder = UserHistoryEncoder(
            item_id_embedding_dim=4,
            history_len=4,
            num_attention_heads=2,
            num_attention_layers=1,
            use_positional_encoding=True,
        )
        # Row 0: 2 valid tokens + 2 pads; Row 1: ALL padded (must not produce NaNs!)
        x = torch.tensor(
            [
                [[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0], [99.0, 99.0, 99.0, 99.0], [99.0, 99.0, 99.0, 99.0]],
                [[5.0, 5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0], [5.0, 5.0, 5.0, 5.0]],
            ],
            dtype=torch.float32,
        )
        pad_mask = torch.tensor(
            [[False, False, True, True], [True, True, True, True]], dtype=torch.bool
        )
        out = encoder(x, key_padding_mask=pad_mask)
        self.assertTrue(torch.isfinite(out).all())
        # Masked mean pooling ignores the 99.0 pad tokens and equals [2, 3, 4, 5].
        expected_mean = torch.tensor([2.0, 3.0, 4.0, 5.0])
        self.assertTrue(torch.allclose(out[0, 1], expected_mean, atol=1e-5))
        # All-padded row mean pooling equals zeros.
        self.assertTrue(torch.allclose(out[1, 1], torch.zeros(4), atol=1e-5))

    def test_sinusoidal_pe_shared_frequency_pair(self):
        pe = UserHistoryEncoder.positional_encoding(seq_len=5, d_model=8)
        # sin^2 + cos^2 == 1 for every shared (even, odd) dimension pair.
        sq_sum = pe[:, 0::2] ** 2 + pe[:, 1::2] ** 2
        self.assertTrue(torch.allclose(sq_sum, torch.ones_like(sq_sum), atol=1e-6))

    def test_short_seq_and_di_one(self):
        encoder = UserHistoryEncoder(
            item_id_embedding_dim=1,
            history_len=8,
            num_attention_heads=1,
            num_attention_layers=1,
            use_positional_encoding=True,
        )
        x = torch.randn(3, 5, 1)  # shorter than history_len=8, DI=1
        out = encoder(x)
        self.assertEqual(out.shape, (3, 2, 1))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
