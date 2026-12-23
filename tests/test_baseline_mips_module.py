import torch
import unittest

from src.baseline_mips_module import BaselineMIPSModule


class TestBaselineMIPSModule(unittest.TestCase):
    def setUp(self):
        self.corpus_size = 100
        self.embedding_dim = 50
        self.num_items = 10
        self.batch_size = 32
        self.query_embedding = torch.randn(self.batch_size, self.embedding_dim)
        self.module = BaselineMIPSModule(self.corpus_size, self.embedding_dim)

    def test_output_shapes(self):
        indices, mips_scores, embeddings = self.module(
            self.query_embedding, self.num_items
        )
        self.assertEqual(indices.shape, torch.Size([self.batch_size, self.num_items]))
        self.assertEqual(
            mips_scores.shape, torch.Size([self.batch_size, self.num_items])
        )
        self.assertEqual(
            embeddings.shape,
            torch.Size([self.batch_size, self.num_items, self.embedding_dim]),
        )

    def test_output_values(self):
        indices, mips_scores, embeddings = self.module(
            self.query_embedding, self.num_items
        )
        self.assertTrue(torch.all(indices >= 0))
        self.assertTrue(torch.all(indices < self.corpus_size))
        self.assertTrue(torch.isfinite(mips_scores).all())
        # Top-k scores must be sorted descending along dim=1.
        self.assertTrue(torch.all(mips_scores[:, :-1] >= mips_scores[:, 1:]))
        self.assertEqual(indices.shape, mips_scores.shape)

    def test_update_corpus_exact_match(self):
        new_corpus = torch.randn(self.corpus_size, self.embedding_dim)
        self.module.update_corpus(new_corpus)
        # Querying with item 7's exact normalized vector must return item 7 first.
        target_id = 7
        q = new_corpus[target_id : target_id + 1]
        # Scale up to dominate dot product even without L2 norm
        self.module.update_corpus(torch.nn.functional.normalize(new_corpus, dim=-1))
        q = torch.nn.functional.normalize(new_corpus[target_id : target_id + 1], dim=-1)
        indices, scores, _ = self.module(q, 1)
        self.assertEqual(int(indices[0, 0].item()), target_id)
        self.assertAlmostEqual(float(scores[0, 0].item()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
