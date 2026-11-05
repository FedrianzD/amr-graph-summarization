"""Full-development generation output checks."""
from pathlib import Path
import sys
import unittest
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'audits'))
from e024_generate_dev import token_flags, score_texts, validate_ids, output_limit_reached, read_checkpoint


class OutputChecks(unittest.TestCase):
    def test_limit_flags(self):
        self.assertEqual(token_flags(512), {'input_tokens': 512, 'exceeds_512_tokens': False})
        self.assertEqual(token_flags(513), {'input_tokens': 513, 'exceeds_512_tokens': True})

    def test_macro_f1(self):
        result = score_texts([('a b c', 'a b c'), ('d e f', 'x y z')])
        for name in ['rouge1', 'rouge2', 'rougeL']:
            self.assertAlmostEqual(result[name], 0.5)

    def test_ids_require_exact_order(self):
        validate_ids(['1', '2'], ['1', '2'])
        for ids in [['2', '1'], ['1'], ['1', '1']]:
            with self.assertRaises(ValueError):
                validate_ids(ids, ['1', '2'])

    def test_padded_eos_does_not_reach_limit(self):
        self.assertFalse(output_limit_reached([0, 4, 1] + [0] * 509, 1))
        self.assertTrue(output_limit_reached([0] + [4] * 511, 1))

    def test_checkpoint_recovers_only_unterminated_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'checkpoint.jsonl'
            path.write_bytes(b'{"id":"1"}\n{"id":')
            self.assertEqual(read_checkpoint(path), [{'id': '1'}])
            self.assertEqual(path.read_bytes(), b'{"id":"1"}\n')
            path.write_bytes(b'{"id":}\n')
            with self.assertRaises(ValueError):
                read_checkpoint(path)


if __name__ == '__main__':
    unittest.main()
