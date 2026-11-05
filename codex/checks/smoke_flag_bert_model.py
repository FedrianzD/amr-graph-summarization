"""Exercise the downloaded BERT on canonical-style tokens and a >512-token sentence."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, BertModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/liputan6"))
import build_flag_bert_features as features


def main():
    model = BertModel.from_pretrained(features.MODEL_DIR, local_files_only=True,
                                      add_pooling_layer=False, attn_implementation="eager").to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(features.MODEL_DIR, local_files_only=True,
                                              use_fast=True, fix_mistral_regex=False)
    sentences = [["Budi", "membeli", "mobil", "."], ["mobil"] * 600]
    vectors, windows = features.encode_words(sentences, tokenizer, model, "cuda", 2, 64)
    assert [v.shape for v in vectors] == [(4, 768), (600, 768)]
    assert all(np.isfinite(v).all() and np.all(np.linalg.norm(v, axis=1) > 0) for v in vectors)
    assert windows > 2
    # The same word in different contexts should have different contextual features.
    assert not np.allclose(vectors[0][2], vectors[1][0])
    result = {"passed": True, "model_id": features.MODEL_ID,
              "shapes": [list(v.shape) for v in vectors], "sentence_windows": windows,
              "device": torch.cuda.get_device_name(0)}
    folder = ROOT / "artifacts/flag_bert_model_smoke"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
