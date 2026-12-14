"""Build a TINY, randomly initialised BERT + a WordPiece tokenizer trained on our own texts.

PURPOSE: offline smoke-testing of the training/prediction code (CI, laptops without internet).
It learns surprisingly well on the synthetic sample because that text is so repetitive,
but it is NOT a substitute for a pre-trained model such as JobBERT on real job postings.

Usage:  python scripts/make_tiny_base_model.py --out models/tiny-bert-base
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import BertWordPieceTokenizer
from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast

from jmi.config import PROCESSED_DIR


def main(out: Path) -> None:
    texts = [json.loads(l)["text"] for f in ("ner_train.jsonl", "ner_dev.jsonl")
             for l in (PROCESSED_DIR / f).read_text(encoding="utf-8").splitlines() if l.strip()]
    out.mkdir(parents=True, exist_ok=True)
    wp = BertWordPieceTokenizer(lowercase=False)
    wp.train_from_iterator(texts, vocab_size=3000, min_frequency=2)
    tok = PreTrainedTokenizerFast(tokenizer_object=wp._tokenizer, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    tok.save_pretrained(str(out))
    cfg = BertConfig(vocab_size=len(tok), hidden_size=128, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=256, max_position_embeddings=512, num_labels=3)
    BertForTokenClassification(cfg).save_pretrained(str(out))
    print(f"Tiny base model written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("models/tiny-bert-base"))
    main(ap.parse_args().out)
