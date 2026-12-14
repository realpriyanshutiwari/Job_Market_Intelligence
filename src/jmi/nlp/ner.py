"""Phase 4 — Neural skill extraction as token classification (BIO tagging).

    "Experience with Apache Spark and dbt"
     O          O    B-SKILL I-SKILL O  B-SKILL

Key implementation points:
* Character spans -> token labels via the fast tokenizer's offset mapping (works for any subword scheme).
* Long texts are split into overlapping windows (max_length / stride) so nothing is silently truncated.
* Predictions from overlapping windows are merged back into character spans.

Train:   python -m jmi.nlp.ner train --base jjzha/jobbert-base-cased --out models/ner-jobbert
Predict: used by jmi.nlp.extract_jobs and jmi.nlp.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from jmi.config import MODELS_DIR, NER_BASE_MODEL, PROCESSED_DIR
from jmi.skills.dictionary import Span

LABELS = ["O", "B-SKILL", "I-SKILL"]
L2I = {l: i for i, l in enumerate(LABELS)}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _continues_word(text: str, s: int, prev_end: int) -> bool:
    """A sub-token continues the previous word if it touches it AND starts with a word character.
    Punctuation ("ML." / "SQL,") is treated as its own word so it never leaks into a skill span."""
    return s == prev_end and s < len(text) and (text[s].isalnum() or text[s] in "+#")


def encode_with_labels(tokenizer, text: str, spans: list[dict], max_length: int, stride: int) -> list[dict]:
    enc = tokenizer(text, truncation=True, max_length=max_length, stride=stride,
                    return_overflowing_tokens=True, return_offsets_mapping=True)
    windows = []
    for w in range(len(enc["input_ids"])):
        offsets = enc["offset_mapping"][w]
        labels = []
        prev_end = -1
        for (s, e) in offsets:
            if s == e:
                labels.append(-100)
                prev_end = -1
                continue
            if _continues_word(text, s, prev_end):
                labels.append(-100)
                prev_end = e
                continue
            prev_end = e
            lab = "O"
            for sp in spans:
                if s >= sp["start"] and e <= sp["end"]:
                    lab = "B-SKILL" if s == sp["start"] else "I-SKILL"
                    break
                if s < sp["end"] and e > sp["start"]:
                    lab = "B-SKILL" if s <= sp["start"] else "I-SKILL"
                    break
            labels.append(L2I[lab])
        windows.append({"input_ids": enc["input_ids"][w], "attention_mask": enc["attention_mask"][w],
                        "labels": labels})
    return windows


class NERDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length=256, stride=64):
        self.items = [w for r in records for w in encode_with_labels(tokenizer, r["text"], r["spans"], max_length, stride)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def train(base: str, out: Path, epochs: float, lr: float, batch: int, max_length: int, limit: int | None) -> dict:
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    tr = read_jsonl(PROCESSED_DIR / "ner_train.jsonl")[:limit]
    dv = read_jsonl(PROCESSED_DIR / "ner_dev.jsonl")[: (limit // 5 if limit else None)]
    ds_tr, ds_dv = NERDataset(tr, tok, max_length), NERDataset(dv, tok, max_length)
    total_steps = int(np.ceil(len(ds_tr) / batch) * epochs)
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch, weight_decay=0.01,
        warmup_steps=max(1, total_steps // 10), eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", save_total_limit=1, logging_steps=50, report_to=[], seed=42,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_dv,
                      data_collator=DataCollatorForTokenClassification(tok))
    trainer.train()
    metrics = trainer.evaluate()
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    (out / "training_info.json").write_text(json.dumps(
        {"base_model": base, "train_docs": len(tr), "dev_docs": len(dv), "train_windows": len(ds_tr),
         "epochs": epochs, "lr": lr, "max_length": max_length, "dev_metrics": metrics}, indent=2))
    return metrics


class NERExtractor:
    """Loads a fine-tuned model and returns character-level skill spans."""

    def __init__(self, model_dir: Path, max_length: int = 256, stride: int = 64, device: str | None = None):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_length, self.stride = max_length, stride
        self.name = Path(model_dir).name

    @torch.no_grad()
    def extract(self, text: str, normalizer=None) -> list[Span]:
        enc = self.tok(text, truncation=True, max_length=self.max_length, stride=self.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding=True,
                       return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping", None)
        logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits
        probs = torch.softmax(logits, -1).cpu().numpy()
        found: dict[tuple[int, int], float] = {}
        for w in range(probs.shape[0]):
            cur: list | None = None
            prev_end = -1
            for t, (s, e) in enumerate(offsets[w]):
                # Sub-word token word ka part ho to usko parent word ke saath hi span mein rakhte hain.
                if s == e:
                    prev_end = -1
                    continue
                if _continues_word(text, s, prev_end):
                    prev_end = e
                    if cur is not None and cur[1] == s:
                        cur[1] = e
                    continue
                prev_end = e
                lab = int(probs[w, t].argmax())
                p = float(probs[w, t, lab])
                if lab == L2I["B-SKILL"] or (lab == L2I["I-SKILL"] and cur is None):
                    if cur:
                        found[(cur[0], cur[1])] = max(found.get((cur[0], cur[1]), 0), float(np.mean(cur[2])))
                    cur = [s, e, [p]]
                elif lab == L2I["I-SKILL"] and cur is not None:
                    cur[1] = e
                    cur[2].append(p)
                else:
                    if cur:
                        found[(cur[0], cur[1])] = max(found.get((cur[0], cur[1]), 0), float(np.mean(cur[2])))
                    cur = None
            if cur:
                found[(cur[0], cur[1])] = max(found.get((cur[0], cur[1]), 0), float(np.mean(cur[2])))
        keys = sorted(found, key=lambda k: -(k[1] - k[0]))
        kept: list[tuple[int, int]] = []
        for k in keys:
            if all(k[1] <= o[0] or k[0] >= o[1] for o in kept):
                kept.append(k)
        spans = []
        for s, e in sorted(kept):
            surface = text[s:e]
            skill = normalizer.normalize(surface) if normalizer else None
            spans.append(Span(s, e, surface, skill, round(found[(s, e)], 4)))
        return spans


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--base", default=NER_BASE_MODEL)
    t.add_argument("--out", type=Path, default=MODELS_DIR / "ner-skill")
    t.add_argument("--epochs", type=float, default=3)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--max-length", type=int, default=256)
    t.add_argument("--limit", type=int, default=None, help="use only N training docs (quick experiments)")
    a = ap.parse_args()
    if a.cmd == "train":
        print(train(a.base, a.out, a.epochs, a.lr, a.batch, a.max_length, a.limit))


if __name__ == "__main__":
    main()
