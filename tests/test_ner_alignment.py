"""The span -> token label alignment is the most bug-prone part of NER. Test it without any download,
using a tiny whitespace/punctuation tokenizer built in memory."""
import pytest

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

from jmi.nlp.ner import LABELS, encode_with_labels  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    words = ["[UNK]", "[PAD]", "Experience", "with", "Apache", "Spark", "and", "SQL", ".", "Py", "Torch"]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation()])
    return PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]", pad_token="[PAD]")


def labels_for(tok, text, spans):
    w = encode_with_labels(tok, text, spans, max_length=64, stride=8)[0]
    return [(tok.convert_ids_to_tokens(i), LABELS[l] if l >= 0 else "-") for i, l in zip(w["input_ids"], w["labels"])]


def test_multiword_span_gets_B_then_I(tok):
    text = "Experience with Apache Spark and SQL."
    spans = [{"start": 16, "end": 28}, {"start": 33, "end": 36}]
    got = labels_for(tok, text, spans)
    assert got == [("Experience", "O"), ("with", "O"), ("Apache", "B-SKILL"), ("Spark", "I-SKILL"),
                   ("and", "O"), ("SQL", "B-SKILL"), (".", "O")]


def test_punctuation_is_not_part_of_span(tok):
    got = labels_for(tok, "SQL.", [{"start": 0, "end": 3}])
    assert got == [("SQL", "B-SKILL"), (".", "O")]
