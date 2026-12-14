from jmi.nlp.embeddings import chunk_words, default_prefixes


def test_short_text_is_one_chunk():
    assert chunk_words("Python and SQL") == ["Python and SQL"]


def test_long_text_chunks_overlap_and_cover_everything():
    words = [f"w{i}" for i in range(400)]
    chunks = chunk_words(" ".join(words), size=150, overlap=30)
    assert all(len(c.split()) <= 150 for c in chunks)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]
    assert set(" ".join(chunks).split()) == set(words)


def test_prefixes_follow_model_family():
    assert default_prefixes("intfloat/e5-base-v2") == ("query: ", "passage: ")
    assert default_prefixes("BAAI/bge-small-en-v1.5")[0].startswith("Represent this sentence")
    assert default_prefixes("sentence-transformers/all-MiniLM-L6-v2") == ("", "")


def test_every_free_model_gets_its_documented_prefix():
    from jmi.nlp.compare_embeddings import FREE_MODELS
    pref = {m: default_prefixes(m) for m in FREE_MODELS}
    assert pref["intfloat/e5-small-v2"] == ("query: ", "passage: ")
    assert pref["BAAI/bge-small-en-v1.5"][0] != "" and pref["BAAI/bge-small-en-v1.5"][1] == ""
    for m in ("sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-mpnet-base-v2", "thenlper/gte-small"):
        assert pref[m] == ("", "")


def test_embeddinggemma_prompts():
    assert default_prefixes("google/embeddinggemma-300m") == ("task: search result | query: ", "title: none | text: ")


def test_comparison_order_and_default_unchanged(monkeypatch):
    from jmi.config import EMBEDDING_MODEL
    from jmi.nlp.compare_embeddings import COMPARE_MODELS, FREE_MODELS, gemini_ready
    assert COMPARE_MODELS[0] == "sentence-transformers/all-MiniLM-L6-v2"
    assert COMPARE_MODELS.index("gemini-embedding-2") == 3
    assert "gemini-embedding-2" not in FREE_MODELS
    import os
    if "EMBEDDING_MODEL" not in os.environ:
        assert EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert gemini_ready()[0] is False
