from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

import rag


def test_format_docs_labels_each_chunk_with_its_file():
    docs = [Document("RRF fuses rankings.", metadata={"source": "/x/notes/rrf.md"})]
    assert rag.format_docs(docs) == "[rrf.md]\nRRF fuses rankings."


def test_pipeline_runs_end_to_end_with_fake_models(tmp_path):
    (tmp_path / "rag.md").write_text("RAG retrieves relevant chunks and passes them to the model as context.")
    (tmp_path / "faiss.txt").write_text("FAISS stores vectors for fast similarity search.")
    retriever = rag.build_retriever(DeterministicFakeEmbedding(size=32), docs_dir=tmp_path)
    assert len(retriever.invoke("What does FAISS do?")) == 2

    chain = rag.build_chain(retriever, FakeListChatModel(responses=["It stores vectors. [faiss.txt]"]))
    assert chain.invoke("What does FAISS do?") == "It stores vectors. [faiss.txt]"


def test_model_specs(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    ollama = rag.make_chat_model("ollama:qwen2.5:7b")
    assert (type(ollama).__name__, ollama.model, ollama.temperature) == ("ChatOllama", "qwen2.5:7b", 0)
    claude = rag.make_chat_model("anthropic:claude-opus-5-5")
    assert (type(claude).__name__, claude.model, claude.temperature) == ("ChatAnthropic", "claude-opus-5-5", None)
    assert type(rag.make_embeddings("ollama:nomic-embed-text")).__name__ == "OllamaEmbeddings"
