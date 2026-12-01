"""
LangChain RAG — a compact, model-agnostic document Q&A pipeline.

Usage:
    python rag.py                       # interactive Q&A over ./docs
    python rag.py "your question here"  # one-shot question
    python rag.py --llm anthropic:claude-opus-5-5 --embeddings ollama:nomic-embed-text "..."

Models are "provider:model" strings (ollama, openai, anthropic, ...), set with flags or in .env.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS_DIR = Path(__file__).parent / "docs"
DEFAULT_LLM = "ollama:qwen2.5:7b"
DEFAULT_EMBEDDINGS = "ollama:nomic-embed-text"
NO_SAMPLING_PARAMS = {"anthropic"}

SYSTEM_PROMPT = """You are a precise assistant. Answer the question using ONLY the \
context below. If the answer is not in the context, say you don't know — do not \
invent facts.

Context:
{context}"""


def make_chat_model(spec: str) -> BaseChatModel:
    provider = spec.partition(":")[0]
    if provider in NO_SAMPLING_PARAMS:
        return init_chat_model(spec)
    return init_chat_model(spec, temperature=0)


def make_embeddings(spec: str) -> Embeddings:
    return init_embeddings(spec)


def load_documents(docs_dir: Path = DOCS_DIR) -> list[Document]:
    loader = DirectoryLoader(
        str(docs_dir),
        glob="**/*.[tm][xd]*",  # .txt and .md
        loader_cls=TextLoader,
        show_progress=False,
    )
    docs = loader.load()
    if not docs:
        sys.exit(f"No documents found in {docs_dir}. Add .txt or .md files first.")
    return docs


def build_retriever(embeddings: Embeddings, docs_dir: Path = DOCS_DIR):
    docs = load_documents(docs_dir)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 4})


def format_docs(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{Path(d.metadata.get('source', '?')).name}]\n{d.page_content}" for d in docs
    )


def build_chain(retriever, model: BaseChatModel):
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{question}")]
    )
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*", help="Ask once and exit; omit for interactive mode")
    parser.add_argument("--llm", default=os.environ.get("LLM", DEFAULT_LLM))
    parser.add_argument("--embeddings", default=os.environ.get("EMBEDDINGS", DEFAULT_EMBEDDINGS))
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    print(f"Indexing ./docs with {args.embeddings}, answering with {args.llm} ...")
    retriever = build_retriever(make_embeddings(args.embeddings))
    chain = build_chain(retriever, make_chat_model(args.llm))

    if args.question:
        question = " ".join(args.question)
        print(f"\nQ: {question}\nA: {chain.invoke(question)}")
        return

    print("Ready. Ask a question (Ctrl-C or empty line to quit).\n")
    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        print(f"A: {chain.invoke(question)}\n")


if __name__ == "__main__":
    main()
