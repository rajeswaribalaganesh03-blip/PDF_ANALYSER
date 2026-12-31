from pathlib import Path
from typing import Iterable, List, Tuple

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHROMA_DIR, CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, SUPPORTED_EXTENSIONS


class UnsupportedFileError(ValueError):
    """Raised when a file extension is outside .pdf and .txt."""


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def load_documents(file_paths: Iterable[Path]) -> Tuple[List[Document], List[str]]:
    loaded_docs: List[Document] = []
    errors: List[str] = []

    for raw_path in file_paths:
        path = Path(raw_path)
        ext = path.suffix.lower()

        if not path.exists():
            errors.append(f"File not found: {path}")
            continue

        if ext not in SUPPORTED_EXTENSIONS:
            msg = f"Unsupported file type '{ext}' for '{path.name}'. Only .pdf and .txt are supported."
            errors.append(msg)
            continue

        try:
            if ext == ".txt":
                docs = TextLoader(str(path), encoding="utf-8").load()
            else:
                docs = PyPDFLoader(str(path)).load()

            if not docs:
                errors.append(f"No readable content extracted from '{path.name}'.")
                continue

            for idx, doc in enumerate(docs):
                doc.metadata["source"] = path.name
                doc.metadata["page"] = doc.metadata.get("page", idx + 1)
            loaded_docs.extend(docs)
        except Exception as exc:
            errors.append(f"Failed to load '{path.name}': {exc}")

    if not loaded_docs and errors:
        raise UnsupportedFileError(" | ".join(errors))

    return loaded_docs, errors


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def build_vector_store(
    chunks: List[Document],
    backend: str = "chroma",
    persist_dir: Path = CHROMA_DIR,
):
    embeddings = get_embeddings()
    backend = backend.lower()

    if backend == "chroma":
        persist_dir.mkdir(parents=True, exist_ok=True)
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="campus_rag",
            persist_directory=str(persist_dir),
        )
    if backend == "faiss":
        return FAISS.from_documents(documents=chunks, embedding=embeddings)

    raise ValueError(f"Unsupported vector store backend '{backend}'. Use 'chroma' or 'faiss'.")
