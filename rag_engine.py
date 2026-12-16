import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from pypdf import PdfReader

from financial_calc import anonymize_text, normalize_tr

TR_STOPWORDS = {
    "ve", "veya", "ile", "icin", "gibi", "daha", "cok", "bir", "bu", "su", "o",
    "de", "da", "ki", "mi", "mu", "ne", "ya", "ise", "olarak", "kadar", "gore",
    "olan", "olanlar", "tarafindan", "her", "tum", "butun", "ancak", "fakat",
    "ama", "lakin", "hem", "ayrica", "uzere", "sonra", "once", "icinde", "ilgili",
    "ait", "edilen", "edilmistir", "edilir", "bulunan", "bulunmaktadir", "var",
    "yok", "tl", "try", "bin", "milyon", "toplam", "tarihi", "itibariyla",
}


def _tokenize_tr(text: str) -> List[str]:
    """Normalize edilmis metinden Turkce kok/kelime tokenlari uretir."""
    norm = normalize_tr(text)
    raw_tokens = re.findall(r"[a-z0-9]+", norm)
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in TR_STOPWORDS:
            continue
        tokens.append(tok)
        # Hafif Turkce ek toleransi icin 5+ karakterli kelimelerin ilk 5 karakterlik koku eklenir
        if len(tok) >= 6 and not tok.isdigit():
            tokens.append(tok[:5])
    return tokens


def _chunk_text(text: str, chunk_size: int = 1100, overlap: int = 200) -> List[str]:
    """Metni ~1100 karakterlik, 200 karakter ortusmeli parcalara boler."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Kelime veya cumle sinirindan bolmeye calis
            split_pos = cleaned.rfind(". ", start + chunk_size // 2, end)
            if split_pos != -1:
                end = split_pos + 1
            else:
                space_pos = cleaned.rfind(" ", start + chunk_size // 2, end)
                if space_pos != -1:
                    end = space_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


class RAGEngine:
    """Hafif, ucretsiz ve Turkce BM25 tabanli dipnot RAG motoru."""

    def __init__(
        self,
        cache_path: str = "uploads/rag_cache.json",
        mongo_uri: Optional[str] = None,
        db_name: str = "finova_ai",
        collection_name: str = "document_chunks",
    ) -> None:
        self.cache_path = Path(cache_path)
        self.mongo_uri = (mongo_uri if mongo_uri is not None else os.getenv("MONGO_URI", "")).strip()
        self.db_name = db_name
        self.collection_name = collection_name

        self.chunks: List[Dict[str, Any]] = []
        self._doc_tokens: List[List[str]] = []
        self._doc_tf: List[Counter] = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0

        self.mongo_connected: bool = False
        self._mongo_collection = None

        self._init_mongo()
        self.load_from_storage()

    def _init_mongo(self) -> None:
        if not self.mongo_uri:
            self.mongo_connected = False
            self._mongo_collection = None
            return

        try:
            from pymongo import MongoClient

            client = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=3000)
            client.admin.command("ping")
            self._mongo_collection = client[self.db_name][self.collection_name]
            self.mongo_connected = True
        except Exception:
            self.mongo_connected = False
            self._mongo_collection = None

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def _rebuild_index(self) -> None:
        self._doc_tokens = [_tokenize_tr(c.get("text", "")) for c in self.chunks]
        self._doc_tf = [Counter(tokens) for tokens in self._doc_tokens]

        n_docs = len(self._doc_tokens)
        if n_docs == 0:
            self._avgdl = 0.0
            self._idf = {}
            return

        self._avgdl = sum(len(t) for t in self._doc_tokens) / n_docs
        df: Counter = Counter()
        for tf in self._doc_tf:
            for term in tf.keys():
                df[term] += 1

        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _save_to_storage(self) -> None:
        # Yerel onbellege her zaman yaz
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        # MongoDB bagliysa oraya da yaz; hata olursa sessizce yerel onbellekle devam et
        if self.mongo_connected and self._mongo_collection is not None:
            try:
                self._mongo_collection.delete_many({})
                if self.chunks:
                    docs = [dict(c) for c in self.chunks]
                    self._mongo_collection.insert_many(docs)
            except Exception:
                self.mongo_connected = False
                self._mongo_collection = None

    def load_from_storage(self) -> int:
        loaded: List[Dict[str, Any]] = []

        if self.mongo_connected and self._mongo_collection is not None:
            try:
                cursor = self._mongo_collection.find({}, {"_id": 0})
                loaded = list(cursor)
            except Exception:
                self.mongo_connected = False
                self._mongo_collection = None

        if not loaded and self.cache_path.exists():
            try:
                with self.cache_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    loaded = data
            except Exception:
                loaded = []

        self.chunks = loaded
        self._rebuild_index()
        return len(self.chunks)

    def index_pdf(
        self,
        file_path: str,
        company_names: Optional[List[str]] = None,
        source_name: Optional[str] = None,
        chunk_size: int = 1100,
        overlap: int = 200,
    ) -> int:
        """PDF dipnotlarini sayfa bazli okur, maskeler, parcalar ve indeksler."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF dosyası bulunamadı: {file_path}")

        reader = PdfReader(str(path))
        new_chunks: List[Dict[str, Any]] = []
        chunk_idx = 0
        display_name = source_name or path.name

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            if not raw_text.strip():
                continue
            masked_text = anonymize_text(raw_text, company_names=company_names)
            pieces = _chunk_text(masked_text, chunk_size=chunk_size, overlap=overlap)
            for piece in pieces:
                new_chunks.append(
                    {
                        "chunk_index": chunk_idx,
                        "page": page_num,
                        "source_file": display_name,
                        "text": piece,
                    }
                )
                chunk_idx += 1

        self.chunks = new_chunks
        self._rebuild_index()
        self._save_to_storage()
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """BM25 tabanli Turkce anahtar kelime/kok skorlamasiyla en alakali parcalari doner."""
        if not self.chunks or not query.strip():
            return []

        query_tokens = _tokenize_tr(query)
        if not query_tokens:
            return []

        k1 = 1.5
        b = 0.75
        avgdl = self._avgdl if self._avgdl > 0 else 1.0

        scored: List[tuple[float, int]] = []
        for idx, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[idx])
            score = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((freq * (k1 + 1.0)) / denom)

            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_items = scored[:top_k]

        results: List[Dict[str, Any]] = []
        for score, idx in top_items:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_index": chunk.get("chunk_index", idx),
                    "page": chunk.get("page"),
                    "source_file": chunk.get("source_file"),
                    "text": chunk.get("text", ""),
                    "score": round(score, 4),
                }
            )
        return results

