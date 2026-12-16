import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import certifi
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

NUMERIC_QUERY_KEYWORDS = {
    "tutar", "dokum", "borc", "vergi", "kredi", "sayisal", "rakam", "tl",
    "kar", "zarar", "stok", "nakit", "teminat", "ipotek", "dava", "karsilik",
    "alacak", "parasal", "oran", "marj", "vade", "faiz", "gelir", "gider",
    "yatirim", "amortisman", "satis", "hasilat", "ozkaynak", "yukumluluk",
    "varlik", "maliyet", "bakiye", "kirilim", "dagilim", "ne kadar", "kac",
}

NOTE_HEADER_RE = re.compile(r"(NOT\s+\d+\s*[-–]\s*[^\n]+)", re.IGNORECASE)


def _tokenize_tr(text: str) -> List[str]:
    """Normalize edilmis metinden Turkce kok/kelime tokenlari uretir."""
    norm = normalize_tr(text)
    raw_tokens = re.findall(r"[a-z0-9]+", norm)
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in TR_STOPWORDS:
            continue
        tokens.append(tok)
        # Hafif Turkce etken/edilgen ek toleransi icin 4+ karakterli kelimelerin ilk 3-4 karakterlik koku eklenir
        if len(tok) >= 5 and not tok.isdigit():
            tokens.append(tok[:4])
        if len(tok) >= 4 and not tok.isdigit():
            tokens.append(tok[:3])
        if tok.startswith("alin"):
            tokens.append("alim")
    return tokens


def _clean_preserving_newlines(text: str) -> str:
    """Satir sonlarini (\\n) korur, yalnizca satir ici fazla bosluklari tek bosluga indirir."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _chunk_text(text: str, chunk_size: int = 1800, overlap: int = 250) -> List[str]:
    """Satir sonlarini koruyarak metni ~1800 karakterlik, 250 karakter ortusmeli parcalara boler."""
    cleaned = _clean_preserving_newlines(text)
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
            # Oncelikle satir sonundan (\n) bolerek tablo satirlarinin bolunmesini onle
            nl_pos = cleaned.rfind("\n", start + chunk_size // 2, end)
            if nl_pos != -1:
                end = nl_pos
            else:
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

        # Overlap baslangicini mumkunse satir basina hizala
        next_start = max(end - overlap, start + 1)
        if next_start > start:
            nl_after = cleaned.find("\n", next_start, end)
            if nl_after != -1 and nl_after + 1 < end:
                next_start = nl_after + 1
        start = next_start

    return chunks


def _is_numeric_query(query: str) -> bool:
    norm_q = normalize_tr(query)
    if any(kw in norm_q for kw in NUMERIC_QUERY_KEYWORDS):
        return True
    return bool(re.search(r"\b\d+\b", norm_q))


def _is_note_2(note_title: str) -> bool:
    if not note_title:
        return False
    norm_title = normalize_tr(note_title)
    return bool(re.match(r"^not\s*2\b", norm_title))


class RAGEngine:
    """Hafif, ucretsiz ve Turkce BM25 + dipnot basligi skorlamali RAG motoru."""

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
        self._note_title_tokens: List[set] = []
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0

        self.mongo_connected: bool = False
        self.mongo_error: Optional[str] = None
        self._mongo_collection = None

        self._init_mongo()
        self.load_from_storage()

    def _init_mongo(self) -> None:
        if not self.mongo_uri:
            self.mongo_connected = False
            self.mongo_error = "MONGO_URI tanımlı değil."
            self._mongo_collection = None
            return

        try:
            from pymongo import MongoClient

            client = MongoClient(
                self.mongo_uri,
                serverSelectionTimeoutMS=5000,
                tlsCAFile=certifi.where(),
            )
            client.admin.command("ping")
            self._mongo_collection = client[self.db_name][self.collection_name]
            self.mongo_connected = True
            self.mongo_error = None
        except Exception as exc:
            self.mongo_connected = False
            self.mongo_error = str(exc)
            self._mongo_collection = None

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def _rebuild_index(self) -> None:
        self._doc_tokens = [_tokenize_tr(c.get("text", "")) for c in self.chunks]
        self._doc_tf = [Counter(tokens) for tokens in self._doc_tokens]
        self._note_title_tokens = [
            set(_tokenize_tr(c.get("note_title", "") or "")) for c in self.chunks
        ]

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
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

        if self.mongo_connected and self._mongo_collection is not None:
            try:
                self._mongo_collection.delete_many({})
                if self.chunks:
                    docs = [dict(c) for c in self.chunks]
                    self._mongo_collection.insert_many(docs)
            except Exception as exc:
                self.mongo_connected = False
                self.mongo_error = str(exc)
                self._mongo_collection = None

    def load_from_storage(self) -> int:
        loaded: List[Dict[str, Any]] = []

        if self.mongo_connected and self._mongo_collection is not None:
            try:
                cursor = self._mongo_collection.find({}, {"_id": 0})
                loaded = list(cursor)
            except Exception as exc:
                self.mongo_connected = False
                self.mongo_error = str(exc)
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
        chunk_size: int = 1800,
        overlap: int = 250,
    ) -> int:
        """PDF dipnotlarini satir yapisini koruyarak sayfa bazli okur, maskeler, parcalar ve indeksler."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF dosyası bulunamadı: {file_path}")

        reader = PdfReader(str(path))
        new_chunks: List[Dict[str, Any]] = []
        chunk_idx = 0
        display_name = source_name or path.name
        active_note_title = ""

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            if not raw_text.strip():
                continue

            cleaned_page = _clean_preserving_newlines(raw_text)
            masked_page = anonymize_text(cleaned_page, company_names=company_names)

            is_toc_page = "icindekiler" in normalize_tr(masked_page)

            # Icındekiler sayfasinda note_title guncellemesi YAPMA
            if not is_toc_page:
                page_headers = NOTE_HEADER_RE.findall(masked_page)
                if page_headers:
                    active_note_title = re.sub(r"[ \t]+", " ", page_headers[0]).strip()

            pieces = _chunk_text(masked_page, chunk_size=chunk_size, overlap=overlap)
            for piece in pieces:
                if not is_toc_page:
                    chunk_headers = NOTE_HEADER_RE.findall(piece)
                    if chunk_headers:
                        active_note_title = re.sub(r"[ \t]+", " ", chunk_headers[-1]).strip()

                chunk_note_title = "" if is_toc_page else active_note_title
                header_prefix = (
                    f"[{chunk_note_title} | Sayfa {page_num}]\n"
                    if chunk_note_title
                    else f"[Sayfa {page_num}]\n"
                )

                new_chunks.append(
                    {
                        "chunk_id": chunk_idx,
                        "chunk_index": chunk_idx,
                        "page": page_num,
                        "note_title": chunk_note_title,
                        "source_file": display_name,
                        "text": f"{header_prefix}{piece}",
                    }
                )
                chunk_idx += 1

        self.chunks = new_chunks
        self._rebuild_index()
        self._save_to_storage()
        return len(self.chunks)

    def search(self, query: str, top_k: int = 8) -> List[Dict[str, Any]]:
        """BM25 + dipnot basligi (+12.0) + Not 2 baskilama (x0.35) + sayfa cesitliligi (max 2/sayfa)."""
        if not self.chunks or not query.strip():
            return []

        query_tokens = _tokenize_tr(query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        numeric_query = _is_numeric_query(query)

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

            note_title = self.chunks[idx].get("note_title", "") or ""
            title_tokens = self._note_title_tokens[idx]
            if title_tokens and (query_token_set & title_tokens):
                score += 12.0

            if score <= 0.0:
                continue

            if numeric_query and _is_note_2(note_title):
                score *= 0.35

            scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)

        results: List[Dict[str, Any]] = []
        page_counts: Counter = Counter()
        note_counts: Counter = Counter()

        for score, idx in scored:
            if len(results) >= top_k:
                break
            chunk = self.chunks[idx]
            page = chunk.get("page")
            note_title = chunk.get("note_title", "") or ""
            note_key = normalize_tr(note_title) if note_title else ""

            if page_counts[page] >= 2:
                continue
            if note_key and note_counts[note_key] >= 6:
                continue

            page_counts[page] += 1
            if note_key:
                note_counts[note_key] += 1
            cid = chunk.get("chunk_id", chunk.get("chunk_index", idx))
            results.append(
                {
                    "chunk_id": cid,
                    "chunk_index": cid,
                    "page": page,
                    "note_title": note_title,
                    "source_file": chunk.get("source_file"),
                    "text": chunk.get("text", ""),
                    "score": round(score, 4),
                }
            )

        results.sort(key=lambda x: (x.get("page") or 0, x.get("chunk_id", 0)))
        return results


HybridRAGStore = RAGEngine
