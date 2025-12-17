#!/usr/bin/env python3
import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import fitz  # PyMuPDF
import pdfplumber

# OCR (optional but requested)
try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# ----------------------------
# Filename -> doc_id parsing
# ----------------------------

# Handles:
#   ABD-104_IND.pdf           -> ABD-104
#   abd-147-6.pdf             -> ABD-147-6
#   ABD-160-5 AriBio_....pdf   -> ABD-160-5
DOC_ID_RE = re.compile(r"(abd)[-_ ]?(\d{2,4})(?:[-_](\d+))?", re.IGNORECASE)

def parse_doc_id(filename: str) -> Optional[str]:
    m = DOC_ID_RE.search(filename)
    if not m:
        return None
    base = f"ABD-{int(m.group(2))}"
    if m.group(3):
        base = f"{base}-{int(m.group(3))}"
    return base

def stable_id(source_path: Path, record_type: str, page_no: int, chunk_no: int, extra: str = "") -> str:
    h = hashlib.sha1(str(source_path.resolve()).encode("utf-8")).hexdigest()[:12]
    tail = f"{record_type}:p{page_no}:c{chunk_no}"
    if extra:
        tail += f":{extra}"
    return f"{h}:{tail}"

# ----------------------------
# Text chunking
# ----------------------------

def chunk_text(text: str, max_chars: int = 2500, overlap: int = 200) -> List[str]:
    t = (text or "").strip()
    if not t:
        return []
    if len(t) <= max_chars:
        return [t]

    chunks = []
    start = 0
    while start < len(t):
        end = min(len(t), start + max_chars)
        chunks.append(t[start:end])
        if end == len(t):
            break
        start = max(0, end - overlap)
    return chunks

# ----------------------------
# Scanned-page detection + OCR
# ----------------------------

def page_has_images_mupdf(page: fitz.Page) -> bool:
    # Simple, reliable signal: image blocks in text dict
    try:
        blocks = page.get_text("dict").get("blocks", [])
        return any(b.get("type") == 1 for b in blocks)
    except Exception:
        return False

def is_scanned_page(text: str, page: fitz.Page, min_text_chars: int = 50) -> bool:
    # scanned-like if very low extractable text AND any images
    if (text or "").strip() and len((text or "").strip()) >= min_text_chars:
        return False
    return page_has_images_mupdf(page)

def ocr_page_to_text(page: fitz.Page, dpi: int = 200) -> str:
    if not OCR_AVAILABLE:
        return ""

    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    mode = "RGB" if pix.n >= 3 else "L"
    img = Image.frombytes(mode, [pix.w, pix.h], pix.samples)
    # You can set lang="eng" or add "kor" if needed, etc.
    return (pytesseract.image_to_string(img) or "").strip()

# ----------------------------
# Table + caption extraction
# ----------------------------

CAPTION_RE = re.compile(r"^\s*(Table|Figure)\s+([0-9]+(?:\.[0-9]+)*)\b[:\.\s-]*(.+)?$", re.IGNORECASE)

def extract_captions_from_text(page_text: str) -> List[str]:
    caps = []
    for line in (page_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        if CAPTION_RE.match(line):
            caps.append(line)
    return caps

def table_to_text(table: List[List[Optional[str]]]) -> str:
    # Convert table grid to TSV-ish text (good for embedding + later display)
    rows = []
    for r in table:
        if not r:
            continue
        rows.append("\t".join([(c or "").strip() for c in r]))
    return "\n".join(rows).strip()

def extract_tables_pdfplumber(pdf_path: Path) -> Dict[int, List[str]]:
    """
    Returns dict: page_no -> list of table_text strings
    """
    out: Dict[int, List[str]] = {}
    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            tables = []
            try:
                found = page.extract_tables() or []
                for t in found:
                    ttxt = table_to_text(t)
                    if ttxt and len(ttxt) >= 20:
                        tables.append(ttxt)
            except Exception:
                pass
            if tables:
                out[i] = tables
    return out

# ----------------------------
# Chroma helpers
# ----------------------------

def get_client(persist_dir: Path) -> chromadb.PersistentClient:
    persist_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )

def upsert_records(collection, embedder, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    ids = [r["id"] for r in records]
    docs = [r["text"] for r in records]
    metas = [r["meta"] for r in records]
    embs = embedder.encode(docs, normalize_embeddings=True).tolist()
    collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=embs)

# ----------------------------
# PDF indexing
# ----------------------------

def extract_page_texts_pdfplumber(pdf_path: Path) -> List[str]:
    texts: List[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            texts.append(((page.extract_text() or "").strip()))
    return texts

def index_pdf(
    collection,
    embedder,
    pdf_path: Path,
    *,
    domain: str,                 # "Clinical" or "NonClinical"
    batch_size: int = 32,
    max_pages: Optional[int] = None,
    scanned_min_text_chars: int = 50,
    ocr_dpi: int = 200,
) -> Tuple[int, int, int, int]:
    """
    Returns: (pages_seen, page_chunks, table_chunks, ocr_chunks)
    """
    doc_id = parse_doc_id(pdf_path.name) or pdf_path.stem.upper()
    filename = pdf_path.name

    # Pre-extract tables using pdfplumber (machine-readable)
    tables_by_page = extract_tables_pdfplumber(pdf_path)

    # Page text
    page_texts = extract_page_texts_pdfplumber(pdf_path)

    mupdf_doc = fitz.open(str(pdf_path))
    n_pages = mupdf_doc.page_count
    n = min(n_pages, len(page_texts))
    if max_pages:
        n = min(n, max_pages)

    records: List[Dict[str, Any]] = []
    pages_seen = 0
    page_chunks_ct = 0
    table_chunks_ct = 0
    ocr_chunks_ct = 0

    for i in range(n):
        pages_seen += 1
        page_no = i + 1
        page = mupdf_doc.load_page(i)

        page_text = page_texts[i] if i < len(page_texts) else ""
        captions = extract_captions_from_text(page_text)

        # 1) PAGE CHUNKS
        for cno, chunk in enumerate(chunk_text(page_text), start=1):
            rid = stable_id(pdf_path, "page", page_no, cno)
            meta = {
                "record_type": "page",
                "doc_id": doc_id,
                "domain": domain,
                "source_path": str(pdf_path),
                "filename": filename,
                "page_no": page_no,
                "chunk_no": cno,
            }
            records.append({"id": rid, "text": chunk, "meta": meta})
            page_chunks_ct += 1

        # 2) CAPTION CHUNKS (high-signal)
        for cidx, cap in enumerate(captions, start=1):
            rid = stable_id(pdf_path, "caption", page_no, cidx)
            meta = {
                "record_type": "caption",
                "doc_id": doc_id,
                "domain": domain,
                "source_path": str(pdf_path),
                "filename": filename,
                "page_no": page_no,
                "chunk_no": cidx,
            }
            records.append({"id": rid, "text": cap, "meta": meta})

        # 3) TABLE CHUNKS (machine-readable)
        if page_no in tables_by_page:
            for tidx, ttxt in enumerate(tables_by_page[page_no], start=1):
                for cno, chunk in enumerate(chunk_text(ttxt, max_chars=2500, overlap=150), start=1):
                    rid = stable_id(pdf_path, "table", page_no, cno, extra=f"t{tidx}")
                    meta = {
                        "record_type": "table",
                        "doc_id": doc_id,
                        "domain": domain,
                        "source_path": str(pdf_path),
                        "filename": filename,
                        "page_no": page_no,
                        "table_index": tidx,
                        "chunk_no": cno,
                    }
                    records.append({"id": rid, "text": chunk, "meta": meta})
                    table_chunks_ct += 1

        # 4) OCR CHUNKS for scanned pages
        if is_scanned_page(page_text, page, min_text_chars=scanned_min_text_chars):
            ocr_txt = ocr_page_to_text(page, dpi=ocr_dpi) if OCR_AVAILABLE else ""
            if ocr_txt:
                for cno, chunk in enumerate(chunk_text(ocr_txt, max_chars=2500, overlap=150), start=1):
                    rid = stable_id(pdf_path, "ocr", page_no, cno)
                    meta = {
                        "record_type": "ocr",
                        "doc_id": doc_id,
                        "domain": domain,
                        "source_path": str(pdf_path),
                        "filename": filename,
                        "page_no": page_no,
                        "chunk_no": cno,
                        "ocr_dpi": ocr_dpi,
                    }
                    records.append({"id": rid, "text": chunk, "meta": meta})
                    ocr_chunks_ct += 1

        # Batch flush
        if len(records) >= batch_size:
            upsert_records(collection, embedder, records)
            records = []

    if records:
        upsert_records(collection, embedder, records)

    mupdf_doc.close()
    return pages_seen, page_chunks_ct, table_chunks_ct, ocr_chunks_ct

# ----------------------------
# Main: walk your ABD structure
# ----------------------------

def iter_sources(abd_root: Path) -> List[Tuple[str, Path]]:
    """
    Returns list of (domain, path) where domain in {"Clinical", "NonClinical"}.
    We only index PDFs from RAW folders.
    """
    sources = []
    clinical_raw = abd_root / "Clinical" / "RAW"
    nonclinical_raw = abd_root / "NonClinical" / "RAW"

    if clinical_raw.exists():
        sources += [("Clinical", p) for p in clinical_raw.rglob("*.pdf")]
    if nonclinical_raw.exists():
        sources += [("NonClinical", p) for p in nonclinical_raw.rglob("*.pdf")]

    return sorted(sources, key=lambda x: str(x[1]).lower())

def main():
    ap = argparse.ArgumentParser(description="Index ABD PDFs into persistent ChromaDB with doc_id filtering.")
    ap.add_argument("--abd-root", default="ABD", help="Path to ABD/ (contains Clinical/ and NonClinical/).")
    ap.add_argument("--persist-dir", default="data/chroma_abd", help="Chroma persistence directory.")
    ap.add_argument("--collection", default="abd_index", help="Chroma collection name.")
    ap.add_argument("--model", default="google/embeddinggemma-300M", help="SentenceTransformer model name.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-pages", type=int, default=None, help="Debug: limit pages per PDF.")
    ap.add_argument("--scanned-min-text-chars", type=int, default=50)
    ap.add_argument("--ocr-dpi", type=int, default=200)
    args = ap.parse_args()

    abd_root = Path(args.abd_root)
    persist_dir = Path(args.persist_dir)

    client = get_client(persist_dir)
    collection = client.get_or_create_collection(args.collection)
    embedder = SentenceTransformer(args.model)

    sources = iter_sources(abd_root)
    if not sources:
        print(f"No PDFs found under expected RAW folders in: {abd_root}")
        return

    print(f"OCR available: {OCR_AVAILABLE} (pytesseract + tesseract binary must be installed)")
    print(f"Indexing {len(sources)} PDFs...\n")

    totals = {"pdf": 0, "pages": 0, "page_chunks": 0, "table_chunks": 0, "ocr_chunks": 0}

    for domain, pdf_path in sources:
        try:
            pages_seen, page_chunks, table_chunks, ocr_chunks = index_pdf(
                collection,
                embedder,
                pdf_path,
                domain=domain,
                batch_size=args.batch_size,
                max_pages=args.max_pages,
                scanned_min_text_chars=args.scanned_min_text_chars,
                ocr_dpi=args.ocr_dpi,
            )
            totals["pdf"] += 1
            totals["pages"] += pages_seen
            totals["page_chunks"] += page_chunks
            totals["table_chunks"] += table_chunks
            totals["ocr_chunks"] += ocr_chunks

            did = parse_doc_id(pdf_path.name) or pdf_path.stem.upper()
            print(f"Indexed {domain} | {pdf_path.name} | doc_id={did} | pages={pages_seen} | "
                  f"page_chunks={page_chunks} table_chunks={table_chunks} ocr_chunks={ocr_chunks}")

        except Exception as e:
            print(f"[ERROR] {pdf_path}: {e}")

    print("\nDone.")
    print(f"Persist dir: {persist_dir.resolve()}")
    print(f"Collection: {args.collection}")
    print(f"Totals: {totals}")

if __name__ == "__main__":
    main()