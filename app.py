import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import streamlit as st
from docx import Document

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


# ============================
# Reference extraction (IND DOCX)
# ============================

ABD_TOKEN_RE = re.compile(r"\bABD-(\d{2,4})(?:-(\d+))?\b", flags=re.IGNORECASE)
ABD_RANGE_RE = re.compile(r"\bABD-(\d{2,4})\s*[–-]\s*(\d{2,4})\b", flags=re.IGNORECASE)
ABD_SUBRANGE_RE = re.compile(r"\bABD-(\d{2,4})-(\d+)\s*[–-]\s*(\d+)\b", flags=re.IGNORECASE)

PLAIN_RANGE_RE = re.compile(
    r"\b(\d+)-(\d+)\s*(?:to|through|–|-)\s*(\d+)-(\d+)\b", flags=re.IGNORECASE
)

@dataclass
class ParagraphView:
    text: str
    refs: List[str]
    refs_expanded: List[str]

def _normalize_doc_id(num: str, sub: Optional[str] = None) -> str:
    n = int(num)
    if sub is None:
        return f"ABD-{n}"
    return f"ABD-{n}-{int(sub)}"

def extract_refs(text: str) -> Tuple[List[str], List[str]]:
    t = (text or "").strip()
    if not t:
        return [], []

    display = set()
    expanded: List[str] = []

    # ABD-113, ABD-147-6
    for m in ABD_TOKEN_RE.finditer(t):
        doc_id = _normalize_doc_id(m.group(1), m.group(2))
        display.add(doc_id)
        expanded.append(doc_id)

    # ABD-154–156 -> ABD-154, ABD-155, ABD-156
    for m in ABD_RANGE_RE.finditer(t):
        a, b = int(m.group(1)), int(m.group(2))
        lo, hi = (a, b) if a <= b else (b, a)
        display.add(f"ABD-{lo}–{hi}")
        for n in range(lo, hi + 1):
            expanded.append(f"ABD-{n}")

    # ABD-100-1–5 -> ABD-100-1 ... ABD-100-5
    for m in ABD_SUBRANGE_RE.finditer(t):
        base = int(m.group(1))
        a, b = int(m.group(2)), int(m.group(3))
        lo, hi = (a, b) if a <= b else (b, a)
        display.add(f"ABD-{base}-{lo}–{hi}")
        for sub in range(lo, hi + 1):
            expanded.append(f"ABD-{base}-{sub}")

    # Optional display-only ranges
    for m in PLAIN_RANGE_RE.finditer(t):
        display.add(f"{m.group(1)}-{m.group(2)} to {m.group(3)}-{m.group(4)}")

    # de-dupe expanded preserving order
    seen = set()
    expanded_unique = []
    for x in expanded:
        if x not in seen:
            seen.add(x)
            expanded_unique.append(x)

    return sorted(display), expanded_unique


# ============================
# TOC parsing
# ============================

def parse_toc_map(doc: Document) -> Dict[str, str]:
    toc_map: Dict[str, str] = {}
    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if not txt or "\t" not in txt:
            continue

        parts = [x.strip() for x in txt.split("\t") if x.strip()]
        if len(parts) < 2:
            continue

        num_raw = parts[0]
        title = parts[1]

        num = num_raw.strip()
        if num.endswith("."):
            num = num[:-1]

        if not re.match(r"^\d+(?:\.\d+)*$", num):
            continue

        toc_map[title] = num

    return toc_map

def is_body_heading_by_toc(title: str, toc_map: Dict[str, str]) -> Optional[str]:
    t = (title or "").strip()
    if not t:
        return None
    if t in toc_map:
        return f"{toc_map[t]} {t}"
    return None

def parse_docx_into_sections(doc: Document) -> Dict[str, List[ParagraphView]]:
    toc_map = parse_toc_map(doc)

    sections: Dict[str, List[ParagraphView]] = {}
    current_section: Optional[str] = None
    started_body = False

    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if not txt:
            continue

        if not started_body and txt in toc_map:
            started_body = True
        if not started_body:
            continue

        heading = is_body_heading_by_toc(txt, toc_map)
        if heading:
            current_section = heading
            sections.setdefault(current_section, [])
            continue

        if current_section is None:
            current_section = "Uncategorized"
            sections.setdefault(current_section, [])

        refs_display, refs_expanded = extract_refs(txt)
        sections[current_section].append(
            ParagraphView(text=txt, refs=refs_display, refs_expanded=refs_expanded)
        )

    return {k: v for k, v in sections.items() if v}


# ============================
# Chroma + embeddings (DIRECT)
# ============================

@st.cache_resource
def load_embedder(model_name: str):
    return SentenceTransformer(model_name)

@st.cache_resource
def get_collection(persist_dir: str, collection_name: str):
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_collection(collection_name)

def query_best_evidence_for_doc_id(
    collection,
    embedder,
    paragraph_text: str,
    doc_id: str,
    k_per_type: int = 3,
    record_types=("caption", "table", "page", "ocr"),
):
    qemb = embedder.encode(paragraph_text, normalize_embeddings=True).tolist()

    grouped = {}
    for rt in record_types:
        where = {"$and": [{"doc_id": doc_id}, {"record_type": rt}]}

        res = collection.query(
            query_embeddings=[qemb],
            n_results=k_per_type,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        grouped[rt] = [
            {"distance": float(dist), "text": d or "", "meta": m or {}}
            for d, m, dist in zip(docs, metas, dists)
        ]

    return grouped

def fmt_hit_header(h: dict, rt: str) -> str:
    m = h.get("meta", {}) or {}
    return (
        f"**{m.get('filename','?')} | p.{m.get('page_no','?')} | {rt} | "
        f"distance={h.get('distance', 0.0):.3f}**"
    )


# ============================
# Streamlit UI
# ============================

st.set_page_config(page_title="IND QC: DOCX → Chroma Evidence (Direct)", layout="wide")
st.title("IND QC: Section viewer + evidence snippets (Direct ChromaDB)")

with st.sidebar:
    st.header("Chroma")
    persist_dir = st.text_input("Persist dir", value="data/chroma_abd")
    collection_name = st.text_input("Collection name", value="abd_index")

    st.header("Embedding (MUST match index model)")
    model_name = st.text_input("SentenceTransformer model", value="google/embeddinggemma-300M")

    st.header("Evidence retrieval")
    k_per_type = st.slider("Top-k per record type", 1, 10, 3)
    show_only_paras_with_refs = st.checkbox("Only show paragraphs with ABD refs", value=False)
    show_types = st.multiselect(
        "Show record types",
        ["caption", "table", "page", "ocr"],
        default=["caption", "table", "page", "ocr"],
    )

uploaded = st.file_uploader("Upload IND document (.docx)", type=["docx"])
if not uploaded:
    st.info("Upload a .docx IND file to begin.")
    st.stop()

doc = Document(uploaded)
sections = parse_docx_into_sections(doc)
if not sections:
    st.error("No sections detected. Likely TOC titles didn't match body headings exactly.")
    st.stop()

# Load embedder + collection
try:
    embedder = load_embedder(model_name)
except Exception as e:
    st.error(f"Failed to load embedding model `{model_name}`.\n\n{e}")
    st.stop()

try:
    collection = get_collection(persist_dir, collection_name)
except Exception as e:
    st.error(f"Failed to load Chroma collection `{collection_name}` from `{persist_dir}`.\n\n{e}")
    st.stop()

# Debug: dimension check
with st.sidebar:
    st.subheader("Debug")
    try:
        # Detect collection dimension (works if there is at least 1 item)
        peek = collection.peek(limit=1)
        if peek and peek.get("embeddings") and peek["embeddings"][0] is not None:
            coll_dim = len(peek["embeddings"][0])
            st.caption(f"Collection dim: {coll_dim}")
        else:
            st.caption("Collection dim: (could not infer from peek)")

        qdim = len(embedder.encode("dim check", normalize_embeddings=True).tolist())
        st.caption(f"Query dim: {qdim}")

        # Hard fail early if mismatch is visible
        if peek and peek.get("embeddings") and peek["embeddings"][0] is not None:
            if coll_dim != qdim:
                st.error("Embedding dimension mismatch. Set model_name to the same model used during indexing.")
                st.stop()
    except Exception as e:
        st.warning(f"Debug check failed: {e}")

# Navigate sections
st.sidebar.header("Navigate")
section_names = list(sections.keys())
selected_section = st.sidebar.selectbox("Select a section", section_names, index=0)

st.subheader(selected_section)
paras = sections[selected_section]
if show_only_paras_with_refs:
    paras = [p for p in paras if p.refs_expanded]

st.caption(f"{len(paras)} paragraph(s) shown.")

record_types_ordered = [rt for rt in ["caption", "table", "page", "ocr"] if rt in show_types]

for i, pv in enumerate(paras, start=1):
    with st.container(border=True):
        st.markdown(f"### Paragraph {i}")
        st.write(pv.text)

        if pv.refs:
            st.markdown("**Referenced documents found:**")
            st.write(", ".join(pv.refs))
        else:
            st.caption("No references detected in this paragraph.")

        if not pv.refs_expanded:
            continue

        st.markdown("**Evidence snippets (scoped to referenced doc_id):**")

        for doc_id in pv.refs_expanded:
            with st.expander(f"{doc_id} — evidence", expanded=False):
                grouped = query_best_evidence_for_doc_id(
                    collection=collection,
                    embedder=embedder,
                    paragraph_text=pv.text,
                    doc_id=doc_id,
                    k_per_type=k_per_type,
                    record_types=tuple(record_types_ordered),
                )

                if not record_types_ordered:
                    st.caption("No record types selected.")
                    continue

                tabs = st.tabs([rt.upper() for rt in record_types_ordered])
                for rt, tab in zip(record_types_ordered, tabs):
                    with tab:
                        hits = grouped.get(rt, [])
                        if not hits:
                            st.caption("No hits.")
                            continue
                        for h in hits:
                            st.markdown(fmt_hit_header(h, rt))
                            st.write(h["text"])
                            st.divider()