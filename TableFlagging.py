#!/usr/bin/env python3
import argparse
import contextlib
import csv
import io
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import fitz  # PyMuPDF
import pdfplumber
import numpy as np
import cv2


@contextlib.contextmanager
def capture_stderr():
    """Capture stderr to suppress MuPDF warnings without hiding Python exceptions."""
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        yield buf


@dataclass
class Finding:
    pdf: str
    root: str
    page_index_0: int
    reason: str
    table_like_score: float
    intersections: int
    grid_coverage: float
    table_text_chars: int
    table_text_words: int
    machine_table_found: bool
    error: Optional[str] = None


def safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def copy_flagged(
    pdf_path: Path,
    raw_root: Path,
    flagged_root: Path,
    preserve_structure: bool,
    dry_run: bool,
) -> Path:
    if preserve_structure:
        rel = pdf_path.relative_to(raw_root)
        dest = flagged_root / rel
    else:
        dest = flagged_root / pdf_path.name
    safe_mkdir(dest.parent)
    if not dry_run:
        shutil.copy2(pdf_path, dest)
    return dest


def render_page_to_gray(page: fitz.Page, dpi: int) -> np.ndarray:
    """Render page to grayscale, capturing MuPDF stderr warnings."""
    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)

    with capture_stderr() as errbuf:
        pix = page.get_pixmap(matrix=mat, alpha=False)

    # Uncomment to log MuPDF warnings once per page:
    # msg = errbuf.getvalue().strip()
    # if msg:
    #     print(f"[MuPDF warning] page={page.number+1}: {msg.splitlines()[0]} ...")

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img[:, :, 0]
    return gray


def render_page_to_gray_with_fallback(page: fitz.Page, dpi: int) -> np.ndarray:
    """Try rendering at given DPI, fall back to lower DPI if it fails."""
    last_exc = None
    for d in (dpi, 150, 100):
        try:
            return render_page_to_gray(page, dpi=d)
        except Exception as e:
            last_exc = e
            continue
    raise last_exc  # re-raise last failure


def detect_table_grid(gray: np.ndarray) -> Tuple[float, int, float, Optional[Tuple[int,int,int,int]]]:
    """
    Detect table-like grid structure using morphological line detection.
    Returns:
      table_like_score (0..1-ish),
      intersections count,
      grid_coverage ratio,
      bbox (x,y,w,h) of the largest grid-like region (approx) or None.
    """
    # Binarize
    # Invert so lines are white on black
    bw = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        35, 15
    )
    inv = 255 - bw

    h, w = inv.shape[:2]
    if h < 200 or w < 200:
        return 0.0, 0, 0.0, None

    # Heuristic kernel sizes relative to page size
    hor_len = max(20, w // 30)
    ver_len = max(20, h // 30)

    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (hor_len, 1))
    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, ver_len))

    # Extract horizontal/vertical lines
    hor = cv2.erode(inv, hor_kernel, iterations=1)
    hor = cv2.dilate(hor, hor_kernel, iterations=2)

    ver = cv2.erode(inv, ver_kernel, iterations=1)
    ver = cv2.dilate(ver, ver_kernel, iterations=2)

    grid = cv2.bitwise_or(hor, ver)

    grid_pixels = int(np.count_nonzero(grid))
    grid_coverage = grid_pixels / float(h * w)

    # Intersections: where both hor & ver lines exist
    inter = cv2.bitwise_and(hor, ver)
    # Count intersection "blobs"
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((inter > 0).astype(np.uint8), connectivity=8)
    intersections = max(0, num_labels - 1)

    # Find largest grid contour bbox
    contours, _ = cv2.findContours((grid > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bbox = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, bw_, bh_ = cv2.boundingRect(largest)
        # Reject tiny bboxes
        if bw_ * bh_ > 0.05 * (w * h):
            bbox = (x, y, bw_, bh_)

    # A composite "table-like" score
    # - needs some coverage
    # - needs intersections
    # Normalize intersections roughly by page size
    inter_norm = min(intersections / 200.0, 1.0)
    cov_norm = min(grid_coverage / 0.10, 1.0)  # 10% coverage is "strong"
    table_like_score = 0.6 * inter_norm + 0.4 * cov_norm

    return table_like_score, intersections, grid_coverage, bbox


def pdfplumber_machine_table_exists(pdf_path: Path, page_number_1: int) -> bool:
    """
    Quick check: if pdfplumber can extract a structured table with multiple rows/cols,
    it's probably machine-readable (or at least has text objects in table layout).
    """
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            if page_number_1 < 1 or page_number_1 > len(pdf.pages):
                return False
            page = pdf.pages[page_number_1 - 1]
            tables = page.find_tables()  # uses lines & text heuristics
            for t in tables:
                data = t.extract()
                if not data:
                    continue
                rows = len(data)
                cols = max((len(r) for r in data if r), default=0)
                # Require some minimum shape so we don't count tiny artifacts
                if rows >= 3 and cols >= 3:
                    return True
            return False
    except Exception:
        return False


def extract_text_metrics_in_bbox(pdf_path: Path, page_number_1: int, bbox_pdfplumber: Tuple[float,float,float,float]) -> Tuple[int, int]:
    """
    Extract text within bbox using pdfplumber. bbox = (x0, y0, x1, y1) in PDF coords.
    """
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            page = pdf.pages[page_number_1 - 1]
            cropped = page.crop(bbox_pdfplumber)
            text = (cropped.extract_text() or "").strip()
            words = cropped.extract_words() or []
            return len(text), len(words)
    except Exception:
        return 0, 0


def fitz_bbox_to_pdfplumber(page: fitz.Page, bbox_img: Tuple[int,int,int,int], dpi: int) -> Tuple[float,float,float,float]:
    """
    Convert image bbox (x,y,w,h) in pixel coords at given dpi into PDF coords (x0,y0,x1,y1)
    for pdfplumber cropping.

    PDF coords: origin top-left in pdfplumber, with y down (like image), which helps.
    fitz page.rect is in points (1/72 inch).
    """
    x, y, w, h = bbox_img
    scale = 72.0 / dpi  # pixels -> points
    x0 = x * scale
    y0 = y * scale
    x1 = (x + w) * scale
    y1 = (y + h) * scale

    # Clamp to page rect
    pr = page.rect
    x0 = max(0.0, min(x0, pr.width))
    x1 = max(0.0, min(x1, pr.width))
    y0 = max(0.0, min(y0, pr.height))
    y1 = max(0.0, min(y1, pr.height))

    return (x0, y0, x1, y1)


def scan_pdf_for_scanned_tables(
    pdf_path: Path,
    raw_root: Path,
    *,
    dpi: int,
    max_pages: Optional[int],
    table_like_threshold: float,
    min_intersections: int,
    min_grid_coverage: float,
    max_table_text_chars: int,
    max_table_text_words: int,
    require_no_machine_table: bool,
) -> List[Finding]:
    findings: List[Finding] = []
    try:
        doc = fitz.open(str(pdf_path))
        total = doc.page_count
        n = total if max_pages is None else min(total, max_pages)

        for i in range(n):
            page = doc.load_page(i)
            try:
                gray = render_page_to_gray_with_fallback(page, dpi=dpi)
            except Exception as e:
                findings.append(Finding(
                    pdf=str(pdf_path),
                    root=str(raw_root),
                    page_index_0=i,
                    reason="Page render failed (PDF malformed?) - flag for review",
                    table_like_score=0.0,
                    intersections=0,
                    grid_coverage=0.0,
                    table_text_chars=0,
                    table_text_words=0,
                    machine_table_found=False,
                    error=str(e),
                ))
                continue
            score, inters, cov, bbox = detect_table_grid(gray)

            if score < table_like_threshold or inters < min_intersections or cov < min_grid_coverage:
                continue  # not table-like enough

            page_num_1 = i + 1
            machine_tbl = pdfplumber_machine_table_exists(pdf_path, page_num_1)

            if require_no_machine_table and machine_tbl:
                continue

            # If we found a grid bbox, evaluate text inside it; else evaluate full page
            if bbox is not None:
                bbox_pdf = fitz_bbox_to_pdfplumber(page, bbox, dpi=dpi)
            else:
                # full page
                pr = page.rect
                bbox_pdf = (0.0, 0.0, pr.width, pr.height)

            tchars, twords = extract_text_metrics_in_bbox(pdf_path, page_num_1, bbox_pdf)

            # Core condition: looks like a table grid but has very little extractable text in that region
            if tchars <= max_table_text_chars and twords <= max_table_text_words:
                findings.append(Finding(
                    pdf=str(pdf_path),
                    root=str(raw_root),
                    page_index_0=i,
                    reason="Table-like grid detected (image) but table region has low extractable text",
                    table_like_score=score,
                    intersections=inters,
                    grid_coverage=cov,
                    table_text_chars=tchars,
                    table_text_words=twords,
                    machine_table_found=machine_tbl,
                    error=None
                ))

        doc.close()
        return findings

    except Exception as e:
        return [Finding(
            pdf=str(pdf_path),
            root=str(raw_root),
            page_index_0=-1,
            reason="Error opening/scanning PDF (flag for review)",
            table_like_score=0.0,
            intersections=0,
            grid_coverage=0.0,
            table_text_chars=0,
            table_text_words=0,
            machine_table_found=False,
            error=str(e)
        )]


def write_csv(report_path: Path, findings: List[Finding]) -> None:
    safe_mkdir(report_path.parent)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(Finding.__annotations__.keys()))
        w.writeheader()
        for item in findings:
            w.writerow(item.__dict__)


def iter_pdfs(root: Path) -> List[Path]:
    return [p for p in root.rglob("*.pdf") if p.is_file()]


def main():
    ap = argparse.ArgumentParser(
        description="Flag PDFs containing scanned-image tables (grid structure detected in raster, but low extractable text in the table region)."
    )

    ap.add_argument("--clinical-raw", default="ABD/Clinical/RAW")
    ap.add_argument("--nonclinical-raw", default="ABD/NonClinical/RAW")
    ap.add_argument("--clinical-flagged", default="ABD/Clinical/Flagged")
    ap.add_argument("--nonclinical-flagged", default="ABD/NonClinical/Flagged")

    ap.add_argument("--preserve-structure", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-pages", type=int, default=None)

    # Rendering / detection knobs
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--table-like-threshold", type=float, default=0.45,
                    help="Composite score threshold for table-like grid (default: 0.45)")
    ap.add_argument("--min-intersections", type=int, default=20,
                    help="Minimum grid intersections to be table-like (default: 20)")
    ap.add_argument("--min-grid-coverage", type=float, default=0.01,
                    help="Minimum fraction of page covered by detected grid lines (default: 0.01)")

    # “Low text in table region” thresholds
    ap.add_argument("--max-table-text-chars", type=int, default=40,
                    help="If table region extractable text chars <= this, it’s likely scanned (default: 40)")
    ap.add_argument("--max-table-text-words", type=int, default=8,
                    help="If table region extractable words <= this, it’s likely scanned (default: 8)")

    ap.add_argument("--require-no-machine-table", action="store_true",
                    help="If set, do NOT flag pages where pdfplumber detects a machine-readable table")

    ap.add_argument("--report", default="scanned_table_findings.csv",
                    help="CSV output path (default: scanned_table_findings.csv)")

    args = ap.parse_args()

    clinical_raw = Path(args.clinical_raw)
    nonclinical_raw = Path(args.nonclinical_raw)
    clinical_flagged = Path(args.clinical_flagged)
    nonclinical_flagged = Path(args.nonclinical_flagged)
    report_path = Path(args.report)

    all_findings: List[Finding] = []
    flagged_pdfs = set()

    def process_root(raw_root: Path, flagged_root: Path) -> None:
        nonlocal all_findings, flagged_pdfs
        if not raw_root.exists():
            print(f"[WARN] Not found: {raw_root}")
            return

        pdfs = iter_pdfs(raw_root)
        print(f"\n=== Scanning: {raw_root} (found {len(pdfs)} PDFs) ===")

        for pdf in pdfs:
            findings = scan_pdf_for_scanned_tables(
                pdf_path=pdf,
                raw_root=raw_root,
                dpi=args.dpi,
                max_pages=args.max_pages,
                table_like_threshold=args.table_like_threshold,
                min_intersections=args.min_intersections,
                min_grid_coverage=args.min_grid_coverage,
                max_table_text_chars=args.max_table_text_chars,
                max_table_text_words=args.max_table_text_words,
                require_no_machine_table=args.require_no_machine_table,
            )
            if findings:
                all_findings.extend(findings)
                flagged_pdfs.add(pdf)

                # Copy once per PDF
                dest = copy_flagged(
                    pdf_path=pdf,
                    raw_root=raw_root,
                    flagged_root=flagged_root,
                    preserve_structure=args.preserve_structure,
                    dry_run=args.dry_run,
                )
                # Print a compact summary
                pages = sorted(set(f.page_index_0 for f in findings if f.page_index_0 >= 0))
                print(f"[FLAGGED] {pdf} -> {dest} | pages={pages[:20]}{'...' if len(pages)>20 else ''} | findings={len(findings)}")
            else:
                print(f"[OK]      {pdf}")

    process_root(clinical_raw, clinical_flagged)
    process_root(nonclinical_raw, nonclinical_flagged)

    write_csv(report_path, all_findings)
    print(f"\nWrote report: {report_path.resolve()}")
    print(f"Flagged PDFs: {len(flagged_pdfs)}")
    print(f"Total findings (page-level): {len(all_findings)}")


if __name__ == "__main__":
    main()