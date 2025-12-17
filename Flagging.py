#!/usr/bin/env python3
import argparse
import csv
import os
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Tuple, List

import fitz  # PyMuPDF


@dataclass
class PdfStats:
    pdf: str
    root: str
    pages_scanned: int
    pages_total: int
    scanned_like_pages: int
    scanned_like_ratio: float
    avg_text_chars_per_page: float
    avg_words_per_page: float
    avg_image_coverage: float
    avg_image_count: float
    flagged: bool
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


def page_image_coverage(page: fitz.Page) -> Tuple[int, float]:
    """
    Returns (image_count, coverage_ratio).
    coverage_ratio is total area of image bounding boxes / page area.
    Note: can double-count overlaps, but works well in practice.
    """
    page_rect = page.rect
    page_area = max(page_rect.width * page_rect.height, 1.0)

    blocks = page.get_text("dict")["blocks"]
    img_count = 0
    img_area = 0.0

    for b in blocks:
        if b.get("type") == 1:  # image block
            img_count += 1
            x0, y0, x1, y1 = b["bbox"]
            img_area += max((x1 - x0) * (y1 - y0), 0.0)

    return img_count, min(img_area / page_area, 1.0)


def page_text_metrics(page: fitz.Page) -> Tuple[int, int]:
    """
    Returns (text_chars, words).
    We use "words" output because it correlates well with actual selectable text.
    """
    text = page.get_text("text") or ""
    text_chars = len(text.strip())

    # words() returns list of word tuples, robust across many PDFs
    words = page.get_text("words") or []
    return text_chars, len(words)


def looks_scanned_page(
    text_chars: int,
    words: int,
    img_count: int,
    img_cov: float,
    *,
    min_text_chars: int,
    min_words: int,
    min_img_coverage: float,
    require_image: bool,
) -> bool:
    """
    A 'scanned-like' page generally has:
    - low selectable text, AND
    - meaningful raster image presence (coverage or count)
    """

    low_text = (text_chars < min_text_chars) and (words < min_words)

    if require_image:
        image_present = (img_count > 0) and (img_cov >= min_img_coverage)
    else:
        # allow low-text pages to still be considered scanned-like even if image detection fails
        image_present = (img_cov >= min_img_coverage) or (img_count > 0)

    return low_text and image_present


def analyze_pdf(
    pdf_path: Path,
    raw_root: Path,
    *,
    max_pages: Optional[int],
    min_text_chars: int,
    min_words: int,
    min_img_coverage: float,
    scanned_ratio_threshold: float,
    any_page_mode: bool,
    require_image: bool,
) -> PdfStats:
    try:
        doc = fitz.open(pdf_path)
        total = doc.page_count
        n = total if max_pages is None else min(total, max_pages)

        scanned_like_pages = 0
        sum_text_chars = 0
        sum_words = 0
        sum_img_cov = 0.0
        sum_img_count = 0

        for i in range(n):
            page = doc.load_page(i)

            text_chars, words = page_text_metrics(page)
            img_count, img_cov = page_image_coverage(page)

            sum_text_chars += text_chars
            sum_words += words
            sum_img_cov += img_cov
            sum_img_count += img_count

            if looks_scanned_page(
                text_chars=text_chars,
                words=words,
                img_count=img_count,
                img_cov=img_cov,
                min_text_chars=min_text_chars,
                min_words=min_words,
                min_img_coverage=min_img_coverage,
                require_image=require_image,
            ):
                scanned_like_pages += 1

        doc.close()

        scanned_ratio = (scanned_like_pages / max(n, 1))
        avg_text_chars = sum_text_chars / max(n, 1)
        avg_words = sum_words / max(n, 1)
        avg_img_cov = sum_img_cov / max(n, 1)
        avg_img_count = sum_img_count / max(n, 1)

        if any_page_mode:
            flagged = scanned_like_pages > 0
        else:
            flagged = scanned_ratio >= scanned_ratio_threshold

        return PdfStats(
            pdf=str(pdf_path),
            root=str(raw_root),
            pages_scanned=n,
            pages_total=total,
            scanned_like_pages=scanned_like_pages,
            scanned_like_ratio=scanned_ratio,
            avg_text_chars_per_page=avg_text_chars,
            avg_words_per_page=avg_words,
            avg_image_coverage=avg_img_cov,
            avg_image_count=avg_img_count,
            flagged=flagged,
            error=None,
        )

    except Exception as e:
        # If unreadable/corrupt, flag it so it gets reviewed.
        return PdfStats(
            pdf=str(pdf_path),
            root=str(raw_root),
            pages_scanned=0,
            pages_total=0,
            scanned_like_pages=0,
            scanned_like_ratio=0.0,
            avg_text_chars_per_page=0.0,
            avg_words_per_page=0.0,
            avg_image_coverage=0.0,
            avg_image_count=0.0,
            flagged=True,
            error=str(e),
        )


def iter_pdfs(root: Path) -> List[Path]:
    return [p for p in root.rglob("*.pdf") if p.is_file()]


def write_csv(report_path: Path, stats: List[PdfStats]) -> None:
    safe_mkdir(report_path.parent)
    with report_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(stats[0]).keys()) if stats else [])
        if stats:
            w.writeheader()
            for s in stats:
                w.writerow(asdict(s))


def main():
    ap = argparse.ArgumentParser(
        description="Deep PDF scan to flag scanned-image PDFs (low selectable text + significant image coverage)."
    )

    ap.add_argument("--clinical-raw", default="ABD/Clinical/RAW")
    ap.add_argument("--nonclinical-raw", default="ABD/NonClinical/RAW")
    ap.add_argument("--clinical-flagged", default="ABD/Clinical/Flagged")
    ap.add_argument("--nonclinical-flagged", default="ABD/NonClinical/Flagged")

    ap.add_argument("--preserve-structure", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-pages", type=int, default=None)

    # “Deep” thresholds
    ap.add_argument("--min-text-chars", type=int, default=40,
                    help="Below this AND below min-words => 'low text' (default: 40)")
    ap.add_argument("--min-words", type=int, default=8,
                    help="Below this AND below min-text-chars => 'low text' (default: 8)")
    ap.add_argument("--min-image-coverage", type=float, default=0.20,
                    help="Page image bbox coverage ratio to count as meaningful (default: 0.20)")
    ap.add_argument("--scanned-ratio-threshold", type=float, default=0.50,
                    help="Flag PDF if scanned-like pages/pages >= this (default: 0.50)")
    ap.add_argument("--any-page", action="store_true",
                    help="Flag if ANY scanned-like page is found (more aggressive)")
    ap.add_argument("--require-image", action="store_true",
                    help="Require both low text AND image coverage/count for scanned-like page (reduces false positives)")

    ap.add_argument("--report", default="flagged_report.csv",
                    help="Write CSV report to this path (default: flagged_report.csv)")

    args = ap.parse_args()

    clinical_raw = Path(args.clinical_raw)
    nonclinical_raw = Path(args.nonclinical_raw)
    clinical_flagged = Path(args.clinical_flagged)
    nonclinical_flagged = Path(args.nonclinical_flagged)
    report_path = Path(args.report)

    all_stats: List[PdfStats] = []

    def process_root(raw_root: Path, flagged_root: Path) -> None:
        if not raw_root.exists():
            print(f"[WARN] Not found: {raw_root}")
            return

        pdfs = iter_pdfs(raw_root)
        print(f"\n=== Scanning: {raw_root} (found {len(pdfs)} PDFs) ===")

        flagged_count = 0
        for pdf in pdfs:
            s = analyze_pdf(
                pdf_path=pdf,
                raw_root=raw_root,
                max_pages=args.max_pages,
                min_text_chars=args.min_text_chars,
                min_words=args.min_words,
                min_img_coverage=args.min_image_coverage,
                scanned_ratio_threshold=args.scanned_ratio_threshold,
                any_page_mode=args.any_page,
                require_image=args.require_image,
            )
            all_stats.append(s)

            if s.flagged:
                dest = copy_flagged(
                    pdf_path=pdf,
                    raw_root=raw_root,
                    flagged_root=flagged_root,
                    preserve_structure=args.preserve_structure,
                    dry_run=args.dry_run,
                )
                flagged_count += 1
                err = f" error={s.error}" if s.error else ""
                print(
                    f"[FLAGGED]{err} {pdf} -> {dest} | "
                    f"scanned_pages={s.scanned_like_pages}/{s.pages_scanned} "
                    f"ratio={s.scanned_like_ratio:.2f} "
                    f"avg_words={s.avg_words_per_page:.1f} "
                    f"avg_img_cov={s.avg_image_coverage:.2f}"
                )
            else:
                print(
                    f"[OK]      {pdf} | "
                    f"scanned_pages={s.scanned_like_pages}/{s.pages_scanned} "
                    f"ratio={s.scanned_like_ratio:.2f}"
                )

        print(f"Flagged in {raw_root}: {flagged_count}")

    process_root(clinical_raw, clinical_flagged)
    process_root(nonclinical_raw, nonclinical_flagged)

    # CSV report
    if all_stats:
        write_csv(report_path, all_stats)
        print(f"\nWrote report: {report_path.resolve()}")
    else:
        print("\nNo PDFs scanned; report not written.")


if __name__ == "__main__":
    main()