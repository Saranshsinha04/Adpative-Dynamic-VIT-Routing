"""
Automated Structural, Numerical, and Scope Integrity Validator for:
  1. Technical_Report_Adaptive_Dynamic_ViT.{docx, pdf}
  2. SRS_Adaptive_Dynamic_ViT.{docx, pdf}

Checks performed:
  - OpenXML .docx archive validity (ZIP integrity, XML parsing of all parts,
    every r:embed image target exists in word/media/).
  - Forbidden out-of-scope application terms check across full extracted text.
  - Presence of all mandatory verified experimental metrics & identifiers.
  - PDF existence, non-empty size, and page count check.
"""

import argparse
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

ROOT = "dynamic_vit_project"

FORBIDDEN_PATTERNS = [
    r"\bwebapp\b",
    r"\bweb\s*app\b",
    r"\bfastapi\b",
    r"\breact\b",
    r"\bvite\b",
    r"\btailwind\b",
    r"\blocalhost\b",
    r"\bmaster_prompt_live_app\b",
    r"\b/predict\b",
    r"\breprocess\b",
    r"\bhttp\s*429\b",
    r"\bgtx\s*1650\b",
]

REPORT_REQUIRED_STRINGS = [
    "80.27%",
    "47.55%",
    "60.10%",
    "88.06%",
    "30.02%",
    "25.93%",
    "76.65%",
    "86.51%",
    "0.4977",
    "86.37%",
    "94.82%",
    "95.72%",
    "61.38%",
    "71.27%",
    "89.86%",
    "87.98%",
    "86.28%",
    "58.70%",
    "Saransh Sinha",
    "Krishna Kumar Maurya",
    "Charanjeet Singh",
    "Saurabh Chauhan",
    "Dr. Vidyanand Mishra",
    "Google_Colab_Dynamic_ViT_CIFAR10.ipynb",
    "Google_Colab_Difficulty_Estimators_50k.ipynb",
    "Google_Colab_Dynamic_ViT_CIFAR100.ipynb",
    "Google_Colab_CIFAR100_Estimators_Benchmark.ipynb",
    "Google_Colab_SKDR_ViT_CIFAR100.ipynb",
    "Google_Colab_SKDR_ViT_PathMNIST224.ipynb",
    "Google_Colab_SKDR_ViT_DermaMNIST224.ipynb",
]

SRS_REQUIRED_STRINGS = [
    "FR-01",
    "FR-15",
    "FR-30",
    "NFR-01",
    "NFR-16",
    "UC-01",
    "UC-06",
    "PFR-01",
    "80.27%",
    "88.06%",
    "94.82%",
    "87.98%",
    "0.4977",
    "Saransh Sinha",
    "Dr. Vidyanand Mishra",
    "Google_Colab_SKDR_ViT_PathMNIST224.ipynb",
    "Google_Colab_SKDR_ViT_DermaMNIST224.ipynb",
]


def validate_docx(docx_path: str, required_strings: list, label: str) -> bool:
    print(f"\n=== Validating {label}: {docx_path} ===")
    if not os.path.exists(docx_path):
        print(f"FAIL: File missing: {docx_path}")
        return False

    size_kb = os.path.getsize(docx_path) / 1024.0
    print(f"File size: {size_kb:.1f} KB")
    ok = True

    with zipfile.ZipFile(docx_path, "r") as zf:
        names = set(zf.namelist())
        required_parts = {
            "[Content_Types].xml",
            "_rels/.rels",
            "word/document.xml",
            "word/styles.xml",
            "word/header1.xml",
            "word/footer1.xml",
            "word/_rels/document.xml.rels",
        }
        missing = required_parts - names
        if missing:
            print(f"FAIL: Missing OOXML parts: {missing}")
            ok = False

        # Parse every XML part
        parsed = {}
        for name in sorted(names):
            if name.endswith(".xml") or name.endswith(".rels"):
                try:
                    parsed[name] = ET.fromstring(zf.read(name))
                except ET.ParseError as e:
                    print(f"FAIL: XML parse error in {name}: {e}")
                    ok = False

        # Verify all image relationships resolve to media files
        rels_root = parsed.get("word/_rels/document.xml.rels")
        doc_root = parsed.get("word/document.xml")
        if rels_root is not None and doc_root is not None:
            rid_to_target = {}
            for rel in rels_root:
                rid_to_target[rel.attrib["Id"]] = rel.attrib["Target"]
            embeds = []
            for elem in doc_root.iter():
                if elem.tag.endswith("}blip"):
                    for k, v in elem.attrib.items():
                        if k.endswith("}embed"):
                            embeds.append(v)
            print(f"Embedded image references: {len(embeds)}")
            for rid in embeds:
                tgt = rid_to_target.get(rid)
                if not tgt or f"word/{tgt}" not in names:
                    print(f"FAIL: Broken image r:embed={rid} -> {tgt}")
                    ok = False

            # Extract full plain text
            all_text = "".join(t.text or "" for t in doc_root.iter() if t.tag.endswith("}t"))
            word_count = len(all_text.split())
            print(f"Extracted word count: {word_count:,}")

            # Forbidden term check
            for pat in FORBIDDEN_PATTERNS:
                matches = re.findall(pat, all_text, flags=re.IGNORECASE)
                if matches:
                    print(f"FAIL: Forbidden term matched `{pat}` ({len(matches)} occurrences): {matches[:3]}")
                    ok = False

            # Unparsed markdown marker check
            stray_backticks = all_text.count("`")
            stray_bold = all_text.count("**")
            if stray_backticks > 0 or stray_bold > 0:
                print(f"FAIL: Unparsed markdown markers detected (backticks={stray_backticks}, bold={stray_bold})")
                ok = False
            else:
                print("PASS: Zero stray markdown markers (` or **) in rendered text.")

            # Required strings check
            missing_strs = [s for s in required_strings if s not in all_text]
            if missing_strs:
                print(f"FAIL: Missing required verified strings: {missing_strs}")
                ok = False
            else:
                print(f"PASS: All {len(required_strings)} required verified metrics/identifiers present.")

    return ok


def validate_pdf(pdf_path: str, label: str) -> bool:
    print(f"=== Validating {label} PDF: {pdf_path} ===")
    if not os.path.exists(pdf_path):
        print(f"FAIL: PDF missing: {pdf_path}")
        return False
    size_kb = os.path.getsize(pdf_path) / 1024.0
    raw = open(pdf_path, "rb").read()
    page_count = len(re.findall(rb"/Type\s*/Page\b", raw))
    has_eof = b"%%EOF" in raw[-1024:]
    print(f"PDF size: {size_kb:.1f} KB | Estimated pages: {page_count} | EOF marker: {has_eof}")
    return size_kb > 50 and page_count >= 10 and has_eof


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["report", "srs", "all"], default="all")
    args = parser.parse_args()

    overall_ok = True
    if args.mode in ("report", "all"):
        overall_ok &= validate_docx(
            os.path.join(ROOT, "Technical_Report_Adaptive_Dynamic_ViT.docx"),
            REPORT_REQUIRED_STRINGS,
            "Technical Report",
        )
        overall_ok &= validate_pdf(
            os.path.join(ROOT, "Technical_Report_Adaptive_Dynamic_ViT.pdf"),
            "Technical Report",
        )

    if args.mode in ("srs", "all"):
        overall_ok &= validate_docx(
            os.path.join(ROOT, "SRS_Adaptive_Dynamic_ViT.docx"),
            SRS_REQUIRED_STRINGS,
            "SRS",
        )
        overall_ok &= validate_pdf(
            os.path.join(ROOT, "SRS_Adaptive_Dynamic_ViT.pdf"),
            "SRS",
        )

    print("\n" + ("VALIDATION PASSED" if overall_ok else "VALIDATION FAILED"))
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
