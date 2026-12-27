"""Map uploaded FinBase PDFs to sample_1.pdf..sample_6.pdf by Document Code and audit them."""
import glob
import hashlib
import os
import re
import shutil
import fitz

UPLOADED_DIR = r"C:\Users\Mohith Kumar Vemuri\.gemini\antigravity\brain\8ad85514-6245-42e4-9537-a60f2644c102\.user_uploaded"
DATA_DIR = r"C:\Users\Mohith Kumar Vemuri\.gemini\antigravity\scratch\finbase-ai\backend\data"

CODE_TO_SAMPLE = {
    "FB-POL-FDW-2026-V3": ("sample_1.pdf", 25, "fixed_deposits_wealth"),
    "FB-SOP-PAY-2026-V4": ("sample_2.pdf", 25, "payments_upi"),
    "FB-POL-CC-2026-V5": ("sample_3.pdf", 26, "credit_cards"),
    "FB-POL-SAV-2026-V3": ("sample_4.pdf", 25, "savings_banking"),
    "FB-POL-PL-2026-V4": ("sample_5.pdf", 26, "personal_loans"),
    "FB-POL-KYC-SEC-2026-V5": ("sample_6.pdf", 25, "kyc_security"),
}


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    pdfs = sorted(glob.glob(os.path.join(UPLOADED_DIR, "*.pdf")))
    total_pages = 0
    total_faqs = 0
    matched = set()

    for path in pdfs:
        doc = fitz.open(path)
        p1_text = doc[0].get_text("text")
        m = re.search(r"Document Code:\s*([A-Z0-9-]+)", p1_text)
        if not m:
            continue
        code = m.group(1)
        if code not in CODE_TO_SAMPLE:
            continue
        target_name, exp_pages, category = CODE_TO_SAMPLE[code]
        assert len(doc) == exp_pages, f"{target_name}: expected {exp_pages}, got {len(doc)}"
        target_path = os.path.join(DATA_DIR, target_name)
        shutil.copy2(path, target_path)

        sha = hashlib.sha256(open(target_path, "rb").read()).hexdigest()
        faq_ids = set()
        for page in doc:
            txt = page.get_text("text")
            for qm in re.finditer(r"\b(Q\d{3}):", txt):
                faq_ids.add(qm.group(1))
        total_pages += len(doc)
        total_faqs += len(faq_ids)
        matched.add(target_name)
        print(f"{target_name} | code={code} | cat={category} | pages={len(doc)} | faqs={len(faq_ids)} | sha256={sha[:16]}...")

    assert len(matched) == 6, f"Expected 6 PDFs, matched {len(matched)}"
    print(f"TOTAL: 6 PDFs, {total_pages} pages, {total_faqs} FAQ IDs")


if __name__ == "__main__":
    main()
