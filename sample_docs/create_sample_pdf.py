from pathlib import Path
from pypdf import PdfWriter

out_path = Path(__file__).parent / "fee_rules.pdf"
writer = PdfWriter()
writer.add_blank_page(width=595, height=842)
writer.write(out_path)
print(f"Created placeholder PDF at {out_path} (replace with a text-bearing PDF for extraction tests).")
