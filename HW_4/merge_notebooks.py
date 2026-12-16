"""Merge the per-problem notebooks back into one: python merge_notebooks.py

Takes all of Assignment_4_P1.ipynb, then from P2-P5 everything from the
"# Problem N" heading onwards (the repeated setup above it is dropped).
Writes Assignment_4_merged.ipynb. The inputs and Assignment_4.ipynb are not touched.
"""
import json
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = "Assignment_4_merged.ipynb"


def load(n):
    return json.loads((HERE / f"Assignment_4_P{n}.ipynb").read_text(encoding="utf-8"))


def text(cell):
    return "".join(cell["source"])


merged = load(1)
for cell in merged["cells"]:
    if cell["cell_type"] == "markdown":  # point the Colab badge at the merged file
        cell["source"] = text(cell).replace("Assignment_4_P1.ipynb", OUT).splitlines(True)

for n in range(2, 6):
    cells = load(n)["cells"]
    start = next((i for i, c in enumerate(cells)
                  if c["cell_type"] == "markdown" and text(c).startswith(f"# Problem {n}")), None)
    if start is None:
        raise SystemExit(f'Assignment_4_P{n}.ipynb: no cell starts with "# Problem {n}", nothing written.')
    merged["cells"] += cells[start:]

# Colab can drop cell ids; the notebook format wants unique ones
seen = set()
for cell in merged["cells"]:
    if not cell.get("id") or cell["id"] in seen:
        cell["id"] = uuid.uuid4().hex[:8]
    seen.add(cell["id"])
merged["nbformat"], merged["nbformat_minor"] = 4, 5
merged["metadata"].pop("widgets", None)  # leftover Colab widget state breaks GitHub's preview

with open(HERE / OUT, "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(merged, indent=1, ensure_ascii=False) + "\n")
print(f"Wrote {OUT} ({len(merged['cells'])} cells)")
