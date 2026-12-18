"""Static checks that do not need the raw datasets or heavy model files."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "app.py",
    "requirements.txt",
    "README.md",
    "COURSE_ALIGNMENT.md",
    "powerbi/dashboard_guide.md",
    "powerbi/measures.dax",
    "notebooks/01_EDA_M5.ipynb",
    "notebooks/02_EDA_Fruits.ipynb",
    "notebooks/03_ML_M5.ipynb",
    "notebooks/04_DL_Fruits.ipynb",
]

for relative in REQUIRED:
    path = ROOT / relative
    assert path.exists(), f"Missing required file: {relative}"

for relative in ["app.py", "scripts/validate_project.py"]:
    path = ROOT / relative
    compile(path.read_text(), str(path), "exec")

for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4, f"Unexpected notebook format: {path.name}"
    cells = notebook["cells"]
    code_cells = 0
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        code_cells += 1
        assert index > 0 and cells[index - 1]["cell_type"] == "markdown", (
            f"{path.name} code cell {index} needs a preceding markdown explanation"
        )
        source = "".join(cell["source"])
        compile(source, f"{path.name}:cell_{index}", "exec")
    print(f"{path.name}: {code_cells} code cells compiled")

page_count = sum(
    line.startswith("## Page ")
    for line in (ROOT / "powerbi" / "dashboard_guide.md").read_text().splitlines()
)
assert page_count == 4, f"Power BI guide must have exactly four pages, found {page_count}"

for path in (ROOT / "data").iterdir():
    assert path.name == "README.md", f"Raw data must not be stored in data/: {path.name}"

print(f"Power BI pages: {page_count}")
print("Static project validation passed.")
