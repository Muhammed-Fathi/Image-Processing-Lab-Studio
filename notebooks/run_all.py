"""Execute all six notebooks against the repository images, without changing sources."""
from pathlib import Path
import tempfile
import nbformat
from nbclient import NotebookClient

folder = Path(__file__).resolve().parent
out = Path(tempfile.mkdtemp(prefix="final-lab-executed-"))
paths = sorted(folder.glob("Lab_*.ipynb"))
assert len(paths) == 6, f"Expected 6 notebooks; found {len(paths)}"
for path in paths:
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    NotebookClient(nb, timeout=300, kernel_name="python3",
                   resources={"metadata": {"path": str(folder)}}).execute()
    nbformat.write(nb, out / path.name)
    print("PASS:", path.name, flush=True)
print("6/6 notebooks executed. Open output copies:", out)
