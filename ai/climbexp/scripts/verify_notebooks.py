"""Execute each notebook with this Python environment and export PNG previews."""
from pathlib import Path
import base64
import os
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run notebooks top to bottom; save executed outputs and inspectable previews."""
    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime)
    os.environ["IPYTHONDIR"] = str(runtime / "ipython")
    os.environ["MPLCONFIGDIR"] = str(runtime / "matplotlib")
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        client = NotebookClient(notebook, timeout=300, km=manager, resources={"metadata": {"path": str(ROOT)}})
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        nbformat.write(notebook, path)
        for index, cell in enumerate(notebook.cells):
            for output in cell.get("outputs", []):
                encoded = output.get("data", {}).get("image/png")
                if encoded:
                    (runtime / f"{path.stem}-{index}.png").write_bytes(base64.b64decode(encoded))
        print(f"Executed and validated: {path.name}")


if __name__ == "__main__":
    main()
