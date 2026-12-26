"""Build colab_studio_launcher.py and LTX25_Vercel_Studio.ipynb from studio_src/."""
import ast
import json
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent


def read(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


def build() -> None:
    worker, ui = read("worker.py"), read("ui.html")
    assert "'''" not in worker and '"""' not in ui, "these would end the embedding string early"
    code = read("server.py").replace("@@WORKER@@", "r'''" + worker + "'''").replace("@@UI@@", 'r"""' + ui + '"""')
    ast.parse(code)
    ast.parse(worker)
    (ROOT / "colab_studio_launcher.py").write_text(code, encoding="utf-8", newline="\n")

    cells = []
    for i, part in enumerate(read("notebook_cells.txt").split("\n#%% ")[1:]):
        kind, _, body = part.partition("\n")
        body = body.strip("\n").replace("@@LAUNCHER@@", code.rstrip("\n"))
        cell = {"cell_type": kind.strip().split()[0], "id": f"studio-{i}", "metadata": {}, "source": body.splitlines(keepends=True)}
        if cell["cell_type"] == "code":
            cell.update({"execution_count": None, "outputs": []})
            cell["metadata"] = {"cellView": "form"}
            if not body.startswith("%%"):
                ast.parse(body)
        cells.append(cell)
    nb = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"colab": {"provenance": [], "gpuType": "L4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}, "accelerator": "GPU"},
    }
    (ROOT / "LTX25_Vercel_Studio.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(f"Built launcher ({len(code) // 1024} KB) and notebook ({len(cells)} cells)")


if __name__ == "__main__":
    build()
