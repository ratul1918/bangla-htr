"""
Executes 05_model_training.ipynb sequentially, updates cell outputs/execution_counts,
and saves the completed research notebook file after each cell.
"""

import sys
import json
import traceback
import warnings
from io import StringIO
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "05_model_training.ipynb"

def run_notebook():
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f"Notebook not found at {NOTEBOOK_PATH}")

    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb_data = json.load(f)

    sys.stderr.write("=" * 60 + "\n")
    sys.stderr.write(f"EXECUTING NOTEBOOK: {NOTEBOOK_PATH.name}\n")
    sys.stderr.write(f"Total cells: {len(nb_data['cells'])}\n")
    sys.stderr.write("=" * 60 + "\n")

    def custom_display(obj):
        if hasattr(obj, "to_string"):
            sys.stdout.write(obj.to_string() + "\n")
        else:
            sys.stdout.write(str(obj) + "\n")

    # Shared global context for cell execution
    exec_globals = {
        "__name__": "__main__",
        "__file__": str(NOTEBOOK_PATH),
        "display": custom_display
    }

    code_exec_counter = 0

    for idx, cell in enumerate(nb_data["cells"]):
        if cell["cell_type"] != "code":
            continue

        code_exec_counter += 1
        cell["execution_count"] = code_exec_counter
        code = "".join(cell["source"])

        sys.stderr.write(f"\n--- [CELL {idx+1}/{len(nb_data['cells'])} | Code #{code_exec_counter}] ---\n")
        
        captured_out = StringIO()

        try:
            with redirect_stdout(captured_out):
                exec(code, exec_globals)
            
            out_str = captured_out.getvalue()
            if out_str:
                sys.stderr.write(out_str[:300] + ("\n... [truncated for stderr log]" if len(out_str) > 300 else "\n"))
                
            cell["outputs"] = [{
                "output_type": "stream",
                "name": "stdout",
                "text": out_str.splitlines(keepends=True)
            }]
        except Exception as e:
            err_msg = traceback.format_exc()
            sys.stderr.write(f"ERROR in Cell {idx+1}:\n{err_msg}\n")
            cell["outputs"] = [{
                "output_type": "error",
                "ename": type(e).__name__,
                "evalue": str(e),
                "traceback": err_msg.splitlines(keepends=True)
            }]
            with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
                json.dump(nb_data, f, indent=2, ensure_ascii=False)
            raise e

        # Save notebook state after each cell
        with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
            json.dump(nb_data, f, indent=2, ensure_ascii=False)

    sys.stderr.write("\n" + "=" * 60 + "\n")
    sys.stderr.write(f"NOTEBOOK EXECUTION COMPLETE: {NOTEBOOK_PATH.name}\n")
    sys.stderr.write("=" * 60 + "\n")

if __name__ == "__main__":
    run_notebook()
