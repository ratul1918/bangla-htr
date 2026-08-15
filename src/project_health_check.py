"""
Comprehensive Project Health Check for Bangla-HTR.
Evaluates Python version, third-party dependencies, project module imports,
directory paths, and hardware acceleration status.
"""

import importlib
import platform
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Required Third-Party Packages
REQUIRED_PACKAGES = [
    "ipykernel",
    "jupyterlab",
    "matplotlib",
    "numpy",
    "pandas",
    "PIL",
    "pytest",
    "regex",
    "seaborn",
    "tqdm",
    "torch",
    "torchvision",
    "yaml",
]

# Required Source Modules
REQUIRED_SRC_MODULES = [
    "src.config",
    "src.device",
    "src.prepare_dataset",
    "src.preprocessing",
    "src.vocabulary",
    "src.dataset",
    "src.model",
    "src.losses",
    "src.decoder",
    "src.metrics",
    "src.train",
    "src.evaluate",
    "src.inference",
    "src.error_analysis"
]

# Required Directories
REQUIRED_DIRS = [
    PROJECT_ROOT / "data",
    PROJECT_ROOT / "data" / "metadata",
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "notebooks",
    PROJECT_ROOT / "checkpoints",
    PROJECT_ROOT / "outputs",
    PROJECT_ROOT / "outputs" / "plots",
    PROJECT_ROOT / "outputs" / "predictions"
]

def run_project_health_check():
    print("="*65)
    print("               BANGLA-HTR PROJECT HEALTH CHECK                ")
    print("="*65)

    # 1. Environment Check
    env_status = "PASS" if (3, 10) <= sys.version_info[:2] < (3, 15) else "FAIL"
    print(f"  [1] Environment Status   : {env_status} (Python {sys.version.split()[0]} on {platform.system()} {platform.machine()})")

    # 2. Dependencies Check
    missing_deps = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing_deps.append(pkg)

    deps_status = "PASS" if len(missing_deps) == 0 else "FAIL"
    print(f"  [2] Dependencies Status  : {deps_status}" + (f" (Missing: {missing_deps})" if missing_deps else ""))

    # 3. Imports Check
    failed_imports = []
    for mod in REQUIRED_SRC_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as e:
            failed_imports.append((mod, str(e)))

    imports_status = "PASS" if len(failed_imports) == 0 else "FAIL"
    print(f"  [3] Source Imports Status: {imports_status}" + (f" (Failed: {[f[0] for f in failed_imports]})" if failed_imports else ""))

    # 4. Project Paths Check
    missing_dirs = [str(d.relative_to(PROJECT_ROOT)) for d in REQUIRED_DIRS if not d.exists()]
    paths_status = "PASS" if len(missing_dirs) == 0 else "FAIL"
    print(f"  [4] Project Paths Status : {paths_status}" + (f" (Missing: {missing_dirs})" if missing_dirs else ""))

    # 5. Hardware acceleration check (CUDA is the primary supported target).
    try:
        import torch
        mps_status = torch.backends.mps.is_available()
        cuda_status = torch.cuda.is_available()
        accelerator = "CUDA" if cuda_status else ("MPS" if mps_status else "CPU")
    except Exception:
        mps_status = False
        cuda_status = False
        accelerator = "CPU"

    print(f"  [5] Accelerator: {accelerator} (CUDA: {cuda_status}, Apple MPS: {mps_status})")

    overall_status = "PASS" if (env_status == "PASS" and deps_status == "PASS" and imports_status == "PASS" and paths_status == "PASS") else "FAIL"

    print("\n" + "="*65)
    print("                    PROJECT HEALTH CHECK REPORT                    ")
    print("="*65)
    print(f"  Environment  : {env_status}")
    print(f"  Dependencies : {deps_status}")
    print(f"  Imports      : {imports_status}")
    print(f"  Project paths: {paths_status}")
    print(f"  Accelerator  : {accelerator}")
    print("="*65)
    print(f"  OVERALL      : {overall_status}")
    print("="*65)

    return overall_status

if __name__ == "__main__":
    raise SystemExit(0 if run_project_health_check() == "PASS" else 1)
