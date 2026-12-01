"""Run the full Python pipeline. Usage (from the repository root): python python/run_all.py"""
import platform
import runpy
import sys
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import OUT_DIR  # noqa: E402

STEPS = ["01_data_cleaning.py", "02_eda.py", "03_model_training.py",
         "04_evaluation.py", "05_robustness_4class.py"]
for step in STEPS:
    print(f"\n==== Running {step} ====")
    runpy.run_path(str(HERE / step), run_name="__main__")

pkgs = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn", "joblib"]
(OUT_DIR / "environment.txt").write_text(
    f"Python {platform.python_version()} ({platform.platform()})\n"
    + "\n".join(f"{p}=={version(p)}" for p in pkgs) + "\n")
print(f"\nDone. Results are in {OUT_DIR}/tables and {OUT_DIR}/figures.")
