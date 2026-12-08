"""Reproduce every result, table, figure and the saved model in order.

    python run_all.py            (about 12-15 minutes on a 2-core laptop;
                                  06_exp_tuning.py is the slow step)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["01_eda.py", "02_verify_knn.py", "03_compare_models.py", "04_exp_scaling.py",
         "05_exp_features.py", "06_exp_tuning.py", "07_threshold_and_test.py",
         "08_exp_robustness.py"]

for s in STEPS:
    t0 = time.time()
    print(f"\n=== {s} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True, cwd=ROOT)
    print(f"--- {s} finished in {time.time() - t0:.0f}s", flush=True)
print("\nAll done. Start the app with:  streamlit run app/app.py")
