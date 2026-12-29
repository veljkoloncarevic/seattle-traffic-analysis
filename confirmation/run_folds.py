"""Six two-month test folds using the unmodified pilot code. usage: run_folds.py WORKDIR
Needs data/raw/ and the outputs/ of steps 1-2 (python run_all.py --to 2).
Heavy intermediates go to WORKDIR; probabilities and reports are copied to confirmation/results."""
import importlib.util, os, shutil, sys, time
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
WORK = Path(sys.argv[1]); RES = HERE / "results"; RES.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
os.environ["SRP_OUT_DIR"] = str(WORK / "init")
sys.path.insert(0, str(PILOT))
import config as C
def load(n):
    s = importlib.util.spec_from_file_location("s" + n[:2], PILOT / n); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
t3, t4, t5 = load("03_targets.py"), load("04_forecast.py"), load("05_dependence.py")
t3.gao_resilience = lambda *a: (pd.DataFrame(), pd.DataFrame())     # not needed here

def splitter(k):
    role = {b: "train" for b in range(6)}; role[k] = "test"; role[(k - 1) % 6] = "calib"
    def make(idx, wx):
        ep = pd.read_csv(t3.out("02_rain_episodes.csv"), parse_dates=["start", "end"])
        lab = pd.Series("none", index=idx); bounds = {}
        for b in range(6):
            a = pd.Timestamp(2015, 2 * b + 1, 1); end = a + pd.DateOffset(months=2) - pd.Timedelta(minutes=5); start = a
            if b > 0 and role[b] != role[b - 1]:
                start = a + pd.Timedelta(hours=C.EMBARGO_HOURS)
                hit = ep[(ep.start < start) & (ep.end + pd.Timedelta(hours=C.RAIN_AFFECTED_AFTER_H) >= start)]
                if len(hit): start = hit.end.max() + pd.Timedelta(hours=C.RAIN_AFFECTED_AFTER_H, minutes=5)
            lab[(idx >= start) & (idx <= end)] = role[b]; bounds[f"block{b+1}_{role[b]}"] = [str(start), str(end)]
        return lab, bounds
    return make

for k in [5, 0, 1, 2, 3, 4]:
    t0 = time.time(); C.OUT_DIR = WORK / f"fold{k+1}"; C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in ("02_rain_episodes.csv", "02_weather_5min.pkl", "sensors_keep.json"): shutil.copy(PILOT / "outputs" / f, C.OUT_DIR)
    t3.make_splits = splitter(k)
    t3.main(); t4.main(); t5.main()
    d = RES / f"fold{k+1}"; d.mkdir(exist_ok=True)
    for f in ["03_targets_report.json", "04_point_metrics.csv", "05_residual_dependence.csv"] + [f"05_probs_{h}.csv" for h in C.HORIZONS]: shutil.copy(C.OUT_DIR / f, d)
    for f in C.OUT_DIR.glob("0[34]_*.np*"): f.unlink()
    print(f"FOLD {k+1} DONE {time.time()-t0:.0f}s", flush=True)
