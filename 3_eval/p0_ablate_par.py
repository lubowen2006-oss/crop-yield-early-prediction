# -*- coding: utf-8 -*-
# --- public-release bootstrap: repo-root on sys.path + shared paths ---
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_ROOT, PROC_DIR, WORK_ROOT, OUT_DIR, TEMP_DIR  # noqa: E402
# --- end bootstrap ---
"""
P0-2 模态消融扩三作物：2 路并行调度（GPU 显存占用低，并行提速）
  跳过已产出 json 的任务，主锚点 lead=8
  Split-S 五组(full,r,m,s,rm) + Split-T 四组(full,r,m,s) × 4 配置 = 36
"""
import os, subprocess, time, threading
from concurrent.futures import ThreadPoolExecutor

TEMP = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(TEMP, "..", "output"))
PY = sys.executable
QUEUE_LOG = os.path.join(TEMP, "log_abl_par.txt")
LEAD = 8
WORKERS = 2

CONFIGS = [
    ("brazil_corn", "first", os.path.join(DATA_ROOT, "processed", "m3wf2_brazil_corn"), "season_flag_brazil_corn.csv", 21),
    ("brazil_corn", "second", os.path.join(DATA_ROOT, "processed", "m3wf2_brazil_corn"), "season_flag_brazil_corn.csv", 35),
    ("brazil_soybean", "all", os.path.join(DATA_ROOT, "processed", "m3wf2_brazil_soybean"), "", 15),
    ("argentina_corn", "all", os.path.join(DATA_ROOT, "processed", "m3wf2_argentina_corn"), "", 22),
]
PLAN = [("split_t", ("full", "r", "m", "s")), ("split_s", ("full", "r", "m", "s", "rm"))]

tasks = []
for proto, drops in PLAN:
    for crop, grp, data, season, H in CONFIGS:
        for dp in drops:
            jp = os.path.join(OUT, f"m4pxv2abl_{crop}_{grp}_{proto}_H{H}_{dp}_L{LEAD}.json")
            if os.path.exists(jp):
                continue
            argv = ["m4px_ablate2.py", "--data", data, "--crop", crop, "--group", grp,
                    "--protocol", proto, "--drop", dp, "--lead", str(LEAD),
                    "--epochs", "30", "--seeds", "43,44,45"]
            if season:
                argv += ["--season_csv", season]
            tasks.append((f"abl_{crop}_{grp}_{proto}_{dp}", argv))

lock = threading.Lock()
ql = open(QUEUE_LOG, "w", encoding="utf-8")
ql.write(f"parallel queue start {time.strftime('%Y-%m-%d %H:%M:%S')}  todo={len(tasks)} workers={WORKERS}\n")
ql.flush()
done = [0]


def run(item):
    name, argv = item
    lp = os.path.join(TEMP, f"log_{name}.txt")
    t0 = time.time()
    with lock:
        ql.write(f"START {name} {time.strftime('%H:%M:%S')}\n"); ql.flush()
    with open(lp, "w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.call([PY] + argv, cwd=TEMP, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    with lock:
        done[0] += 1
        ql.write(f"END {name} rc={rc} {dt/60:.1f}min [{done[0]}/{len(tasks)}] {time.strftime('%H:%M:%S')}\n")
        ql.flush()


if tasks:
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        list(ex.map(run, tasks))
ql.write(f"parallel queue done {time.strftime('%Y-%m-%d %H:%M:%S')}\n"); ql.close()
print("ALL DONE")
