"""Record a trial: chase videos of every depth source on every segment, filed in one folder.

    python scripts/record_trial.py --name persistent-map              # segment A
    python scripts/record_trial.py --name both --segments A B
    python scripts/record_trial.py --name quick --segments A --frames 0:60
    python scripts/record_trial.py --name low --views chase "low chase"

-> out/trials/<YYYY-MM-DD_HHMM>_<name>/
       compare/               side-by-side video + contact sheet per segment/view (all sources)
       lidar/                 lidar-only reference video per segment/view
       mvs/                   camera-only, multi-view stereo (each camera vs its own earlier frames)
       anchored/              camera-only, Metric3D scaled + corrected per camera by MVS
       dav2-small/            camera-only, Depth Anything V2 Small
       metric3d-vit-s-fast/   camera-only, Metric3D v2 ViT-S (live preset)
       3dgs-<name>/           offline per-scene 3DGS (scripts/train_splat.py), if listed in --sources
       timing/                per-run timing tables
       trial.md               commit, settings, encoder, timings, file list
       run.log                full render output

Individual videos are rendered at --size (default 1280x720, CRF 17); comparison tiles are
area-downsampled from them to --compare-size (default 640x360 per tile, CRF 20). H.264 needs
`pip install imageio-ffmpeg`; without it the videos fall back to mp4v (see wlr/video.py).
Each segment/view runs in its own process (scripts/render_recon.py), so GPU memory is freed
between runs.
"""
import argparse
import datetime
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGMENTS = {"A": "data/10526338824408452410_5714_660_5734_660",
            "B": "data/10017090168044687777_6380_000_6400_000"}
SOURCES = ["lidar", "mvs", "anchored", "metric3d-vit-s-fast", "dav2-small"]


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="trial", help="folder suffix")
    ap.add_argument("--segments", nargs="+", default=["A"], help="A, B or data/<segment> paths")
    ap.add_argument("--views", nargs="+", default=["chase"], help='e.g. chase "low chase" top-down')
    ap.add_argument("--sources", nargs="+", default=SOURCES)
    ap.add_argument("--frames", default=None, help="start:stop, e.g. 0:60 for a quick trial")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--compare-size", default="640x360")
    ap.add_argument("--crf", type=int, default=17)
    ap.add_argument("--compare-crf", type=int, default=20)
    ap.add_argument("--no-ego", action="store_true")
    ap.add_argument("--ego-model", default=None)
    ap.add_argument("--out-root", default="out/trials")
    a = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    trial = os.path.join(ROOT, a.out_root, f"{stamp}_{a.name}")
    k = 2
    while os.path.exists(trial):
        trial = os.path.join(ROOT, a.out_root, f"{stamp}_{a.name}_{k}")
        k += 1
    raw = os.path.join(trial, "_raw")
    os.makedirs(raw)
    log = open(os.path.join(trial, "run.log"), "w")

    runs, t_all = [], time.perf_counter()
    for seg in a.segments:
        seg_path = SEGMENTS.get(seg, seg)
        for view in a.views:
            cmd = [sys.executable, "scripts/render_recon.py", "--segment", seg_path, "--view", view,
                   "--sources", *a.sources, "--size", a.size, "--compare-size", a.compare_size,
                   "--crf", str(a.crf), "--compare-crf", str(a.compare_crf), "--out-dir", raw]
            if a.frames:
                cmd += ["--frames", a.frames]
            if a.no_ego:
                cmd += ["--no-ego"]
            if a.ego_model:
                cmd += ["--ego-model", a.ego_model]
            print(f"[{seg} / {view}] rendering ...", flush=True)
            log.write("$ " + " ".join(cmd) + "\n")
            log.flush()
            t0 = time.perf_counter()
            p = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            dt = time.perf_counter() - t0
            if p.returncode:
                print(f"[{seg} / {view}] FAILED (exit {p.returncode}); see {trial}/run.log", flush=True)
                sys.exit(p.returncode)
            print(f"[{seg} / {view}] done in {dt / 60:.1f} min", flush=True)
            runs.append((seg, view, dt))
    log.close()

    # file the outputs: compare/, one folder per source, timing/
    for f in glob.glob(os.path.join(raw, "*")):
        base = os.path.basename(f)
        if base.startswith("recon_compare_"):
            dest = "compare"
        elif base.startswith("recon_timing_"):
            dest = "timing"
        else:
            dest = next((s for s in sorted(a.sources, key=len, reverse=True) if base.startswith(f"recon_{s}_")),
                        "other")
        os.makedirs(os.path.join(trial, dest), exist_ok=True)
        shutil.move(f, os.path.join(trial, dest, base))
    os.rmdir(raw)

    encoder = "unknown"
    for line in open(os.path.join(trial, "run.log")):
        if line.startswith("encoder:"):
            encoder = line.split(":", 1)[1].strip()
    dirty = " (uncommitted changes)" if git("status", "--porcelain", "--untracked-files=no") else ""
    md = [f"# Trial {os.path.basename(trial)}", "",
          f"- **commit:** `{git('rev-parse', '--short', 'HEAD')}`{dirty} {git('log', '-1', '--format=%s')}",
          f"- **command:** `python scripts/record_trial.py {' '.join(sys.argv[1:])}`",
          f"- **segments:** {', '.join(f'{s} ({SEGMENTS.get(s, s)})' for s in a.segments)}",
          f"- **views:** {', '.join(a.views)} | **frames:** {a.frames or 'all'}",
          f"- **sources:** {', '.join(a.sources)} | **ego model:** "
          f"{'off' if a.no_ego else (a.ego_model or 'procedural I-PACE')}",
          f"- **video:** {encoder}; individual {a.size} (CRF {a.crf}), compare {a.compare_size} per tile "
          f"(CRF {a.compare_crf})" + ("" if encoder == "h264" else " — CRF ignored without imageio-ffmpeg"),
          f"- **wall time:** {(time.perf_counter() - t_all) / 60:.1f} min "
          f"({', '.join(f'{s}/{v} {dt / 60:.1f}' for s, v, dt in runs)})", ""]
    for t in sorted(glob.glob(os.path.join(trial, "timing", "*.md"))):
        md += [f"## {os.path.basename(t)[len('recon_timing_'):-3]}", "", open(t).read().strip(), ""]
    md += ["## Files", ""]
    for d in sorted(os.listdir(trial)):
        if os.path.isdir(os.path.join(trial, d)):
            for f in sorted(os.listdir(os.path.join(trial, d))):
                mb = os.path.getsize(os.path.join(trial, d, f)) / 1e6
                md.append(f"- `{d}/{f}` ({mb:.1f} MB)")
    open(os.path.join(trial, "trial.md"), "w").write("\n".join(md) + "\n")
    print(f"wrote {trial}")


if __name__ == "__main__":
    main()
