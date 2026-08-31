#!/usr/bin/env python3
"""
COLAB SETUP -- run this once after uploading and unzipping the repo.

It does everything needed to turn this skeleton into a complete,
push-ready repository:

  1. verifies Drive is mounted (mount it in a cell first -- see below)
  2. copies result JSONs, per-sequence stats, and figures out of Drive
  3. copies the patched AMOT sources and diffs them against upstream
  4. regenerates all figures and tables from the JSONs
  5. verifies the repo is complete and nothing oversized slipped in
  6. zips it for download

    from google.colab import drive     # in a notebook cell
    drive.mount('/content/drive')

    !python scripts/colab_setup.py     # then this

No GPU needed. No experiments are re-run -- this only collects and packages
what the notebooks already produced.
"""

import os
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def step(n, title):
    print()
    print("=" * 70)
    print(f"STEP {n}  {title}")
    print("=" * 70)


def run(cmd, optional=False):
    print(f"$ {' '.join(cmd)}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout.rstrip())
    if r.returncode != 0:
        if r.stderr:
            print(r.stderr.rstrip()[-1500:])
        if not optional:
            sys.exit(f"\nFAILED: {' '.join(cmd)}")
        print("  (optional step failed, continuing)")
    return r.returncode == 0


# ---------------------------------------------------------------- 1
step(1, "Check Drive")
# drive.mount() communicates with the Colab kernel over IPython messaging, so
# it CANNOT run from a subprocess (`!python scripts/colab_setup.py`). Mount in
# a notebook cell first; this script only verifies the mount is present.
if not os.path.isdir("/content/drive/MyDrive"):
    sys.exit(
        "\nDrive is not mounted.\n\n"
        "Run this in a NOTEBOOK CELL first (it cannot be done from a script):\n\n"
        "    from google.colab import drive\n"
        "    drive.mount('/content/drive')\n\n"
        "then re-run:  !python scripts/colab_setup.py\n")
print("Drive is mounted.")

if not os.path.isdir("/content/drive/MyDrive/AMOT"):
    sys.exit("\n/content/drive/MyDrive/AMOT not found.\n"
             "This script collects results your notebooks already produced;\n"
             "it needs the Drive folder those notebooks wrote to.\n"
             "If your AMOT folder lives elsewhere, edit AMOT at the top of\n"
             "scripts/populate_from_drive.py and this file.")

# ---------------------------------------------------------------- 2
step(2, "Install requirements")
run([sys.executable, "-m", "pip", "install", "-q",
     "numpy", "matplotlib", "scipy"], optional=True)

# ---------------------------------------------------------------- 3
step(3, "Collect results from Drive")
run([sys.executable, "scripts/populate_from_drive.py"])

# ---------------------------------------------------------------- 4
step(4, "Diff our AMOT changes against upstream")
run(["bash", "scripts/make_patches.sh"], optional=True)

# ---------------------------------------------------------------- 5
step(5, "Regenerate figures and tables")
run([sys.executable, "scripts/reproduce_figures.py"])

# ---------------------------------------------------------------- 6
step(6, "Verify")
problems = []

required = [
    "README.md", "REPRODUCE.md", "ENVIRONMENT.md", "LICENSE",
    "requirements.txt", "references.bib", ".gitignore",
    "ids/scheduler.py", "ids/__init__.py",
    "scripts/reproduce_figures.py", "scripts/populate_from_drive.py",
    "results/README.md", "patches/README.md", "figures/README.md",
]
for f in required:
    if not os.path.exists(os.path.join(ROOT, f)):
        problems.append(f"missing: {f}")

nb = [f for f in os.listdir("notebooks") if f.endswith(".ipynb")]
print(f"notebooks:        {len(nb)}")
if len(nb) < 6:
    problems.append(f"expected 6 notebooks, found {len(nb)}")

js = [f for f in os.listdir("results") if f.endswith(".json")]
print(f"result JSONs:     {len(js)}")
if not any("ids_frontier" in f for f in js):
    problems.append("missing results/ids_frontier.json")
if not any("emo_frontier" in f for f in js):
    problems.append("missing results/emo_frontier.json")

pngs = [f for f in os.listdir("figures") if f.endswith(".png")]
print(f"figures:          {len(pngs)}")
if not pngs:
    problems.append("no figures generated")

patches = [f for f in os.listdir("patches") if f.endswith(".patch")]
print(f"patches:          {len(patches)}")
if not patches:
    print("  (no .patch files -- make_patches.sh needs network access to")
    print("   clone upstream AMOT; generate them later if this failed)")

# oversized / forbidden files
big = []
for dirpath, dirnames, filenames in os.walk(ROOT):
    if ".git" in dirpath:
        continue
    for f in filenames:
        p = os.path.join(dirpath, f)
        sz = os.path.getsize(p)
        if sz > 50e6:
            big.append((os.path.relpath(p, ROOT), sz))
        if f.endswith((".pth", ".pt", ".so")):
            problems.append(f"weights/binary must not be committed: "
                            f"{os.path.relpath(p, ROOT)}")
        if " (1)" in f or " (2)" in f:
            problems.append(f"duplicate file: {os.path.relpath(p, ROOT)}")

if big:
    print("\nfiles over 50 MB (GitHub rejects >100 MB):")
    for p, s in big:
        print(f"  {s/1e6:7.1f} MB  {p}")
        problems.append(f"oversized: {p}")

print()
if problems:
    print("PROBLEMS:")
    for p in problems:
        print(f"  - {p}")
else:
    print("Repository is complete and clean.")

# ---------------------------------------------------------------- 7
step(7, "Package for download")
ZIP = "/content/ids-uav-scheduling.zip"
if os.path.exists(ZIP):
    os.remove(ZIP)

skip_dirs = {".git", "__pycache__", ".ipynb_checkpoints"}
total = 0
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for f in filenames:
            full = os.path.join(dirpath, f)
            if f.endswith((".pth", ".pt", ".so", ".pyc")):
                continue
            rel = os.path.relpath(full, ROOT)
            z.write(full, rel)
            total += os.path.getsize(full)

print(f"staged {total/1e6:.1f} MB -> {os.path.getsize(ZIP)/1e6:.1f} MB zip")

print()
print("=" * 70)
print("NEXT")
print("=" * 70)
print("Download the zip, then locally:")
print()
print("  unzip ids-uav-scheduling.zip -d ids-uav-scheduling")
print("  cd ids-uav-scheduling")
print("  git init && git add -A")
print("  git commit -m 'IDS: per-track deadline scheduling for UAV MOT'")
print("  git branch -M main")
print("  git remote add origin https://github.com/<user>/ids-uav-scheduling.git")
print("  git push -u origin main")
print()
print("Create the repo on GitHub first, with no README (this provides one),")
print("and use a personal access token rather than a password.")

try:
    from google.colab import files
    files.download(ZIP)
except ImportError:
    print(f"\nNot in Colab -- zip is at {ZIP}")
