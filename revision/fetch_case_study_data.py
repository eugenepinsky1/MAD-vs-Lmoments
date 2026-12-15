#!/usr/bin/env python3
"""Download the public case-study data and write them to data/processed/*.csv.

Sources (GitHub mirrors of the R data packages):
  * Danish fire 1980-1990:  CASdatasets::danishuni  (same 2,167 losses as evir::danish)
  * Norwegian fire 1972-1992: CASdatasets::norfire  (nominal and 2012-indexed kNOK)
  * Secura Re 1988-2001:    ReIns::secura          (automobile XL claims > 1.2 MEUR)

Usage:  python fetch_case_study_data.py [outdir]
"""
import os, sys, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rda_reader import read_rda

REPOS = {
    "CASdatasets": "https://github.com/dutangc/CASdatasets.git",
    "ReIns": "https://github.com/cran/ReIns.git",
}


def main(outdir="data/processed"):
    os.makedirs(outdir, exist_ok=True)
    tmp = tempfile.mkdtemp()
    for name, url in REPOS.items():
        subprocess.run(["git", "clone", "-q", "--depth", "1", url, os.path.join(tmp, name)], check=True)
    cas = os.path.join(tmp, "CASdatasets", "pkg", "data")
    if not os.path.isdir(cas):
        cas = os.path.join(tmp, "CASdatasets", "data")
    read_rda(os.path.join(cas, "danishuni.rda"))["danishuni"].to_csv(os.path.join(outdir, "danish_fire.csv"), index=False)
    read_rda(os.path.join(cas, "norfire.rda"))["norfire"].to_csv(os.path.join(outdir, "norwegian_fire.csv"), index=False)
    read_rda(os.path.join(tmp, "ReIns", "data", "secura.RData"))["secura"].to_csv(os.path.join(outdir, "secura_re.csv"), index=False)
    print("wrote", sorted(os.listdir(outdir)))


if __name__ == "__main__":
    main(*sys.argv[1:])
