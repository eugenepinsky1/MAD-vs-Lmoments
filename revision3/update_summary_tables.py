"""Round 3: refresh Tables mc-wins, mc-under, mc-perpayment, mc-extended,
appA and Panels A-B of mc-fixes from the regenerated LaTeX of
mc_new_tables.py, cell by cell; changed cells are wrapped in \\ZRev.
Usage: python update_summary_tables.py MAIN_TEX TABLE_DIR"""
import re, sys
tex_path, tdir = sys.argv[1], sys.argv[2]
s = open(tex_path).read()
def rows(t):
    return [l for l in t.split("\n") if "&" in l and l.strip().endswith("\\\\") and "\\multicolumn" not in l and "Censoring &" not in l]
def cells(l):
    return [c.strip() for c in l.strip()[:-2].split(" & ")]
total = 0
for lab, fn in (("tab:mc-wins", "tab_mc_wins.tex"), ("tab:mc-under", "tab_mc_under.tex"), ("tab:mc-perpayment", "tab_mc_perpayment.tex"),
                ("tab:mc-extended", "tab_mc_extended.tex"), ("tab:appA", "tab_appA.tex"), ("tab:mc-fixes", "tab_mc_fixes.tex")):
    new = open(f"{tdir}/{fn}").read()
    i = s.index("\\label{" + lab + "}"); a = s.rindex("\\begin{table}", 0, i); b = s.index("\\end{table}", i)
    old = s[a:b]
    ro = [l for l in rows(old) if "ZRev" not in l or lab != "tab:mc-fixes"]
    rn = rows(new)
    ro = ro[:len(rn)]
    assert len(ro) == len(rn), (lab, len(ro), len(rn))
    newold = old; n = 0
    for lo, ln in zip(ro, rn):
        co, cn = cells(lo), cells(ln)
        if len(co) != len(cn):
            raise SystemExit(f"{lab}: column mismatch in {lo[:60]}")
        out = []
        for x, y in zip(co, cn):
            if re.sub(r"^\\ZRev\{(.*)\}$", r"\1", x) == y: out.append(x)
            else: out.append("\\ZRev{" + y + "}"); n += 1
        if out != co:
            newold = newold.replace(lo, " & ".join(out) + " \\\\", 1)
    s = s[:a] + newold + s[b:]; total += n
    print(lab, "cells changed:", n)
open(tex_path, "w").write(s); print("total", total)
