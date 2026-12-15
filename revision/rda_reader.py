"""Minimal reader for R .rda/.RData files holding simple data frames.

Handles XDR (format 'X') serialisation version 2/3 with numeric, integer,
logical, character vectors, lists, attributes and compact intseq ALTREP.
Enough for the CASdatasets / evir / ReIns data frames used in the paper.
"""
import bz2, gzip, lzma, struct
import numpy as np

NA_INT = -2147483648


class _R:
    def __init__(self, b):
        self.b, self.i, self.refs = b, 0, []

    def int(self):
        v = struct.unpack(">i", self.b[self.i:self.i + 4])[0]; self.i += 4; return v

    def dbl(self, n):
        v = np.frombuffer(self.b, ">f8", n, self.i).astype(float); self.i += 8 * n; return v

    def ints(self, n):
        v = np.frombuffer(self.b, ">i4", n, self.i).astype(np.int64); self.i += 4 * n; return v

    def item(self):
        flags = self.int()
        typ = flags & 0xFF
        has_attr = bool(flags & (1 << 9)); has_tag = bool(flags & (1 << 10))
        if typ == 254:  # NILVALUE
            return None
        if typ == 255:  # REFSXP
            idx = flags >> 8
            if idx == 0:
                idx = self.int()
            return self.refs[idx - 1]
        if typ in (242, 251, 252, 253):  # empty env, missing arg, base env, global env
            return None
        if typ == 1:  # SYMSXP
            name = self.item(); self.refs.append(name); return name
        if typ == 9:  # CHARSXP
            n = self.int()
            if n == -1:
                return None
            s = self.b[self.i:self.i + n].decode("utf-8", "replace"); self.i += n; return s
        if typ in (2, 6):  # LISTSXP / LANGSXP: pairlist
            out = {}
            attr = self.item() if has_attr else None
            tag = self.item() if has_tag else None
            car = self.item(); cdr = self.item()
            out[tag] = car
            if isinstance(cdr, dict):
                out.update(cdr)
            return out
        if typ == 238:  # ALTREP
            info = self.item(); state = self.item(); attr = self.item()
            cls = info.get(None) if isinstance(info, dict) else info
            # compact_intseq: state = c(n, start, step)
            if isinstance(state, np.ndarray) and len(state) == 3:
                n, start, step = state
                return np.arange(int(start), int(start) + int(n) * int(step), int(step))
            return state
        if typ in (10, 13):  # LGLSXP / INTSXP
            n = self.int(); v = self.ints(n).astype(float); v[v == NA_INT] = np.nan
            obj = v
        elif typ == 14:  # REALSXP
            n = self.int(); obj = self.dbl(n)
        elif typ == 16:  # STRSXP
            n = self.int(); obj = np.array([self.item() for _ in range(n)], dtype=object)
        elif typ in (19, 20):  # VECSXP / EXPRSXP
            n = self.int(); obj = [self.item() for _ in range(n)]
        elif typ == 4:  # ENVSXP (should not appear in data frames)
            raise ValueError("environment not supported")
        else:
            raise ValueError(f"unsupported SEXP type {typ} at {self.i}")
        if has_attr:
            attrs = self.item()
            return {"__value__": obj, "__attr__": attrs}
        return obj


def _open(path):
    raw = open(path, "rb").read()
    for dec in (gzip.decompress, bz2.decompress, lzma.decompress):
        try:
            return dec(raw)
        except Exception:
            pass
    return raw


def read_rda(path):
    import pandas as pd
    b = _open(path)
    assert b[:5] in (b"RDX2\n", b"RDX3\n"), b[:5]
    r = _R(b[5:])
    assert r.b[:2] == b"X\n"; r.i = 2
    version = r.int(); r.int(); r.int()
    if version == 3:
        n = r.int(); r.i += n
    top = r.item()  # pairlist name -> object
    out = {}
    for name, obj in top.items():
        if isinstance(obj, dict) and "__attr__" in obj:
            attrs = obj["__attr__"]; cols = attrs.get("names")
            vals = obj["__value__"]
            if isinstance(vals, list) and cols is not None:
                data = {}
                for c, v in zip(cols, vals):
                    if isinstance(v, dict):  # factor or Date
                        a = v["__attr__"]; vv = v["__value__"]
                        if "levels" in a and a["levels"] is not None:
                            lev = a["levels"]; vv = np.array([lev[int(x) - 1] if np.isfinite(x) else None for x in vv], dtype=object)
                        elif "class" in a and a["class"] is not None and "Date" in list(a["class"]):
                            vv = pd.to_datetime(vv, unit="D", origin="1970-01-01")
                        data[c] = vv
                    else:
                        data[c] = v
                out[name] = pd.DataFrame(data)
                continue
            out[name] = obj
        else:
            out[name] = obj
    return out
