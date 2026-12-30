"""Reproduce the 702 event 2 and Hermitian probe tables from local archives."""

from pathlib import Path
from scipy.linalg import eigvalsh
import numpy as np, re

base = (
    Path(
        next(
            s.split("=", 1)[1]
            for s in (Path.home() / "hub" / "paths.local")
            .read_text()
            .splitlines()
            if s.startswith("DATA=")
        )
    ).expanduser()
    / "multigrid/wilson_specflow"
)


def pair(t):
    # Follow F2. At 3.922917 the actual shift is 1.4 despite the XML filename.
    shifted = float(t) < 3.927
    folder = (
        base
        / "702_3"
        / ("EvalNormSmall" if shifted else "EvalImNormSmall")
        / (("" if t == "3.950000" else "702_") + "U_smr_" + t)
    )
    ev = np.loadtxt(folder / "eval_cmplx.final")
    vals = ev[:, 0] + 1j * ev[:, 1] + 1.4 * shifted
    idx = np.flatnonzero((vals.real > 1) & (vals.real < 2))
    idx = idx[np.argsort(abs(vals[idx].imag))[:2]]
    idx = (
        idx[np.lexsort((vals[idx].imag, vals[idx].real))]
        if not shifted and float(t) > 3.928
        else idx[np.argsort(vals[idx].imag)]
    )
    x, y = vals[idx]
    assert abs((x + y).imag) < 1e-6 and abs(((x - y) ** 2).imag) < 1e-6
    tag = ("-1.870000" if t == "3.922917" else "-1.400000") if shifted else "0.000000"
    xml = (folder / f"evec_{tag}_overlaps.xml").read_text()

    def gram(k):
        z = xml.split("<" + k + ">")[1].split("</" + k + ">")[0]
        z = np.array(re.findall("<elem>([^<]+)</elem>", z), float).view(complex)
        return z.reshape(round(np.sqrt(z.size)), -1)[np.ix_(idx, idx)]

    M, G = gram("Mdata"), gram("Gdata")
    assert np.max(abs((vals[idx, None].conj() - vals[idx]) * G)) < 1e-6
    assert np.allclose(G, G.conj().T) and np.allclose(M, M.conj().T)
    low, high = eigvalsh(G, M)
    assert -1 <= low < 0 < high <= 1
    return (
        x,
        y,
        low,
        high,
        (G.diagonal() / M.diagonal()).real,
        abs(M[0, 1]) / np.sqrt(np.prod(M.diagonal().real)),
    )


times = [f"{v:.6f}" for v in np.linspace(3.920833333333333, 3.96875, 24)]


def tables():
    rows = []
    for t in times:
        x, y, low, high, chi, r = pair(t)
        q = ((x - y) / 2) ** 2
        roots = (
            f"{x.real:.6f}, {y.real:.6f}"
            if abs(y.imag) < 1e-7
            else "$" + f"{y.real:.6f}\\pm {y.imag:.6f}i$"
        )
        ch = ", ".join(f"{v:+.6f}" if abs(v) >= 0.0000005 else "0" for v in chi)
        rows.append(
            f"| {t} | {roots} | {q.real:+.8f} | {ch} | {r:.6f} | {low:+.6f}, {high:+.6f} |"
        )
    f = np.loadtxt(base / "702/U_smr_3.929167/eval.dat")
    for m in (1.4, 1.40625, 1.4125):
        a = f[np.isclose(f[:, 0], -m, atol=1e-10, rtol=0)]
        rows.append(f"| {m:.5f} | {a[0,1]:.11f} | {-a[0,2]:+.9f} | {a[1,1]:.8f} |")
    return rows


if __name__ == "__main__":
    print("\n".join(tables()))
