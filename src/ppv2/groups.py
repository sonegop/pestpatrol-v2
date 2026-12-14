"""Group images that show the same physical trap, so CV folds don't leak."""

from __future__ import annotations

from collections.abc import Iterable


def connected_groups(names: Iterable[str], pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Union-find over duplicate pairs. Returns name -> group id (smallest member name)."""
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {n: find(n) for n in parent}


def smarttrap_week(name: str) -> str:
    """Smart-trap time-lapse frames (YYYYMMDD_HH.jpg): group by ISO week (same trap, near-identical)."""
    import datetime as dt

    d = dt.date(int(name[:4]), int(name[4:6]), int(name[6:8]))
    y, w, _ = d.isocalendar()
    return f"smarttrap_{y}W{w:02d}"
