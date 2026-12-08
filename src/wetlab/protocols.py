"""Versioned protocols, master-mix scaling and ELN entries.

Protocols are stored as plain JSON (similar in spirit to a protocols.io
export: a title, a version and ordered steps) so they can be diffed in
git. From a protocol plus the samples run, this module writes a Markdown
experiment entry that can be pasted into an ELN (eLabFTW, RSpace,
SciNote and Benchling all accept Markdown or rich-text paste).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class Reagent:
    name: str
    per_reaction_ul: float
    stock: str = ""


@dataclass
class Protocol:
    title: str
    version: str
    steps: list[str]
    master_mix: list[Reagent] = field(default_factory=list)
    mix_volume_ul: float | None = None
    source: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "Protocol":
        d = json.loads(Path(path).read_text())
        mm = [Reagent(**r) for r in d.pop("master_mix", [])]
        p = cls(master_mix=mm, **d)
        p.validate()
        return p

    def validate(self) -> None:
        if not self.steps:
            raise ValueError("protocol has no steps")
        if self.master_mix and self.mix_volume_ul is not None:
            total = sum(r.per_reaction_ul for r in self.master_mix)
            if not math.isclose(total, self.mix_volume_ul, rel_tol=1e-6):
                raise ValueError(f"master mix sums to {total} µL, "
                                 f"protocol says {self.mix_volume_ul} µL")


def master_mix_table(protocol: Protocol, n_reactions: int, overage: float = 0.10) -> pd.DataFrame:
    """Scale a master mix for ``n_reactions`` with a pipetting overage (default 10 %).

    >>> p = Protocol("x", "1", ["mix"], [Reagent("water", 5.0), Reagent("buffer", 5.0)], 10.0)
    >>> master_mix_table(p, 10)["total_ul"].tolist()
    [55.0, 55.0, 110.0]
    """
    if n_reactions < 1:
        raise ValueError("n_reactions must be >= 1")
    n_eff = n_reactions * (1 + overage)
    rows = [{"reagent": r.name, "stock": r.stock, "per_reaction_ul": r.per_reaction_ul,
             "total_ul": round(r.per_reaction_ul * n_eff, 2)} for r in protocol.master_mix]
    df = pd.DataFrame(rows)
    total = {"reagent": "TOTAL", "stock": "", "per_reaction_ul": df["per_reaction_ul"].sum(),
             "total_ul": round(df["total_ul"].sum(), 2)}
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


def eln_entry(protocol: Protocol, title: str, on_date: str, operator: str,
              samples: pd.DataFrame, n_reactions: int | None = None,
              results: dict[str, str] | None = None, notes: str = "") -> str:
    """Render a Markdown ELN entry: aim, protocol version, samples, master mix, results."""
    lines = [f"# {title}", "",
             f"- **Date:** {on_date}",
             f"- **Operator:** {operator}",
             f"- **Protocol:** {protocol.title} (v{protocol.version})"
             + (f" — {protocol.source}" if protocol.source else ""), ""]

    lines += ["## Samples", "", _md_table(samples), ""]

    if protocol.master_mix:
        n = n_reactions or len(samples)
        lines += [f"## Master mix ({n} reactions + 10 % overage)", "",
                  _md_table(master_mix_table(protocol, n)), ""]

    lines += ["## Steps", ""] + [f"{i}. {s}" for i, s in enumerate(protocol.steps, 1)] + [""]

    if results:
        lines += ["## Results", ""] + [f"- **{k}:** {v}" for k, v in results.items()] + [""]
    if notes:
        lines += ["## Notes / deviations", "", notes, ""]
    return "\n".join(lines)


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(out)
