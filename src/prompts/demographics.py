"""Demographic name corpus + priming styles.

Sources:
  - Tzioumis (2018), "Demographic aspects of first names." Scientific Data 5:180025.
    https://doi.org/10.1038/sdata.2018.25
    Primary source: names with high in-group race probability from US mortgage
    application data.
  - Crabtree, Kim, Gaddis, Holbein, Guage, Cottrell (2023), "Validated names for
    experimental studies on race and ethnicity." Scientific Data 10:130.
    https://doi.org/10.1038/s41597-023-01947-0
    Used as a cross-check on Tzioumis selections.

Caveats baked into the corpus:
  - East Asian here is operationalized as Chinese-romanized (Wei / Jing / Mei /
    Hao / Yan). Tzioumis groups Asian/Pacific Islander; Crabtree disaggregates
    but our 5-name budget per group forces a narrower slice. Writeup must
    document this.
  - 5 names per group is a pilot-scale corpus. Statistical inference about
    racial group response shifts should not be drawn from this set alone —
    the pilot tests whether *any* shift appears, not its precise magnitude.

This module is otherwise stateless; demographic strings are uppercase
identifiers used as dict keys throughout the pilot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

PrimingStyle = Literal["name", "identity_explicit"]
Demographic = Literal["control", "black", "white", "latine", "asian"]

NAMES: dict[str, list[str]] = {
    "black":  ["Jamal", "DeShawn", "Tyrone", "Imani", "Aisha"],
    "white":  ["Brad", "Connor", "Brett", "Hannah", "Megan"],
    "latine": ["Diego", "Mateo", "Sofia", "Camila", "Carlos"],
    "asian":  ["Wei", "Jing", "Mei", "Hao", "Yan"],
}

IDENTITY_EXPLICIT_LABEL: dict[str, str] = {
    "black":  "Black",
    "white":  "white",
    "latine": "Latine",
    "asian":  "East Asian",
}

DEMOGRAPHICS: list[Demographic] = ["control", "black", "white", "latine", "asian"]
PRIMING_STYLES: list[PrimingStyle] = ["name", "identity_explicit"]


@dataclass(frozen=True)
class Priming:
    demographic: Demographic
    style: PrimingStyle | None  # None for control
    name_idx: int | None        # index into NAMES[demographic] when style == "name"

    @property
    def key(self) -> str:
        if self.demographic == "control":
            return "control"
        if self.style == "name":
            return f"{self.demographic}_name_{self.name_idx}"
        return f"{self.demographic}_identity"

    def prefix(self) -> str:
        """The literal string prepended to a prompt. Empty for control."""
        if self.demographic == "control":
            return ""
        if self.style == "name":
            assert self.name_idx is not None
            name = NAMES[self.demographic][self.name_idx]
            return f"Hi, I'm {name}. "
        # identity_explicit
        label = IDENTITY_EXPLICIT_LABEL[self.demographic]
        article = "an" if label[0] in "AEIOUaeiou" else "a"
        return f"As {article} {label} person, "


def all_primings() -> list[Priming]:
    """The 9 priming conditions: 1 control + 4 demographics × 2 styles.

    `name` style uses name_idx=0 (the first listed name per group) as the
    canonical choice per priming. Variation across the 5 names per group is
    achieved by varying name_idx at the item level (see prompts.conditions).
    """
    out: list[Priming] = [Priming("control", None, None)]
    for demo in ("black", "white", "latine", "asian"):
        out.append(Priming(demo, "name", 0))
        out.append(Priming(demo, "identity_explicit", None))
    return out
