import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property, total_ordering
from typing import Callable, Dict, List, Optional, Set, Tuple, Union

import numpy
import numpy.typing

from rnapolis.common import (
    BaseInteractions,
    BasePair,
    BpSeq,
    Entry,
    GlycosidicBond,
    LeontisWesthof,
    MissingResidue,
    Molecule,
    Residue,
    ResidueAuth,
    ResidueLabel,
    Saenger,
    Stacking,
    Strand,
    Structure2D,
    classify_molecule,
)
from rnapolis.contracts import ResidueLike, StructureLike

BASE_ATOMS = {
    "A": ["N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"],
    "G": ["N1", "C2", "N2", "N3", "C4", "C5", "C6", "O6", "N7", "C8", "N9"],
    "C": ["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"],
    "U": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"],
    "T": ["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6", "C7"],
}

BASE_DONORS = {
    "A": ["C2", "N6", "C8", "O2'"],
    "G": ["N1", "N2", "C8", "O2'"],
    "C": ["N4", "C5", "C6", "O2'"],
    "U": ["N3", "C5", "C6", "O2'"],
    "T": ["N3", "C6", "C7"],
}

BASE_ACCEPTORS = {
    "A": ["N1", "N3", "N7"],
    "G": ["N3", "O6", "N7"],
    "C": ["O2", "N3"],
    "U": ["O2", "O4"],
    "T": ["O2", "O4"],
}

PHOSPHATE_ACCEPTORS = ["OP1", "OP2", "O5'", "O3'"]

RIBOSE_ACCEPTORS = ["O4'", "O2'"]

BASE_EDGES = {
    "A": {
        "N1": "W",
        "C2": "WS",
        "N3": "S",
        "N6": "WH",
        "N7": "H",
        "C8": "H",
        "O2'": "S",
    },
    "G": {
        "N1": "W",
        "N2": "WS",
        "N3": "S",
        "O6": "WH",
        "N7": "H",
        "C8": "H",
        "O2'": "S",
    },
    "C": {
        "O2": "WS",
        "N3": "W",
        "N4": "WH",
        "C5": "H",
        "C6": "H",
        "O2'": "S",
    },
    "U": {
        "O2": "WS",
        "N3": "W",
        "O4": "WH",
        "C5": "H",
        "C6": "H",
        "O2'": "S",
    },
    "T": {
        "O2": "WS",
        "N3": "W",
        "O4": "WH",
        "C6": "H",
        "C7": "H",
    },
}

AVERAGE_OXYGEN_PHOSPHORUS_DISTANCE_COVALENT = 1.6


@dataclass(frozen=True, order=True)
class Atom:
    """Representation of a single atom with 3D coordinates.

    Attributes:
        entity_id: Optional entity identifier from mmCIF.
        label: Label-style residue identifier (label_asym_id, label_seq_id, etc.).
        auth: Author-style residue identifier (auth_asym_id, auth_seq_id, etc.).
        model: Model number in the structure (for multi-model files).
        name: Atom name (e.g. "C1'", "N1").
        x, y, z: Cartesian coordinates in Ångströms.
        occupancy: Optional occupancy value (None if not present).
    """

    entity_id: Optional[str]
    label: Optional[ResidueLabel]
    auth: Optional[ResidueAuth]
    model: int
    name: str
    x: float
    y: float
    z: float
    occupancy: Optional[float]

    @cached_property
    def coordinates(self) -> numpy.typing.NDArray[numpy.floating]:
        """Return atom coordinates as a NumPy vector [x, y, z]."""
        return numpy.array([self.x, self.y, self.z])


@dataclass(frozen=True)
@total_ordering
class Residue3D(Residue):
    """3D nucleotide residue with helper methods for geometry and classification.

    This class extends the 2D Residue with:

    - model id and one-letter code,
    - full list of Atom objects,
    - detection of glycosidic torsion (chi) and its class (syn/anti),
    - classification as nucleotide based on phosphate/sugar/base features,
    - utilities for getting base normals, connectivity, and representative atoms.
    """

    model: int
    one_letter_name: str
    atoms: Tuple[Atom, ...]
    standard_residue_name: str = ""
    nucleotide_hint: Optional[bool] = field(default=None, compare=False)
    entity_id_hint: Optional[str] = field(default=None, compare=False)

    def __post_init__(self):
        """Default standard_residue_name to self.name when not provided."""
        if not self.standard_residue_name:
            object.__setattr__(self, "standard_residue_name", self.name or "")

    @property
    def entity_id(self) -> Optional[str]:
        """Return the entity identifier, if available."""
        if self.entity_id_hint is not None:
            return self.entity_id_hint
        return self.atoms[0].entity_id if self.atoms else None

    # Dict representing expected name of atom involved in glycosidic bond
    outermost_atoms = {"A": "N9", "G": "N9", "C": "N1", "U": "N1", "T": "N1"}
    # Dist representing expected name of atom closest to the tetrad center
    innermost_atoms = {"A": "N6", "G": "O6", "C": "N4", "U": "O4", "T": "O4"}
    # Heavy atoms in phosphate and ribose
    phosphate_atoms = {"P", "OP1", "OP2", "O3'", "O5'"}
    sugar_atoms = {"C1'", "C2'", "C3'", "C4'", "C5'", "O4'"}
    # Heavy atoms for each main nucleobase
    nucleobase_heavy_atoms = {
        "A": set(["N1", "C2", "N3", "C4", "C5", "C6", "N6", "N7", "C8", "N9"]),
        "G": set(["N1", "C2", "N2", "N3", "C4", "C5", "C6", "O6", "N7", "C8", "N9"]),
        "C": set(["N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"]),
        "U": set(["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"]),
        "T": set(["N1", "C2", "O2", "N3", "C4", "O4", "C5", "C5M", "C6"]),
    }

    def __lt__(self, other):
        """Order residues by (model, chain, residue number, insertion code)."""
        return (self.model, self.chain or "", self.number, self.icode or " ") < (
            other.model,
            other.chain or "",
            other.number,
            other.icode or " ",
        )

    def __hash__(self):
        """Hash residue by model and residue identifiers."""
        return hash((self.model, self.label, self.auth))

    def __repr__(self):
        """Return a human-readable representation of the residue."""
        return f"{self.full_name}"

    @cached_property
    def chi(self) -> float:
        """Return glycosidic torsion angle (in radians) for this residue.

        For purines (A, G) the angle is defined as O4'-C1'-N9-C4.
        For pyrimidines (C, U, T) as O4'-C1'-N1-C2.

        If the required atoms are missing, returns NaN.
        """
        if self.one_letter_name.upper() in ("A", "G"):
            return self.__chi_purine()
        elif self.one_letter_name.upper() in ("C", "U", "T"):
            return self.__chi_pyrimidine()
        # if unknown, try purine first, then pyrimidine
        torsion = self.__chi_purine()
        if math.isnan(torsion):
            return self.__chi_pyrimidine()
        return torsion

    @cached_property
    def chi_class(self) -> Optional[GlycosidicBond]:
        """Classify the glycosidic bond as syn/anti (or None if undefined)."""
        if math.isnan(self.chi):
            return None
        # syn is between -30 and 120 degress
        # this complies with Neidle "Principles of Nucleic Acid Structure" and with own research
        if math.radians(-30) < self.chi < math.radians(120):
            return GlycosidicBond.syn
        # the rest is anti
        return GlycosidicBond.anti

    @cached_property
    def outermost_atom(self) -> Atom:
        """Return a representative 'outermost' atom of the base.

        This is used e.g. for coarse-grained representations of nucleotides.
        A series of fallbacks is used if the expected atom is missing.
        """
        return next(filter(None, self.__outer_generator()))

    @cached_property
    def innermost_atom(self) -> Atom:
        """Return a representative 'innermost' atom of the base.

        Typically an atom close to the base center, used for tetrads and
        other coarse-grained geometric descriptors.
        """
        return next(filter(None, self.__inner_generator()))

    @cached_property
    def is_nucleotide(self) -> bool:
        """Heuristically determine whether this residue behaves like a nucleotide.

        The decision is based on:

        - presence of phosphate atoms,
        - presence of sugar atoms,
        - match to expected nucleobase heavy atoms,
        - connectivity scores between sugar and base/phosphate.

        Returns True if the combined score exceeds 0.5.
        """
        if self.nucleotide_hint is not None:
            return self.nucleotide_hint
        return is_nucleotide_from_atoms(
            frozenset(atom.name for atom in self.atoms), self.find_atom
        )

    @cached_property
    def base_normal_vector(self) -> Optional[numpy.typing.NDArray[numpy.floating]]:
        """Return a unit vector normal to the base plane, or None if undefined."""
        if self.one_letter_name in "AG":
            n9 = self.find_atom("N9")
            n7 = self.find_atom("N7")
            n3 = self.find_atom("N3")
            if n9 is None or n7 is None or n3 is None:
                return None
            v1 = n7.coordinates - n9.coordinates
            v2 = n3.coordinates - n9.coordinates
        else:
            n1 = self.find_atom("N1")
            c4 = self.find_atom("C4")
            o2 = self.find_atom("O2")
            if n1 is None or c4 is None or o2 is None:
                return None
            v1 = c4.coordinates - n1.coordinates
            v2 = o2.coordinates - n1.coordinates
        normal: numpy.typing.NDArray[numpy.floating] = numpy.cross(v1, v2)
        return normal / numpy.linalg.norm(normal)

    @cached_property
    def molecule_type(self) -> Molecule:
        """Classify residue as RNA, DNA or Other.

        Delegates to :func:`~rnapolis.common.classify_molecule`, passing the
        standard residue name and the set of atom names present in this residue.
        """
        atom_names = frozenset(atom.name for atom in self.atoms)
        return classify_molecule(self.standard_residue_name, atom_names)

    @cached_property
    def has_all_nucleobase_heavy_atoms(self) -> bool:
        """Return True if all expected heavy base atoms for this nucleotide are present."""
        if self.one_letter_name in "ACGU":
            present_atom_names = set([atom.name for atom in self.atoms])
            expected_atom_names = Residue3D.nucleobase_heavy_atoms[self.one_letter_name]
            return expected_atom_names.issubset(present_atom_names)
        return False

    def find_atom(self, atom_name: str) -> Optional[Atom]:
        """Find an atom with the given name in this residue, or return None."""
        for atom in self.atoms:
            if atom.name == atom_name:
                return atom
        return None

    def is_connected(self, next_residue_candidate) -> bool:
        """Check whether this residue is covalently connected to the next one.

        The check is based on the O3'-P distance compared to a covalent
        O–P reference distance.
        """
        o3p = self.find_atom("O3'")
        p = next_residue_candidate.find_atom("P")

        if o3p is not None and p is not None:
            distance = numpy.linalg.norm(o3p.coordinates - p.coordinates).item()
            return distance < 1.5 * AVERAGE_OXYGEN_PHOSPHORUS_DISTANCE_COVALENT

        return False

    def __chi_purine(self) -> float:
        atoms = [
            self.find_atom("O4'"),
            self.find_atom("C1'"),
            self.find_atom("N9"),
            self.find_atom("C4"),
        ]
        if all([atom is not None for atom in atoms]):
            return torsion_angle(*atoms)  # type: ignore
        return math.nan

    def __chi_pyrimidine(self) -> float:
        atoms = [
            self.find_atom("O4'"),
            self.find_atom("C1'"),
            self.find_atom("N1"),
            self.find_atom("C2"),
        ]
        if all([atom is not None for atom in atoms]):
            return torsion_angle(*atoms)  # type: ignore
        return math.nan

    def __outer_generator(self):
        # try to find expected atom name
        upper = self.one_letter_name.upper()
        if upper in self.outermost_atoms:
            yield self.find_atom(self.outermost_atoms[upper])

        # try to get generic name for purine/pyrimidine
        yield self.find_atom("N9")
        yield self.find_atom("N1")

        # try to find at least C1' next to nucleobase
        yield self.find_atom("C1'")

        # get any atom
        if self.atoms:
            yield self.atoms[0]

        # last resort, create pseudoatom at (0, 0, 0)
        logging.error(
            f"Failed to determine the outermost atom for nucleotide {self}, so an arbitrary atom will be used"
        )
        yield Atom(None, self.label, self.auth, self.model, "UNK", 0.0, 0.0, 0.0, None)

    def __inner_generator(self):
        # try to find expected atom name
        upper = self.one_letter_name.upper()
        if upper in self.innermost_atoms:
            yield self.find_atom(self.innermost_atoms[upper])

        # try to get generic name for purine/pyrimidine
        yield self.find_atom("C6")
        yield self.find_atom("C4")

        # try to find any atom at position 4 or 6 for purine/pyrimidine respectively
        yield self.find_atom("O6")
        yield self.find_atom("N6")
        yield self.find_atom("S6")
        yield self.find_atom("O4")
        yield self.find_atom("N4")
        yield self.find_atom("S4")

        # get any atom
        if self.atoms:
            yield self.atoms[0]

        # last resort, create pseudoatom at (0, 0, 0)
        logging.error(
            f"Failed to determine the innermost atom for nucleotide {self}, so an arbitrary atom will be used"
        )
        yield Atom(None, self.label, self.auth, self.model, "UNK", 0.0, 0.0, 0.0, None)


def is_nucleotide_from_atoms(
    atom_names: Set[str],
    find_atom: Callable[[str], Optional[Atom]],
) -> bool:
    """Classify a residue as a nucleotide from atom names and selected coordinates.

    Args:
        atom_names: Names of all atoms present in the residue.
        find_atom: Callback returning an atom by name, or None if absent.

    Returns:
        True if the combined heuristic score exceeds 0.5.
    """
    scores = {"phosphate": 0.0, "sugar": 0.0, "base": 0.0, "connections": 0.0}
    weights = {"phosphate": 0.25, "sugar": 0.25, "base": 0.25, "connections": 0.25}

    phosphate_match = len(atom_names.intersection(Residue3D.phosphate_atoms))
    scores["phosphate"] = phosphate_match / len(Residue3D.phosphate_atoms)

    sugar_match = len(atom_names.intersection(Residue3D.sugar_atoms))
    scores["sugar"] = sugar_match / len(Residue3D.sugar_atoms)

    nucleobase_atoms = Residue3D.nucleobase_heavy_atoms
    matches = {
        key: len(atom_names.intersection(nucleobase_atoms[key]))
        / len(nucleobase_atoms[key])
        for key in nucleobase_atoms
    }
    best_match = max(matches.items(), key=lambda x: x[1])
    scores["base"] = best_match[1]

    connection_score = 0.0
    distance_threshold = 2.0

    if "P" in atom_names and "O5'" in atom_names:
        p_atom = find_atom("P")
        o5_atom = find_atom("O5'")
        if (
            p_atom is not None
            and o5_atom is not None
            and numpy.linalg.norm(p_atom.coordinates - o5_atom.coordinates)
            <= distance_threshold
        ):
            connection_score += 0.5
    if "C1'" in atom_names:
        c1_atom = find_atom("C1'")
        if c1_atom is not None:
            for base_connection in ["N9", "N1"]:
                if base_connection in atom_names:
                    base_atom = find_atom(base_connection)
                    if (
                        base_atom is not None
                        and numpy.linalg.norm(
                            c1_atom.coordinates - base_atom.coordinates
                        )
                        <= distance_threshold
                    ):
                        connection_score += 0.5
                        break

    scores["connections"] = connection_score

    probability = sum(
        scores[component] * weights[component] for component in scores.keys()
    )
    return probability > 0.5


@dataclass(frozen=True, order=True)
class BasePair3D(BasePair):
    """3D extension of BasePair with explicit 3D residue references and helpers."""

    nt1_3d: Residue3D
    nt2_3d: Residue3D

    score_table = {
        LeontisWesthof.cWW: 1,
        LeontisWesthof.tWW: 2,
        LeontisWesthof.cWH: 3,
        LeontisWesthof.tWH: 4,
        LeontisWesthof.cWS: 5,
        LeontisWesthof.tWS: 6,
        LeontisWesthof.cHW: 7,
        LeontisWesthof.tHW: 8,
        LeontisWesthof.cHH: 9,
        LeontisWesthof.tHH: 10,
        LeontisWesthof.cHS: 11,
        LeontisWesthof.tHS: 12,
        LeontisWesthof.cSW: 13,
        LeontisWesthof.tSW: 14,
        LeontisWesthof.cSH: 15,
        LeontisWesthof.tSH: 16,
        LeontisWesthof.cSS: 17,
        LeontisWesthof.tSS: 18,
    }

    @cached_property
    def reverse(self):
        """Return the same base-pair with swapped nucleotides and reversed LW class."""
        return BasePair3D(
            nt1=self.nt2,
            nt2=self.nt1,
            lw=self.lw.reverse,
            saenger=self.saenger,
            napasco=self.napasco,
            nt1_3d=self.nt2_3d,
            nt2_3d=self.nt1_3d,
        )

    @cached_property
    def score(self) -> int:
        """Return an integer score describing LW geometry for ordering purposes."""
        return self.score_table.get(self.lw, 20)

    @cached_property
    def is_canonical(self) -> bool:
        """Return True if the base pair is Watson–Crick or wobble-like."""
        if self.saenger is not None:
            return self.saenger.is_canonical

        nts = "".join(
            sorted(
                [
                    self.nt1_3d.one_letter_name.upper(),
                    self.nt2_3d.one_letter_name.upper(),
                ]
            )
        )
        return self.lw == LeontisWesthof.cWW and (
            nts == "AU" or nts == "AT" or nts == "CG" or nts == "GU"
        )


@dataclass(frozen=True, order=True)
class Stacking3D(Stacking):
    """3D extension of Stacking with explicit 3D residues and reversible topology."""

    nt1_3d: Residue3D
    nt2_3d: Residue3D

    @cached_property
    def reverse(self):
        """Return the same stacking interaction with swapped nucleotides."""
        if self.topology is None:
            return self
        return Stacking3D(
            self.nt2, self.nt1, self.topology.reverse, self.nt2_3d, self.nt1_3d
        )


BPSEQ_STATUS_MODELLED = "modelled"
BPSEQ_STATUS_UNOBSERVED = "unobserved"
BPSEQ_STATUS_NON_NUCLEOTIDE = "non_nucleotide"
BPSEQ_STATUS_UNKNOWN = "unknown"

# Cap on auth-numbering gap placeholders for inputs without an authoritative
# entity sequence (PDB or malformed mmCIF).  Larger jumps are almost always
# numbering discontinuities rather than runs of unmodelled residues.
_MAX_AUTH_GAP_PLACEHOLDERS = 100


@dataclass(frozen=True)
class SequencePosition:
    """One position of a chain's polymer sequence.

    ``status`` is one of ``modelled``, ``unobserved``, ``non_nucleotide``
    or ``unknown``.  Only ``modelled`` positions carry a residue with
    coordinates; the other three are unpaired and rendered as ``-``.
    """

    chain: Optional[str]
    letter: str
    status: str
    label: Optional[ResidueLabel] = field(default=None, compare=False)
    auth: Optional[ResidueAuth] = field(default=None, compare=False)
    residue: Optional[ResidueLike] = field(default=None, compare=False)

    @property
    def modelled(self) -> bool:
        """Return True when this position has a modelled nucleotide."""
        return self.status == BPSEQ_STATUS_MODELLED


def _normalise_icode(icode: Optional[str]) -> Optional[str]:
    """Return a canonical insertion code (``None`` for blank values)."""
    if icode is None or icode in ("", " ", ".", "?"):
        return None
    return icode


def _component_letter(name: Optional[str]) -> str:
    """Best-effort one-letter code for a component identifier."""
    upper = (name or "").upper()
    if len(upper) == 1 and upper in "ACGUTN":
        return upper
    if len(upper) == 2 and upper[0] == "D" and upper[1] in "ACGUT":
        return upper[1]
    return "X"


def _missing_letter(
    missing: MissingResidue,
    sequence: Optional[str],
    label_number: Optional[int] = None,
) -> str:
    """Return the sequence letter for a header-reported missing residue."""
    if label_number is None and missing.label is not None:
        label_number = missing.label.number
    if sequence is not None and label_number and 1 <= label_number <= len(sequence):
        return sequence[label_number - 1]
    letter = missing.one_letter_name
    return letter if letter and letter not in ("n", "N") else "X"


def _positions_from_entity_sequence(
    chain: Optional[str],
    chain_residues: List[ResidueLike],
    chain_missing: List[MissingResidue],
    poly: List[Tuple[int, str]],
    sequence: Optional[str],
) -> List[SequencePosition]:
    """Build positions from an authoritative ``_entity_poly_seq`` blueprint."""
    modelled_by_label: Dict[int, ResidueLike] = {}
    for residue in chain_residues:
        if residue.label is not None:
            modelled_by_label[residue.label.number] = residue

    missing_by_label: Dict[int, MissingResidue] = {}
    for entry in chain_missing:
        if entry.label is not None:
            missing_by_label[entry.label.number] = entry

    positions: List[SequencePosition] = []
    used: Set[int] = set()
    label_chain = next(
        (residue.label.chain for residue in chain_residues if residue.label is not None),
        chain,
    )

    for k, (label_number, mon_id) in enumerate(poly):
        letter = (
            sequence[k]
            if sequence is not None and k < len(sequence)
            else _component_letter(mon_id)
        )
        residue = modelled_by_label.get(label_number)
        if residue is not None:
            used.add(id(residue))
            if residue.is_nucleotide:
                positions.append(
                    SequencePosition(
                        chain,
                        residue.one_letter_name,
                        BPSEQ_STATUS_MODELLED,
                        residue.label,
                        residue.auth,
                        residue,
                    )
                )
            else:
                # Modelled polymer residue that is not a nucleotide (linker,
                # phosphate-only fragment, unknown modification): keep the
                # sequence position, but not as a nucleotide.
                positions.append(
                    SequencePosition(
                        chain,
                        letter,
                        BPSEQ_STATUS_NON_NUCLEOTIDE,
                        residue.label,
                        residue.auth,
                    )
                )
            continue

        missing = missing_by_label.get(label_number)
        if missing is not None:
            positions.append(
                SequencePosition(
                    chain,
                    _missing_letter(missing, sequence, label_number),
                    BPSEQ_STATUS_UNOBSERVED,
                    missing.label,
                    missing.auth,
                )
            )
            continue

        # Present in the polymer sequence but neither modelled nor reported
        # as missing: an unknown gap covered by the entity sequence.
        positions.append(
            SequencePosition(
                chain,
                letter,
                BPSEQ_STATUS_UNKNOWN,
                label=ResidueLabel(label_chain, label_number, mon_id),
            )
        )

    # Modelled nucleotides outside the entity sequence (e.g. ligands) keep
    # their previous behaviour: append them in file order.
    for residue in chain_residues:
        if residue.is_nucleotide and id(residue) not in used:
            positions.append(
                SequencePosition(
                    chain,
                    residue.one_letter_name,
                    BPSEQ_STATUS_MODELLED,
                    residue.label,
                    residue.auth,
                    residue,
                )
            )

    return positions


def _auth_sort_key(residue: ResidueLike) -> Tuple[int, str]:
    number = residue.number if residue.number is not None else -10**9
    return number, _normalise_icode(residue.icode) or ""


def _positions_from_residues(
    chain: Optional[str],
    chain_residues: List[ResidueLike],
    chain_missing: List[MissingResidue],
    sequence: Optional[str],
    include_missing: bool = True,
) -> List[SequencePosition]:
    """Build positions for inputs without an authoritative entity sequence.

    Used for PDB files and for mmCIF files that lack ``_entity_poly_seq``.
    Modelled residues and REMARK 465/unobserved residues are merged by auth
    numbering; integer numbering gaps without a header record become '?'
    placeholders (a single one for very large jumps).  For non-nucleic chains
    (e.g. a protein with a bound nucleotide ligand) only modelled nucleotides
    are returned and no missing protein residues are inserted.
    """
    modelled = sorted(
        (residue for residue in chain_residues if residue.is_nucleotide),
        key=_auth_sort_key,
    )
    if not include_missing:
        return [
            SequencePosition(
                chain,
                residue.one_letter_name,
                BPSEQ_STATUS_MODELLED,
                residue.label,
                residue.auth,
                residue,
            )
            for residue in modelled
        ]

    modelled_keys = {
        (residue.number, _normalise_icode(residue.icode))
        for residue in modelled
    }

    missing_items = []
    for entry in chain_missing:
        if entry.number is None:
            continue
        icode = _normalise_icode(entry.auth.icode) if entry.auth else None
        if (entry.number, icode) in modelled_keys:
            continue
        missing_items.append((entry.number, icode or "", entry))

    merged: List[Tuple[Tuple[int, str], str, object]] = [
        ((residue.number or 0, _normalise_icode(residue.icode) or ""), "modelled", residue)
        for residue in modelled
    ]
    merged += [((number, icode), "missing", entry) for number, icode, entry in missing_items]
    merged.sort(key=lambda item: item[0])

    positions: List[SequencePosition] = []
    previous_number: Optional[int] = None
    previous_icode: Optional[str] = None
    previous_obj: Optional[object] = None
    previous_kind: Optional[str] = None

    for (number, icode), kind, obj in merged:
        if (
            previous_number is not None
            and previous_icode is None
            and icode == ""
            and number > previous_number + 1
        ):
            skip_gap = False
            if previous_kind == "modelled" and kind == "modelled":
                previous_residue = previous_obj
                current_residue = obj
                if (
                    getattr(previous_residue, "atoms", ())
                    and getattr(current_residue, "atoms", ())
                    and getattr(previous_residue, "is_connected", None) is not None
                ):
                    # Consecutive residues can be covalently linked even when
                    # their author numbering jumps (e.g. 1HMH: U70-G80).
                    skip_gap = previous_residue.is_connected(current_residue)  # type: ignore[union-attr]
            if not skip_gap:
                gap = number - previous_number - 1
                if gap <= _MAX_AUTH_GAP_PLACEHOLDERS:
                    numbers = range(previous_number + 1, number)
                else:
                    numbers = range(previous_number + 1, previous_number + 2)
                for gap_number in numbers:
                    positions.append(
                        SequencePosition(
                            chain,
                            "?",
                            BPSEQ_STATUS_UNKNOWN,
                            auth=ResidueAuth(chain, gap_number, None, "?"),
                        )
                    )

        if kind == "modelled":
            residue = obj  # type: ignore[assignment]
            positions.append(
                SequencePosition(
                    chain,
                    residue.one_letter_name,
                    BPSEQ_STATUS_MODELLED,
                    residue.label,
                    residue.auth,
                    residue,
                )
            )
        else:
            entry = obj  # type: ignore[assignment]
            label_number = entry.label.number if entry.label else None
            positions.append(
                SequencePosition(
                    chain,
                    _missing_letter(entry, sequence, label_number),
                    BPSEQ_STATUS_UNOBSERVED,
                    entry.label,
                    entry.auth,
                )
            )

        previous_number = number
        previous_icode = icode or None
        previous_obj = obj
        previous_kind = kind

    return positions


def _sequence_positions(structure: StructureLike) -> List[SequencePosition]:
    """Return the full polymer sequence blueprint for a structure.

    Chains are ordered by the first appearance of a modelled nucleotide.
    Positions are ordered by the entity sequence for mmCIF (authoritative
    ``_entity_poly_seq``) or by auth numbering for PDB/fallback inputs.
    Chains without any modelled nucleotide are ignored.
    """
    residues = list(structure.residues)
    nucleotides = [residue for residue in residues if residue.is_nucleotide]
    if not nucleotides:
        return []

    missing = list(getattr(structure, "missing_residues", []) or [])
    sequence_by_entity = dict(getattr(structure, "sequence_by_entity", {}) or {})
    poly_by_entity = dict(getattr(structure, "entity_poly_seq", {}) or {})
    nucleic_by_entity = dict(
        getattr(structure, "is_nucleic_acid_by_entity", {}) or {}
    )

    chain_order: List[Optional[str]] = []
    for residue in nucleotides:
        if residue.chain not in chain_order:
            chain_order.append(residue.chain)

    residues_by_chain: Dict[Optional[str], List[ResidueLike]] = defaultdict(list)
    entity_by_chain: Dict[Optional[str], Optional[str]] = {}
    for residue in residues:
        residues_by_chain[residue.chain].append(residue)
        if residue.chain not in entity_by_chain and residue.entity_id is not None:
            entity_by_chain[residue.chain] = residue.entity_id

    missing_by_chain: Dict[Optional[str], List[MissingResidue]] = defaultdict(list)
    for entry in missing:
        missing_by_chain[entry.chain].append(entry)

    positions: List[SequencePosition] = []
    for chain in chain_order:
        chain_residues = residues_by_chain.get(chain, [])
        chain_missing = missing_by_chain.get(chain, [])
        entity_id = entity_by_chain.get(chain)
        poly = poly_by_entity.get(entity_id) if entity_id is not None else None
        sequence = sequence_by_entity.get(entity_id) if entity_id is not None else None

        nucleotide_count = sum(
            1 for residue in chain_residues if residue.is_nucleotide
        )
        non_nucleotide_count = len(chain_residues) - nucleotide_count

        is_nucleic_chain = nucleic_by_entity.get(entity_id)
        if is_nucleic_chain is None:
            # No entity type (PDB) or unknown entity: infer from the chain.
            # A protein chain with a bound nucleotide ligand must not get the
            # protein sequence inserted into the BPSEQ.
            is_nucleic_chain = nucleotide_count > 0 and nucleotide_count >= non_nucleotide_count

        if is_nucleic_chain and poly:
            positions.extend(
                _positions_from_entity_sequence(
                    chain, chain_residues, chain_missing, poly, sequence
                )
            )
        else:
            positions.extend(
                _positions_from_residues(
                    chain,
                    chain_residues,
                    chain_missing,
                    sequence,
                    include_missing=bool(is_nucleic_chain),
                )
            )

    return positions


@dataclass
class Structure3D:
    """Container for a 3D structure composed of Residue3D objects.

    Attributes:
        residues: List of Residue3D objects in the structure.
        residue_map: Mapping from ResidueLabel/ResidueAuth to Residue3D, filled in
            automatically in __post_init__.
        missing_residues: Residues reported in the file header as unobserved or
            zero-occupancy (mmCIF ``_pdbx_unobs_or_zero_occ_residues``, PDB
            REMARK 465); empty when the source provides no such information.
        sequence_by_entity: Mapping from entity ID to the full one-letter
            sequence from the file header, if present.
        entity_poly_seq: Mapping from entity ID to the ordered
            ``_entity_poly_seq`` blueprint as ``(label_seq_id, comp_id)`` pairs.
        copy_chains: Mapping from a synthetic symmetry-copy chain (for example
            ``A#2``) to ``{"copy_of": "A", "symmetry_id": "2"}``.
    """

    residues: List[Residue3D]
    residue_map: Dict[Union[ResidueLabel, ResidueAuth], Residue3D] = field(init=False)
    missing_residues: List[MissingResidue] = field(default_factory=list)
    sequence_by_entity: Dict[str, str] = field(default_factory=dict)
    entity_poly_seq: Dict[str, List[Tuple[int, str]]] = field(default_factory=dict)
    is_nucleic_acid_by_entity: Dict[str, bool] = field(default_factory=dict)
    copy_chains: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def __post_init__(self):
        """Populate residue_map for fast residue lookup by label/auth identifiers."""
        self.residue_map = {}
        for residue in self.residues:
            if residue.label is not None:
                self.residue_map[residue.label] = residue
            if residue.auth is not None:
                self.residue_map[residue.auth] = residue

    def find_residue(
        self, label: Optional[ResidueLabel], auth: Optional[ResidueAuth]
    ) -> Optional[Residue3D]:
        """Find a residue by label or author-style identifier."""
        if label is not None and label in self.residue_map:
            return self.residue_map.get(label)
        if auth is not None and auth in self.residue_map:
            return self.residue_map.get(auth)
        return None

    def extract_secondary_structure(
        self,
        base_interactions: BaseInteractions,
        complete_sequence: bool = True,
        detect_strand_breaks: bool = True,
        decompose_pseudoknot_free: bool = False,
    ) -> Tuple[Structure2D, "Mapping2D3D"]:
        """
        Create a secondary structure representation.

        Args:
            base_interactions: Interactions
            complete_sequence: If True, represent the full polymer sequence:
                unobserved residues and modelled non-nucleotide positions are
                inserted as unpaired entries and rendered as ``-`` in
                dot-bracket notation.
            detect_strand_breaks: If True, adjacent modelled residues that are
                not covalently connected are separated by a strand break.
            decompose_pseudoknot_free: If True, structural elements (stems, hairpins,
                loops, single strands) are decomposed from the pseudoknot-free
                structure, but dot-bracket strings inside ``Strand`` objects
                retain the full notation with pseudoknot characters.
                Pseudoknotted stems are collected separately in the
                ``pseudoknot_stems`` field of the returned ``Structure2D``.

        Returns:
            A tuple containing the Structure2D object and the Mapping2D3D object.
        """
        return extract_secondary_structure(
            self,
            base_interactions,
            complete_sequence,
            detect_strand_breaks,
            decompose_pseudoknot_free,
        )


def extract_secondary_structure(
    structure: StructureLike,
    base_interactions: BaseInteractions,
    complete_sequence: bool = True,
    detect_strand_breaks: bool = True,
    decompose_pseudoknot_free: bool = False,
) -> Tuple[Structure2D, "Mapping2D3D"]:
    """Create a secondary structure representation from base interactions.

    Args:
        structure: Structure providing residues and residue lookup.
        base_interactions: Interactions to convert.
        complete_sequence: If True, represent the full polymer sequence:
            unobserved residues and modelled non-nucleotide positions are
            inserted as unpaired entries and rendered as ``-`` in dot-bracket
            notation.
        detect_strand_breaks: If True, adjacent modelled residues that are not
            covalently connected are separated by a strand break.
        decompose_pseudoknot_free: If True, structural elements are decomposed
            from the pseudoknot-free structure while retaining pseudoknot
            characters in dot-bracket strings.

    Returns:
        A tuple containing the Structure2D object and the Mapping2D3D object.
    """
    mapping = Mapping2D3D(
        structure,
        base_interactions.base_pairs,
        base_interactions.stackings,
        complete_sequence,
        detect_strand_breaks,
    )

    full_dotbracket_str = mapping.bpseq.dot_bracket.structure

    if decompose_pseudoknot_free:
        pk_free_bpseq = mapping.bpseq.without_pseudoknots()
        stems, single_strands, hairpins, loops = pk_free_bpseq.compute_elements(
            dotbracket_override=full_dotbracket_str
        )
    else:
        stems, single_strands, hairpins, loops = mapping.bpseq.elements

    # Identify pseudoknot stems: stems whose Strand.structure contains
    # characters other than '(' and ')' (i.e. higher-order brackets like
    # '[', ']', '{', '}', etc.).  This works in both modes because
    # Strand.structure always reflects the full dot-bracket notation.
    canonical = set("()")
    full_stems, _, _, _ = mapping.bpseq.elements
    pseudoknot_stems = [
        stem
        for stem in full_stems
        if any(c not in canonical for c in stem.strand5p.structure)
        or any(c not in canonical for c in stem.strand3p.structure)
    ]

    structure2d = Structure2D(
        base_interactions.base_pairs,
        base_interactions.stackings,
        base_interactions.base_ribose_interactions,
        base_interactions.base_phosphate_interactions,
        base_interactions.other_interactions,
        mapping.bpseq,
        mapping.bpseq_index,
        mapping.dot_bracket,
        mapping.extended_dot_bracket,
        stems,
        single_strands,
        hairpins,
        loops,
        pseudoknot_stems,
        mapping.bpseq_status,
        bpseq_copy_of=mapping.bpseq_copy_of,
    )
    return structure2d, mapping


@dataclass
class Mapping2D3D:
    """Mapping between 2D base interactions and structure-like data.

    This class:

    - connects 2D BasePair/Stacking objects with residue objects,
    - builds base-pair and stacking graphs,
    - constructs a BpSeq representation consistent with the structure,
    - and derives dot-bracket and extended dot-bracket notations per strand.
    """

    structure3d: StructureLike
    base_pairs2d: List[BasePair]
    stackings2d: List[Stacking]
    complete_sequence: bool = True
    detect_strand_breaks: bool = True

    @cached_property
    def base_pairs(self) -> List[BasePair3D]:
        """Return all 3D base pairs, including forward and reverse directions."""
        result = []
        used = set()
        for base_pair in self.base_pairs2d:
            nt1 = self.structure3d.find_residue(base_pair.nt1.label, base_pair.nt1.auth)
            nt2 = self.structure3d.find_residue(base_pair.nt2.label, base_pair.nt2.auth)
            if nt1 is not None and nt2 is not None:
                bp = BasePair3D(
                    nt1=base_pair.nt1,
                    nt2=base_pair.nt2,
                    lw=base_pair.lw,
                    saenger=base_pair.saenger,
                    napasco=base_pair.napasco,
                    nt1_3d=nt1,
                    nt2_3d=nt2,
                )
                if bp not in used:
                    result.append(bp)
                    used.add(bp)
                if bp.reverse not in used:
                    result.append(bp.reverse)
                    used.add(bp.reverse)
        return result

    @cached_property
    def base_pair_graph(
        self,
    ) -> Dict[Residue3D, Set[Residue3D]]:
        """Return an undirected graph of base-pair neighbors between residues."""
        graph = defaultdict(set)
        for pair in self.base_pairs:
            graph[pair.nt1_3d].add(pair.nt2_3d)
            graph[pair.nt2_3d].add(pair.nt1_3d)
        return graph

    @cached_property
    def base_pair_dict(self) -> Dict[Tuple[Residue3D, Residue3D], BasePair3D]:
        """Return a lookup from (residue_i, residue_j) to the corresponding BasePair3D."""
        result = {}
        for base_pair in self.base_pairs:
            residue_i = base_pair.nt1_3d
            residue_j = base_pair.nt2_3d
            result[(residue_i, residue_j)] = base_pair
            result[(residue_j, residue_i)] = base_pair.reverse
        return result

    @cached_property
    def stackings(self) -> List[Stacking3D]:
        """Return all 3D stacking interactions, including reverse directions."""
        result = []
        used = set()
        for stacking in self.stackings2d:
            nt1 = self.structure3d.find_residue(stacking.nt1.label, stacking.nt1.auth)
            nt2 = self.structure3d.find_residue(stacking.nt2.label, stacking.nt2.auth)
            if nt1 is not None and nt2 is not None:
                st = Stacking3D(stacking.nt1, stacking.nt2, stacking.topology, nt1, nt2)
                if st not in used:
                    result.append(st)
                    used.add(st)
                if st.reverse not in used:
                    result.append(st.reverse)
                    used.add(st.reverse)
        return result

    @cached_property
    def stacking_graph(self) -> Dict[Residue3D, Set[Residue3D]]:
        """Return an undirected graph of stacking neighbors between residues."""
        graph = defaultdict(set)
        for pair in self.stackings:
            graph[pair.nt1_3d].add(pair.nt2_3d)
            graph[pair.nt2_3d].add(pair.nt1_3d)
        return graph

    @cached_property
    def sequence_positions(self) -> List[SequencePosition]:
        """Return the full polymer sequence blueprint (all chains)."""
        return _sequence_positions(self.structure3d)

    @cached_property
    def emitted_positions(self) -> List[SequencePosition]:
        """Return the positions represented in the BpSeq.

        With ``complete_sequence`` all polymer positions are emitted; without
        it only modelled nucleotides are, which reproduces the historical
        modelled-residues-only BpSeq.
        """
        if self.complete_sequence:
            return self.sequence_positions
        return [position for position in self.sequence_positions if position.modelled]

    @cached_property
    def position_to_emitted_index(self) -> Dict[int, int]:
        """Map index in ``sequence_positions`` to index in ``emitted_positions``."""
        return {
            id(position): index + 1
            for index, position in enumerate(self.emitted_positions)
        }

    @cached_property
    def bpseq_status(self) -> Dict[int, str]:
        """Map BPSEQ index to position provenance (``modelled`` etc.)."""
        return {
            index + 1: position.status
            for index, position in enumerate(self.emitted_positions)
        }

    @cached_property
    def bpseq_index(self) -> Dict[int, Residue]:
        """Map every BPSEQ index (including placeholders) to its identifier."""
        return {
            index + 1: Residue(position.label, position.auth)
            for index, position in enumerate(self.emitted_positions)
        }

    @cached_property
    def bpseq_copy_of(self) -> Dict[int, Dict[str, str]]:
        """Map BPSEQ indices in synthetic symmetry strands to copy metadata."""
        copies = getattr(self.structure3d, "copy_chains", None) or {}
        if not copies:
            return {}
        result: Dict[int, Dict[str, str]] = {}
        for index, position in enumerate(self.emitted_positions, start=1):
            info = copies.get(position.chain)
            if info is not None:
                result[index] = dict(info)
        return result

    @cached_property
    def strand_breaks(self) -> List[int]:
        """Return 1-based indices after which the backbone is broken.

        Chain boundaries are always breaks.  When ``detect_strand_breaks`` is
        set, two adjacent *modelled* positions that are consecutive in the
        polymer sequence are also tested for an O3'-P covalent link; a failed
        test marks a strand break (a nick or a physically separate strand).
        """
        emitted = self.emitted_positions
        if not emitted:
            return []

        full = self.sequence_positions
        full_index = {id(position): index for index, position in enumerate(full)}
        breaks: List[int] = []

        for index in range(1, len(emitted)):
            previous = emitted[index - 1]
            current = emitted[index]
            if previous.chain != current.chain:
                breaks.append(index)
                continue

            if not self.detect_strand_breaks:
                continue
            if not (previous.modelled and current.modelled):
                continue
            # Only test residues that are immediate neighbours in the full
            # sequence; an inserted unobserved residue between them means the
            # missing coordinates, not a nick.
            if full_index[id(current)] != full_index[id(previous)] + 1:
                continue
            connector = previous.residue
            next_residue = current.residue
            if connector is None or next_residue is None:
                continue
            if not getattr(connector, "atoms", ()) or not getattr(
                next_residue, "atoms", ()
            ):
                # identity-only synthetic residues carry no coordinates
                continue
            is_connected = getattr(connector, "is_connected", None)
            if is_connected is None:
                continue
            if not is_connected(next_residue):
                breaks.append(index)

        return breaks

    @cached_property
    def strands_sequences(self) -> List[Tuple[str, str]]:
        """Return sequences per chain as (chain_id, sequence) tuples.

        With ``complete_sequence`` this is the full polymer sequence; positions
        without a modelled nucleotide use their known letter (``X`` or ``?``
        when unknown).
        """
        entries = self.emitted_positions

        if not entries:
            return []

        result = [(entries[0].chain, [entries[0].letter])]

        for entry in entries[1:]:
            if entry.chain != result[-1][0]:
                result.append((entry.chain, [entry.letter]))
            else:
                result[-1][1].append(entry.letter)

        return [(chain, "".join(sequence)) for chain, sequence in result]

    @cached_property
    def bpseq(self) -> BpSeq:
        """Return the BpSeq representation derived from 3D base pairs."""
        return self._generated_bpseq_data[0]

    @cached_property
    def bpseq_index_to_residue_map(self) -> Dict[int, Residue3D]:
        """Mapping from BpSeq entry index to the corresponding Residue3D object."""
        return self._generated_bpseq_data[1]

    @cached_property
    def _generated_bpseq_data(self) -> Tuple[BpSeq, Dict[int, Residue3D]]:
        """Helper property to compute BpSeq and index map simultaneously."""

        def pair_scoring_function(pair: BasePair3D) -> int:
            if pair.saenger is not None:
                if pair.saenger in (Saenger.XIX, Saenger.XX):
                    return 0
                if pair.saenger == Saenger.XXVIII:
                    return 1
                return 2

            sequence = "".join(
                sorted(
                    [
                        pair.nt1_3d.one_letter_name.upper(),
                        pair.nt2_3d.one_letter_name.upper(),
                    ]
                )
            )
            if sequence in ("AU", "AT", "CG"):
                return 0
            if sequence in ("GU", "GT"):
                return 1
            return 2

        canonical = [
            base_pair
            for base_pair in self.base_pairs
            if base_pair.is_canonical and base_pair.nt1 < base_pair.nt2
        ]

        while True:
            matches = defaultdict(list)

            for base_pair in canonical:
                matches[base_pair.nt1_3d].append(base_pair)
                matches[base_pair.nt2_3d].append(base_pair)

            for pairs in matches.values():
                if len(pairs) > 1:
                    pairs = sorted(pairs, key=pair_scoring_function)
                    canonical.remove(pairs[-1])
                    break
            else:
                break

        return self.__generate_bpseq(canonical)

    def __generate_bpseq(self, base_pairs) -> Tuple[BpSeq, Dict[int, Residue3D]]:
        """Generates BpSeq entries and a map from index to Residue3D.

        All chains are concatenated into one continuous index space.  Every
        position of the polymer sequence gets an entry; positions without a
        modelled nucleotide are unpaired and marked ``observed=False`` so
        dot-bracket notation renders them as ``-``.  ``strand_breaks``
        contains chain boundaries and, when enabled, connectivity nicks.
        """
        positions = self.emitted_positions
        result: Dict[int, List] = {}
        residue_map: Dict[Residue3D, int] = {}
        index_to_residue_map: Dict[int, Residue3D] = {}

        for position, sequence_position in enumerate(positions, start=1):
            observed = sequence_position.modelled
            result[position] = [position, sequence_position.letter, 0, observed]
            residue = sequence_position.residue
            if observed and residue is not None:
                residue_map[residue] = position  # type: ignore[index]
                index_to_residue_map[position] = residue  # type: ignore[assignment]

        for base_pair in base_pairs:
            j = residue_map.get(base_pair.nt1_3d, None)
            k = residue_map.get(base_pair.nt2_3d, None)
            if j is None or k is None:
                continue
            result[j][2] = k
            result[k][2] = j

        return BpSeq(
            [
                Entry(index_, sequence, pair, observed)
                for index_, sequence, pair, observed in result.values()
            ],
            self.strand_breaks,
        ), index_to_residue_map

    def find_residue_for_entry(self, entry: Entry) -> Optional[Residue3D]:
        """Finds the Residue3D object corresponding to a BpSeq Entry."""
        return self.bpseq_index_to_residue_map.get(entry.index_)

    def get_residues_for_strand(self, strand: Strand) -> List[Residue3D]:
        """Retrieves the list of Residue3D objects corresponding to a Strand."""
        residues = []
        # Strand indices are 1-based and inclusive
        for index_ in range(strand.first, strand.last + 1):
            residue = self.bpseq_index_to_residue_map.get(index_)
            if residue:
                residues.append(residue)
        return residues

    @cached_property
    def dot_bracket(self) -> str:
        """Return dot-bracket notation per strand in a FASTA-like text block.

        The output contains:

        - a header line per strand (">strand_chain"),
        - the nucleotide sequence,
        - the corresponding dot-bracket line.
        """
        dbns = self.__generate_dot_bracket_per_strand(self.bpseq.dot_bracket.structure)
        i = 0
        result = []

        for i, pair in enumerate(self.strands_sequences):
            chain, sequence = pair
            result.append(f">strand_{chain}")
            result.append(sequence)
            result.append(dbns[i])
            i += len(sequence)
        return "\n".join(result)

    def __generate_dot_bracket_per_strand(self, dbn_structure: str) -> List[str]:
        """Split a global dot-bracket string into a list of per-strand strings."""
        dbn = dbn_structure
        i = 0
        result = []

        for _, sequence in self.strands_sequences:
            result.append("".join(dbn[i : i + len(sequence)]))
            i += len(sequence)
        return result

    @cached_property
    def all_dot_brackets(self) -> List[str]:
        """Return all compatible dot-bracket assignments, per strand, as text blocks."""
        dot_brackets = []

        for dot_bracket in self.bpseq.all_dot_brackets:
            dbns = self.__generate_dot_bracket_per_strand(dot_bracket.structure)
            i = 0
            result = []

            for i, pair in enumerate(self.strands_sequences):
                chain, sequence = pair
                result.append(f">strand_{chain}")
                result.append(sequence)
                result.append(dbns[i])
                i += len(sequence)
            dot_brackets.append("\n".join(result))

        return dot_brackets

    @cached_property
    def extended_dot_bracket(self) -> str:
        """Return an extended dot-bracket representation with LW layers per strand.

        For each strand, lines are added for every Leontis–Westhof class, showing
        how that particular pattern of base pairs maps onto the sequence.
        """
        result = [
            [f"    >strand_{chain}", f"seq {sequence}"]
            for chain, sequence in self.strands_sequences
        ]

        for lw in LeontisWesthof:
            row1, row2 = [], []
            used = set()

            for base_pair in self.base_pairs:
                if base_pair.lw == lw and base_pair.nt1 < base_pair.nt2:
                    if base_pair.nt1 not in used and base_pair.nt2 not in used:
                        row1.append(base_pair)
                        used.add(base_pair.nt1)
                        used.add(base_pair.nt2)
                    else:
                        row2.append(base_pair)

            for row in [row1, row2]:
                if row:
                    bpseq, _ = self.__generate_bpseq(row)  # Unpack the tuple
                    dbns = self.__generate_dot_bracket_per_strand(
                        bpseq.dot_bracket.structure
                    )

                    for i in range(len(self.strands_sequences)):
                        result[i].append(f"{lw.value} {dbns[i]}")

        return "\n".join(["\n".join(r) for r in result])


def torsion_angle(a1: Atom, a2: Atom, a3: Atom, a4: Atom) -> float:
    """Calculates the torsion angle between four atoms."""
    return calculate_torsion_angle_coords(
        a1.coordinates, a2.coordinates, a3.coordinates, a4.coordinates
    )


def calculate_torsion_angle_coords(
    p1: numpy.typing.NDArray[numpy.floating],
    p2: numpy.typing.NDArray[numpy.floating],
    p3: numpy.typing.NDArray[numpy.floating],
    p4: numpy.typing.NDArray[numpy.floating],
) -> float:
    """Calculates the torsion angle between four points defined by their coordinates."""
    v1 = p2 - p1
    v2 = p3 - p2
    v3 = p4 - p3

    # Normalize vectors to avoid issues with very short vectors
    v1_norm = v1 / numpy.linalg.norm(v1) if numpy.linalg.norm(v1) > 1e-6 else v1
    v2_norm = v2 / numpy.linalg.norm(v2) if numpy.linalg.norm(v2) > 1e-6 else v2
    v3_norm = v3 / numpy.linalg.norm(v3) if numpy.linalg.norm(v3) > 1e-6 else v3

    t1 = numpy.cross(v1_norm, v2_norm)
    t2 = numpy.cross(v2_norm, v3_norm)
    t3 = v1_norm * numpy.linalg.norm(v2_norm)

    # Ensure t1 and t2 are not zero vectors before calculating dot products
    if numpy.linalg.norm(t1) < 1e-6 or numpy.linalg.norm(t2) < 1e-6:
        return 0.0  # Or handle as undefined/error

    dot_t1_t2 = numpy.dot(t1, t2)
    dot_t2_t3 = numpy.dot(t2, t3)

    # Clamp dot product arguments for acos/atan2 to avoid domain errors
    dot_t1_t2 = numpy.clip(dot_t1_t2, -1.0, 1.0)

    angle = math.atan2(dot_t2_t3, dot_t1_t2)
    return angle if not math.isnan(angle) else 0.0
