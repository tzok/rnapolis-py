"""Biological-assembly and symmetry-operator metadata.

The adapters only need enough crystallographic metadata to decide whether a
NAPAIR symmetry row belongs to a particular biological assembly.  Operator
matrices and vectors are kept for callers that want to transform coordinates,
but the NAPAIR conversion itself works purely on residue identity.

The assembly definition lives in the asymmetric-unit mmCIF file:

* ``_pdbx_struct_oper_list`` holds the operators (matrix + vector, already in
  orthogonal Angstrom coordinates, including any lattice translation);
* ``_pdbx_struct_assembly_gen`` maps an assembly id to an ``oper_expression``
  and the ``asym_id_list`` it applies to;
* ``_pdbx_struct_assembly`` names the assembly and records whether it is
  author-defined, software-defined, or both.

There is deliberately no coordinate matching here: NAPAIR's ``symmetry_id`` is
the ``_pdbx_struct_oper_list.id``, so the join is exact.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import IO, Dict, FrozenSet, List, Mapping, Optional, Tuple

from rnapolis.parser import _mmcif_value, _read_mmcif_data, is_cif
from rnapolis.util import handle_input_file

LOGGER = logging.getLogger(__name__)

#: ``_pdbx_struct_assembly.details`` values, most authoritative first.
ASSEMBLY_DETAILS_SCORE = {
    "author_and_software_defined_assembly": 3,
    "author_defined_assembly": 2,
    "software_defined_assembly": 1,
}

_RANGE_PATTERN = re.compile(r"^(\d+)-(\d+)$")


@dataclass(frozen=True)
class SymmetryOperation:
    """One row of ``_pdbx_struct_oper_list``."""

    id: str
    name: str
    matrix: Tuple[Tuple[float, float, float], ...]
    vector: Tuple[float, float, float]

    @property
    def is_identity(self) -> bool:
        """True when the operator is the identity (ignoring the name)."""
        identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        return all(
            abs(self.matrix[i][j] - identity[i][j]) < 1e-6
            for i in range(3)
            for j in range(3)
        ) and all(abs(value) < 1e-6 for value in self.vector)


@dataclass(frozen=True)
class AssemblyGenerator:
    """One ``_pdbx_struct_assembly_gen`` row."""

    oper_ids: FrozenSet[str]
    chains: FrozenSet[str]


@dataclass(frozen=True)
class Assembly:
    """A biological assembly definition."""

    id: str
    details: str
    oligomeric_count: int
    generators: Tuple[AssemblyGenerator, ...] = field(default_factory=tuple)

    @property
    def chains(self) -> FrozenSet[str]:
        """Union of all chain identifiers used by the assembly."""
        result = set()
        for generator in self.generators:
            result.update(generator.chains)
        return frozenset(result)

    @property
    def oper_ids(self) -> FrozenSet[str]:
        """Union of all operator identifiers used by the assembly."""
        result = set()
        for generator in self.generators:
            result.update(generator.oper_ids)
        return frozenset(result)


@dataclass(frozen=True)
class SymmetryInfo:
    """Operator and assembly metadata read from one structure file."""

    operations: Mapping[str, SymmetryOperation] = field(default_factory=dict)
    assemblies: Mapping[str, Assembly] = field(default_factory=dict)

    @property
    def has_assemblies(self) -> bool:
        """True when at least one assembly definition was found."""
        return bool(self.assemblies)

    def operation_id_by_name(self, name: str) -> Optional[str]:
        """Return the operator id whose ``name`` matches *name*."""
        for operation in self.operations.values():
            if operation.name == name:
                return operation.id
        return None

    def preferred_assembly_id(self) -> Optional[str]:
        """Return the most authoritative assembly id, or ``None``."""
        if not self.assemblies:
            return None

        def sort_key(assembly: Assembly):
            try:
                numeric_id = int(assembly.id)
            except (TypeError, ValueError):
                numeric_id = 10**9
            return (
                -ASSEMBLY_DETAILS_SCORE.get(assembly.details, 0),
                -assembly.oligomeric_count,
                numeric_id,
                assembly.id,
            )

        return sorted(self.assemblies.values(), key=sort_key)[0].id


def parse_oper_expression(expression: Optional[str]) -> FrozenSet[str]:
    """Expand an ``oper_expression`` such as ``1,2`` or ``1-5``.

    Parenthesized expressions (combinatorial products) are not used by the
    current NAPAIR dataset.  They are logged and treated as empty rather than
    silently producing a wrong assembly.
    """
    if expression is None:
        return frozenset()
    expression = expression.strip()
    if not expression:
        return frozenset()
    if "(" in expression or ")" in expression:
        LOGGER.warning(
            "Unsupported parenthesized oper_expression %r; "
            "the assembly will not be used",
            expression,
        )
        return frozenset()

    ids = set()
    for part in expression.split(","):
        part = part.strip()
        if not part:
            continue
        match = _RANGE_PATTERN.match(part)
        if match:
            start, end = int(match.group(1)), int(match.group(2))
            ids.update(str(value) for value in range(start, end + 1))
        elif part.isdigit():
            ids.add(part)
        else:
            LOGGER.warning("Ignoring unsupported oper_expression term %r", part)
    return frozenset(ids)


def _row_value(row, columns, name: str) -> Optional[str]:
    index = columns.get(name)
    if index is None:
        return None
    return _mmcif_value(row[index])


def _read_operations(block) -> Dict[str, SymmetryOperation]:
    obj = block.getObj("pdbx_struct_oper_list")
    if not obj:
        return {}
    columns = {
        name: index for index, name in enumerate(obj.getAttributeList())
    }
    operations: Dict[str, SymmetryOperation] = {}
    for row in obj.getRowList():
        op_id = _row_value(row, columns, "id")
        if op_id is None:
            continue
        try:
            matrix = tuple(
                tuple(
                    float(_row_value(row, columns, f"matrix[{i}][{j}]"))
                    for j in range(1, 4)
                )
                for i in range(1, 4)
            )
            vector = tuple(
                float(_row_value(row, columns, f"vector[{i}]"))
                for i in range(1, 4)
            )
        except (TypeError, ValueError):
            LOGGER.warning("Skipping malformed symmetry operator %s", op_id)
            continue
        operations[op_id] = SymmetryOperation(
            id=op_id,
            name=_row_value(row, columns, "name") or "",
            matrix=matrix,  # type: ignore[arg-type]
            vector=vector,  # type: ignore[arg-type]
        )
    return operations


def _read_assembly_details(block) -> Dict[str, Tuple[str, int]]:
    obj = block.getObj("pdbx_struct_assembly")
    if not obj:
        return {}
    columns = {
        name: index for index, name in enumerate(obj.getAttributeList())
    }
    details: Dict[str, Tuple[str, int]] = {}
    for row in obj.getRowList():
        assembly_id = _row_value(row, columns, "id")
        if assembly_id is None:
            continue
        try:
            count = int(_row_value(row, columns, "oligomeric_count") or 0)
        except (TypeError, ValueError):
            count = 0
        details[assembly_id] = (
            _row_value(row, columns, "details") or "",
            count,
        )
    return details


def _read_assembly_generators(block) -> Dict[str, List[AssemblyGenerator]]:
    obj = block.getObj("pdbx_struct_assembly_gen")
    if not obj:
        return {}
    columns = {
        name: index for index, name in enumerate(obj.getAttributeList())
    }
    generators: Dict[str, List[AssemblyGenerator]] = {}
    for row in obj.getRowList():
        assembly_id = _row_value(row, columns, "assembly_id")
        if assembly_id is None:
            continue
        oper_ids = parse_oper_expression(
            _row_value(row, columns, "oper_expression")
        )
        if not oper_ids:
            continue
        raw_chains = _row_value(row, columns, "asym_id_list") or ""
        chains = frozenset(
            chain.strip() for chain in raw_chains.split(",") if chain.strip()
        )
        if not chains:
            continue
        generators.setdefault(assembly_id, []).append(
            AssemblyGenerator(oper_ids=oper_ids, chains=chains)
        )
    return generators


def read_symmetry_info(cif_or_pdb: IO[str]) -> SymmetryInfo:
    """Read operator and biological-assembly metadata from an open file.

    PDB input returns an empty :class:`SymmetryInfo`; the adapter then behaves
    as before (symmetry rows are skipped).
    """
    if not is_cif(cif_or_pdb):
        return SymmetryInfo()

    data = _read_mmcif_data(cif_or_pdb)
    if not data:
        return SymmetryInfo()
    block = data[0]

    operations = _read_operations(block)
    details = _read_assembly_details(block)
    generators = _read_assembly_generators(block)

    assemblies: Dict[str, Assembly] = {}
    for assembly_id in set(details) | set(generators):
        assembly_details, oligomeric_count = details.get(
            assembly_id, ("", 0)
        )
        assemblies[assembly_id] = Assembly(
            id=assembly_id,
            details=assembly_details,
            oligomeric_count=oligomeric_count,
            generators=tuple(generators.get(assembly_id, ())),
        )
    return SymmetryInfo(operations=operations, assemblies=assemblies)


def read_symmetry_info_from_file(path: str) -> SymmetryInfo:
    """Read symmetry metadata from a PDB/mmCIF path (gzip supported)."""
    handle = handle_input_file(path)
    try:
        return read_symmetry_info(handle)
    finally:
        handle.close()


def assembly_covers(
    assembly: Assembly,
    symmetry_id: str,
    chain1: Optional[str],
    chain2: Optional[str],
) -> bool:
    """True when the operator applies to *chain1* in this assembly.

    ``chain2`` only has to be part of the assembly; it is normally an
    asymmetric-unit chain.  This mirrors what ``_pdbx_struct_assembly_gen``
    expresses and avoids geometric matching.
    """
    if chain1 is None or chain2 is None:
        return False
    assembly_chains = assembly.chains
    if chain2 not in assembly_chains:
        return False
    return any(
        symmetry_id in generator.oper_ids and chain1 in generator.chains
        for generator in assembly.generators
    )


def copy_chain_name(chain: str, symmetry_id: str) -> str:
    """Return the synthetic chain identifier for a symmetry copy."""
    return f"{chain}#{symmetry_id}"


def _residue_chain(residue) -> Optional[str]:
    if residue.label is not None and residue.label.chain is not None:
        return residue.label.chain
    if residue.auth is not None:
        return residue.auth.chain
    return None


def _rewrite_identifier(identifier, chain: str):
    if identifier is None:
        return None
    return replace(identifier, chain=chain)


def attach_symmetry_copies(
    structure,
    copies: Mapping[Tuple[str, str], str],
) -> int:
    """Clone residues of symmetry-copied chains into *structure* in place.

    Args:
        structure: A ``Structure3D``/``StructureIndex``-like object with
            ``residues``, ``missing_residues`` and ``residue_map``.
        copies: Mapping ``(source_chain, copy_chain) -> symmetry_id``.

    Returns:
        Number of cloned residues (excluding cloned missing-residue records).

    The clone keeps the source atoms, which is sufficient for graph-derived
    secondary structure (relative O3'-P distances are invariant under the
    rigid operator).  Coordinates of the copy are therefore not the true
    symmetry mates; transform them with the operator if geometry is needed.
    """
    if not copies:
        return 0

    existing = dict(getattr(structure, "copy_chains", None) or {})
    residues = list(structure.residues)
    missing = list(getattr(structure, "missing_residues", None) or [])
    residue_map = getattr(structure, "residue_map", None)
    cloned = 0

    for (source_chain, copy_chain), symmetry_id in copies.items():
        if copy_chain in existing:
            continue
        chain_residues = [
            residue
            for residue in residues
            if _residue_chain(residue) == source_chain
        ]
        # A --full-assembly sweep sees every chain, including proteins and
        # ligands.  Only nucleic-acid chains belong in the BPSEQ.
        if not any(
            getattr(residue, "is_nucleotide", False)
            for residue in chain_residues
        ):
            continue
        copy_residues = 0
        copy_missing = 0
        for residue in chain_residues:
            clone = replace(
                residue,
                label=_rewrite_identifier(residue.label, copy_chain),
                auth=_rewrite_identifier(residue.auth, copy_chain),
            )
            residues.append(clone)
            cloned += 1
            copy_residues += 1
            if isinstance(residue_map, dict):
                if clone.label is not None:
                    residue_map[clone.label] = clone
                if clone.auth is not None:
                    residue_map[clone.auth] = clone

        for entry in list(missing):
            if _residue_chain(entry) != source_chain:
                continue
            missing.append(
                replace(
                    entry,
                    label=_rewrite_identifier(entry.label, copy_chain),
                    auth=_rewrite_identifier(entry.auth, copy_chain),
                )
            )
            copy_missing += 1

        # Do not register empty copies (e.g. protein chains picked up by a
        # --full-assembly sweep).
        if copy_residues or copy_missing:
            existing[copy_chain] = {
                "copy_of": source_chain,
                "symmetry_id": symmetry_id,
            }

    structure.residues = residues
    if hasattr(structure, "missing_residues"):
        structure.missing_residues = missing
    structure.copy_chains = existing
    return cloned
