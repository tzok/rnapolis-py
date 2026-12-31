import io
import logging
import os
import re
import tempfile
from typing import IO, Dict, List, Optional, Set, Tuple, Union, cast

import numpy as np
from mmcif.io.IoAdapterPy import IoAdapterPy
from scipy.spatial import KDTree

from rnapolis.common import MissingResidue, ResidueAuth, ResidueLabel
from rnapolis.tertiary import BASE_ATOMS, Atom, Residue3D, Structure3D

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def read_3d_structure(
    cif_or_pdb: IO[str], model: Optional[int] = None, nucleic_acid_only: bool = False
) -> Structure3D:
    """Read a PDB or mmCIF structure into a Structure3D object.

    The function auto-detects whether the input is mmCIF or PDB, parses atoms,
    groups them into residues and optionally filters to nucleic-acid residues only.

    Args:
        cif_or_pdb (IO[str]): Open file-like object with PDB or mmCIF content.
        model (Optional[int]): Model number to extract (1-based). If None, the
            first model encountered is used.
        nucleic_acid_only (bool): If True, keep only nucleic-acid residues.

    Returns:
        Structure3D: Parsed 3D structure.
    """
    atoms, modified, sequence_by_entity, is_nucleic_acid_by_entity = (
        parse_cif(cif_or_pdb) if is_cif(cif_or_pdb) else parse_pdb(cif_or_pdb)
    )
    is_cif_input = is_cif(cif_or_pdb)
    missing_residues = (
        parse_missing_residues_cif(cif_or_pdb)
        if is_cif_input
        else parse_missing_residues_pdb(cif_or_pdb)
    )
    entity_poly_seq = (
        parse_entity_poly_seq_cif(cif_or_pdb) if is_cif_input else {}
    )
    if not atoms:
        logger.warning("No atoms parsed from file, returning empty Structure3D.")
        return Structure3D(
            [],
            missing_residues=missing_residues,
            sequence_by_entity=sequence_by_entity,
            entity_poly_seq=entity_poly_seq,
            is_nucleic_acid_by_entity=is_nucleic_acid_by_entity,
        )
    available_models = {atom.model: None for atom in atoms}
    atoms_by_model = {
        model: list(filter(lambda atom: atom.model == model, atoms))
        for model in available_models
    }
    if model is not None and model in available_models:
        atoms = atoms_by_model[model]
    else:
        atoms = atoms_by_model[list(available_models.keys())[0]]
    structure = group_atoms(
        atoms,
        modified,
        sequence_by_entity,
        is_nucleic_acid_by_entity,
        nucleic_acid_only,
        missing_residues,
    )
    structure.entity_poly_seq = entity_poly_seq
    return structure


def is_cif(cif_or_pdb: IO[str]) -> bool:
    """Heuristically check if a file-like object contains mmCIF data.

    The function rewinds the stream and looks for ``_atom_site`` records.

    Args:
        cif_or_pdb (IO[str]): Open file-like object with structural data.

    Returns:
        bool: True if the content looks like mmCIF, False if it is assumed to be PDB.
    """
    cif_or_pdb.seek(0)
    for line in cif_or_pdb.readlines():
        if line.startswith("_atom_site"):
            return True
    return False


def parse_cif(
    cif: IO[str],
) -> Tuple[
    List[Atom],
    Dict[Union[ResidueLabel, ResidueAuth], str],
    Dict[str, str],
    Dict[str, bool],
]:
    """Parse a mmCIF file into atoms and entity-level metadata.

    Args:
        cif (IO[str]): Open file-like object with mmCIF content.

    Returns:
        tuple:
            A tuple containing:

            - **List[Atom]**: list of Atom objects.
            - **Dict[Union[ResidueLabel, ResidueAuth], str]**:
              mapping of modified residues to their parent (standard) names.
            - **Dict[str, str]**:
              mapping from entity ID to one-letter sequence (if present).
            - **Dict[str, bool]**:
              mapping from entity ID to nucleic-acid flag.
    """
    data = _read_mmcif_data(cif)

    atoms_to_process: List[Atom] = []
    modified: Dict[Union[ResidueLabel, ResidueAuth], str] = {}
    sequence_by_entity: Dict[str, str] = {}
    is_nucleic_acid_by_entity: Dict[str, bool] = {}

    if data:
        atom_site = data[0].getObj("atom_site")
        mod_residue = data[0].getObj("pdbx_struct_mod_residue")
        entity_poly = data[0].getObj("entity_poly")
        entity = data[0].getObj("entity")

        if atom_site:
            for row in atom_site.getRowList():
                row_dict = dict(zip(atom_site.getAttributeList(), row))

                label_entity_id = _mmcif_value(row_dict.get("label_entity_id", None))
                label_chain_name = _mmcif_value(row_dict.get("label_asym_id", None))
                label_residue_number = try_parse_int(
                    _mmcif_value(row_dict.get("label_seq_id", None))
                )
                label_residue_name = _mmcif_value(row_dict.get("label_comp_id", None))
                auth_chain_name = _mmcif_value(row_dict.get("auth_asym_id", None))
                auth_residue_number = try_parse_int(
                    _mmcif_value(row_dict.get("auth_seq_id", None))
                )
                auth_residue_name = _mmcif_value(row_dict.get("auth_comp_id", None))
                insertion_code = _mmcif_value(row_dict.get("pdbx_PDB_ins_code", None))

                if label_chain_name is None and auth_chain_name is None:
                    logger.warning(
                        f"Skipping atom line with both label and auth chain names empty: {row}"
                    )
                    continue
                if label_residue_number is None and auth_residue_number is None:
                    raise RuntimeError(
                        f"Cannot parse an atom line with empty residue number: {row}"
                    )
                if label_residue_name is None and auth_residue_name is None:
                    raise RuntimeError(
                        f"Cannot parse an atom line with empty residue name: {row}"
                    )

                label = None
                if label_residue_number is not None and label_residue_name is not None:
                    label = ResidueLabel(
                        label_chain_name, label_residue_number, label_residue_name
                    )

                auth = None
                if auth_residue_number is not None and auth_residue_name is not None:
                    auth = ResidueAuth(
                        auth_chain_name,
                        auth_residue_number,
                        insertion_code,
                        auth_residue_name,
                    )

                if label is None and auth is None:
                    # this should not happen in a valid mmCIF file
                    # skipping the line
                    logger.debug(
                        f"Cannot parse an atom line without chain name, residue number, and residue name: {row}"
                    )
                    continue

                model = int(row_dict.get("pdbx_PDB_model_num", "1"))
                atom_name = row_dict["label_atom_id"]
                x = float(row_dict["Cartn_x"])
                y = float(row_dict["Cartn_y"])
                z = float(row_dict["Cartn_z"])

                occupancy = (
                    float(row_dict["occupancy"])
                    if "occupancy" in row_dict
                    and row_dict["occupancy"] not in (".", "?")
                    else None
                )

                atoms_to_process.append(
                    Atom(
                        label_entity_id,
                        label,
                        auth,
                        model,
                        atom_name,
                        x,
                        y,
                        z,
                        occupancy,
                    )
                )

        if mod_residue:
            for row in mod_residue.getRowList():
                row_dict = dict(zip(mod_residue.getAttributeList(), row))

                label_chain_name = _mmcif_value(row_dict.get("label_asym_id", None))
                label_residue_number = try_parse_int(
                    _mmcif_value(row_dict.get("label_seq_id", None))
                )
                label_residue_name = _mmcif_value(row_dict.get("label_comp_id", None))
                auth_chain_name = _mmcif_value(row_dict.get("auth_asym_id", None))
                auth_residue_number = try_parse_int(
                    _mmcif_value(row_dict.get("auth_seq_id", None))
                )
                auth_residue_name = _mmcif_value(row_dict.get("auth_comp_id", None))
                insertion_code = _mmcif_value(row_dict.get("PDB_ins_code", None))

                label = None
                if label_residue_number is not None and label_residue_name is not None:
                    label = ResidueLabel(
                        label_chain_name, label_residue_number, label_residue_name
                    )

                auth = None
                if auth_residue_number is not None and auth_residue_name is not None:
                    auth = ResidueAuth(
                        auth_chain_name,
                        auth_residue_number,
                        insertion_code,
                        auth_residue_name,
                    )

                # TODO: is processing this data for each model separately required?
                # model = row_dict.get('PDB_model_num', '1')
                standard_residue_name = _mmcif_value(
                    row_dict.get("parent_comp_id", "n")
                )
                if standard_residue_name is None:
                    standard_residue_name = "n"

                if label is not None:
                    modified[label] = standard_residue_name
                if auth is not None:
                    modified[auth] = standard_residue_name

        if entity_poly:
            for row in entity_poly.getRowList():
                row_dict = dict(zip(entity_poly.getAttributeList(), row))

                entity_id = _mmcif_value(row_dict.get("entity_id", None))
                type_ = _mmcif_value(row_dict.get("type", None))
                pdbx_seq_one_letter_code_can = _mmcif_value(
                    row_dict.get("pdbx_seq_one_letter_code_can", None)
                )

                if entity_id and type_:
                    is_nucleic_acid_by_entity[entity_id] = type_ in (
                        "peptide nucleic acid",
                        "polydeoxyribonucleotide",
                        "polydeoxyribonucleotide/polyribonucleotide hybrid",
                        "polyribonucleotide",
                    )

                if entity_id and pdbx_seq_one_letter_code_can:
                    sequence_by_entity[entity_id] = (
                        pdbx_seq_one_letter_code_can.replace("\n", "")
                    )

        if entity:
            for row in entity.getRowList():
                row_dict = dict(zip(entity.getAttributeList(), row))

                entity_id = _mmcif_value(row_dict.get("id", None))
                type_ = _mmcif_value(row_dict.get("type", None))

                if entity_id:
                    sequence_by_entity[entity_id] = sequence_by_entity.get(
                        entity_id, ""
                    )

                    if type_:
                        is_nucleic_acid_by_entity[entity_id] = (
                            is_nucleic_acid_by_entity.get(
                                entity_id,
                                type_
                                in (
                                    "peptide nucleic acid",
                                    "polydeoxyribonucleotide",
                                    "polydeoxyribonucleotide/polyribonucleotide hybrid",
                                    "polyribonucleotide",
                                ),
                            )
                        )

    atoms = filter_clashing_atoms(atoms_to_process)
    return atoms, modified, sequence_by_entity, is_nucleic_acid_by_entity


def _read_mmcif_data(cif: IO[str]):
    """Read an mmCIF file through the PDBx IoAdapter and return the data block."""
    cif.seek(0)

    try:
        content = cif.read()
    except io.UnsupportedOperation:
        if hasattr(cif, "name"):
            with open(cif.name, "r", encoding="utf-8") as handle:
                content = handle.read()
        else:
            raise
    if isinstance(content, bytes):
        content = content.decode("utf-8")

    content = re.sub(r"(^\s*data_)\s*$", r"\1unnamed", content, flags=re.MULTILINE)
    for axis in ("x", "y", "z"):
        content = re.sub(
            rf"(_atom_site\.)cartn_{axis}\b",
            rf"\1Cartn_{axis}",
            content,
            flags=re.IGNORECASE,
        )

    io_adapter = IoAdapterPy()
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".cif", delete=False) as temp:
        temp.write(content)
        temp_path = temp.name
    try:
        return io_adapter.readFile(temp_path)
    finally:
        os.remove(temp_path)


def parse_missing_residues_cif_block(block) -> List[MissingResidue]:
    """Parse unobserved/zero-occupancy residues from an mmCIF data block."""
    missing: List[MissingResidue] = []
    category = block.getObj("pdbx_unobs_or_zero_occ_residues")
    if category:
        for row in category.getRowList():
            row_dict = dict(zip(category.getAttributeList(), row))
            label_chain = _mmcif_value(row_dict.get("label_asym_id", None))
            label_number = try_parse_int(
                _mmcif_value(row_dict.get("label_seq_id", None))
            )
            label_name = _mmcif_value(row_dict.get("label_comp_id", None))
            auth_chain = _mmcif_value(row_dict.get("auth_asym_id", None))
            auth_number = try_parse_int(
                _mmcif_value(row_dict.get("auth_seq_id", None))
            )
            auth_name = _mmcif_value(row_dict.get("auth_comp_id", None))
            icode = _mmcif_value(row_dict.get("PDB_ins_code", None)) or _mmcif_value(
                row_dict.get("pdbx_PDB_ins_code", None)
            )
            name = auth_name or label_name or ""
            label = (
                ResidueLabel(label_chain, label_number, label_name or "")
                if label_chain is not None and label_number is not None
                else None
            )
            auth = (
                ResidueAuth(auth_chain, auth_number, icode, auth_name or "")
                if auth_chain is not None and auth_number is not None
                else None
            )
            missing.append(MissingResidue(label, auth, name))
    return missing


def parse_entity_poly_seq_cif_block(block) -> Dict[str, List[Tuple[int, str]]]:
    """Parse the ordered polymer blueprint from an mmCIF data block."""
    result: Dict[str, List[Tuple[int, str]]] = {}
    category = block.getObj("entity_poly_seq")
    if category:
        for row in category.getRowList():
            row_dict = dict(zip(category.getAttributeList(), row))
            entity_id = _mmcif_value(row_dict.get("entity_id", None))
            number = try_parse_int(_mmcif_value(row_dict.get("num", None)))
            mon_id = _mmcif_value(row_dict.get("mon_id", None))
            if entity_id is not None and number is not None and mon_id is not None:
                result.setdefault(entity_id, []).append((number, mon_id))
    for rows in result.values():
        rows.sort(key=lambda row: row[0])
    return result


def parse_entity_poly_seq_cif(cif: IO[str]) -> Dict[str, List[Tuple[int, str]]]:
    """Parse ``_entity_poly_seq`` from an mmCIF file."""
    data = _read_mmcif_data(cif)
    if not data:
        return {}
    return parse_entity_poly_seq_cif_block(data[0])


def parse_missing_residues_cif(cif: IO[str]) -> List[MissingResidue]:
    """Parse unobserved or zero-occupancy residues from an mmCIF file.

    Reads the ``_pdbx_unobs_or_zero_occ_residues`` category, which lists
    polymer residues that are part of the sequence but have no coordinates.
    """
    data = _read_mmcif_data(cif)
    if not data:
        return []
    return parse_missing_residues_cif_block(data[0])


def parse_missing_residues_pdb(pdb: IO[str]) -> List[MissingResidue]:
    """Parse unobserved residues reported in PDB REMARK 465 records.

    This is a best-effort parser: header and empty REMARK 465 lines are
    skipped, and only lines whose residue number parses as an integer are
    kept. Only auth-style identifiers are available in PDB files.
    """
    pdb.seek(0)

    try:
        content = pdb.read()
    except io.UnsupportedOperation:
        if hasattr(pdb, "name"):
            with open(pdb.name, "r", encoding="utf-8") as handle:
                content = handle.read()
        else:
            raise
    if isinstance(content, bytes):
        content = content.decode("utf-8")

    missing: List[MissingResidue] = []
    for line in content.splitlines():
        if not line.startswith("REMARK 465"):
            continue
        fields = line[len("REMARK 465") :].split()
        if len(fields) < 3:
            continue
        name, chain, number = fields[0], fields[1], fields[2]
        parsed_number = try_parse_int(number)
        if parsed_number is None:
            continue
        icode = fields[3] if len(fields) > 3 and fields[3] not in ("?", ".") else None
        missing.append(
            MissingResidue(
                None,
                ResidueAuth(chain, parsed_number, icode, name),
                name,
            )
        )
    return missing


def parse_pdb(
    pdb: IO[str],
) -> Tuple[
    List[Atom],
    Dict[Union[ResidueLabel, ResidueAuth], str],
    Dict[str, str],
    Dict[str, bool],
]:
    """Parse a PDB file into atoms and modification information.

    Args:
        pdb (IO[str]): Open file-like object with PDB content.

    Returns:
        tuple:
            A tuple containing:

            - **List[Atom]**: list of Atom objects.
            - **Dict[Union[ResidueLabel, ResidueAuth], str]**:
              mapping of modified residues to standard residue names.
            - **Dict[str, str]**:
              empty sequence-by-entity dictionary.
            - **Dict[str, bool]**:
              empty is-nucleic-acid-by-entity dictionary.
    """
    pdb.seek(0)
    atoms_to_process: List[Atom] = []
    modified: Dict[Union[ResidueLabel, ResidueAuth], str] = {}
    model = 1

    for line in pdb.readlines():
        if line.startswith("MODEL"):
            model = int(line[10:14].strip())
        elif line.startswith("ATOM") or line.startswith("HETATM"):
            atom_name = line[12:16].strip()
            residue_name = line[17:20].strip()
            chain_identifier = line[21]
            residue_number = int(line[22:26].strip())
            insertion_code = line[26] if line[26] != " " else None
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            occupancy = float(line[54:60].strip())
            auth = ResidueAuth(
                chain_identifier, residue_number, insertion_code, residue_name
            )

            atoms_to_process.append(
                Atom(None, None, auth, model, atom_name, x, y, z, occupancy)
            )
        elif line.startswith("MODRES"):
            original_name = line[12:15]
            chain_identifier = line[16]
            residue_number = int(line[18:22].strip())
            insertion_code = line[23]
            standard_residue_name = line[24:27].strip()
            auth = ResidueAuth(
                chain_identifier, residue_number, insertion_code, original_name
            )
            modified[auth] = standard_residue_name

    atoms = filter_clashing_atoms(atoms_to_process)
    return atoms, modified, {}, {}


def group_atoms(
    atoms: List[Atom],
    modified: Dict[Union[ResidueLabel, ResidueAuth], str],
    sequence_by_entity: Dict[str, str],
    is_nucleic_acid_by_entity: Dict[str, bool],
    nucleic_acid_only: bool,
    missing_residues: Optional[List[MissingResidue]] = None,
) -> Structure3D:
    """Group atoms into residues and build a Structure3D.

    This function merges atoms with the same residue identifiers, infers
    one-letter residue codes (using entity sequences and heuristics for
    nucleotides) and optionally filters to nucleic-acid residues only.

    Args:
        atoms (List[Atom]): Atoms to group.
        modified (Dict[Union[ResidueLabel, ResidueAuth], str]): Mapping for
            modified residues to their standard names.
        sequence_by_entity (Dict[str, str]): Mapping from entity ID to sequence.
        is_nucleic_acid_by_entity (Dict[str, bool]): Mapping from entity ID to
            nucleic-acid flag.
        nucleic_acid_only (bool): If True, keep only nucleic-acid residues.
        missing_residues (Optional[List[MissingResidue]]): Residues reported in
            the file header as unobserved or zero-occupancy, stored on the
            structure for downstream consumers.
    """
    if not atoms:
        return Structure3D(
            [],
            missing_residues=missing_residues or [],
            is_nucleic_acid_by_entity=is_nucleic_acid_by_entity,
        )

    key_previous = (atoms[0].label, atoms[0].auth, atoms[0].model)
    residue_atoms = [atoms[0]]
    residues: List[Residue3D] = []

    for atom in atoms[1:]:
        key = (atom.label, atom.auth, atom.model)
        if key == key_previous:
            residue_atoms.append(atom)
        else:
            label = key_previous[0]
            auth = key_previous[1]
            model = key_previous[2]
            entity_id = residue_atoms[-1].entity_id
            name = get_residue_name(auth, label, modified)
            one_letter_name = get_one_letter_name(
                entity_id, label, sequence_by_entity, name
            )

            if one_letter_name not in "ACGUTN":
                one_letter_name = detect_one_letter_name(residue_atoms)

            residues.append(
                Residue3D(
                    label, auth, model, one_letter_name, tuple(residue_atoms), name
                )
            )

            key_previous = key
            residue_atoms = [atom]

    label = key_previous[0]
    auth = key_previous[1]
    model = key_previous[2]
    entity_id = residue_atoms[-1].entity_id
    name = get_residue_name(auth, label, modified)
    one_letter_name = get_one_letter_name(entity_id, label, sequence_by_entity, name)

    if one_letter_name not in "ACGUTN":
        one_letter_name = detect_one_letter_name(residue_atoms)

    residues.append(
        Residue3D(label, auth, model, one_letter_name, tuple(residue_atoms), name)
    )

    if nucleic_acid_only:
        if is_nucleic_acid_by_entity:
            residues = [
                residue
                for residue in residues
                if (entity_id := residue.atoms[0].entity_id) is not None
                and is_nucleic_acid_by_entity.get(entity_id, False)
            ]
        else:
            residues = [residue for residue in residues if residue.is_nucleotide]

    return Structure3D(
        residues,
        missing_residues=missing_residues or [],
        sequence_by_entity=sequence_by_entity,
        is_nucleic_acid_by_entity=is_nucleic_acid_by_entity,
    )


def get_residue_name(
    auth: Optional[ResidueAuth],
    label: Optional[ResidueLabel],
    modified: Dict[Union[ResidueAuth, ResidueLabel], str],
) -> str:
    """Resolve residue name based on modification annotations and auth/label data.

    Args:
        auth (Optional[ResidueAuth]): Author-style residue identifier.
        label (Optional[ResidueLabel]): Label-style residue identifier.
        modified (Dict[Union[ResidueAuth, ResidueLabel], str]): Mapping of
            modified residues to standard names.

    Returns:
        str: Residue name (possibly standardised) or a generic placeholder.
    """
    if auth is not None and auth in modified:
        name = modified[auth].lower()
    elif label is not None and label in modified:
        name = modified[label].lower()
    elif auth is not None:
        name = auth.name
    elif label is not None:
        name = label.name
    else:
        # any nucleotide
        name = "n"
    return name


def get_one_letter_name(
    entity_id: Optional[str],
    label: Optional[ResidueLabel],
    sequence_by_entity: Dict[str, str],
    name: str,
) -> str:
    """Infer a one-letter residue code from entity sequence and residue name.

    The function first tries to read from the entity-level sequence, then falls
    back to simple heuristics based on residue name (RNA, DNA, last letter).

    Args:
        entity_id (Optional[str]): Entity ID for this residue.
        label (Optional[ResidueLabel]): Label-style residue identifier.
        sequence_by_entity (Dict[str, str]): Mapping from entity ID to sequence.
        name (str): Residue name candidate.

    Returns:
        str: One-letter residue code or a generic placeholder.
    """
    # try getting the value from _entity_poly first
    if entity_id is not None and label is not None and entity_id in sequence_by_entity:
        entity_id_str = cast(str, entity_id)
        return sequence_by_entity[entity_id_str][label.number - 1]
    # RNA
    if len(name) == 1:
        return name
    # DNA
    if len(name) == 2 and name[0].upper() == "D":
        return name[1]
    # try the last letter of the name
    if str.isalpha(name[-1]):
        return name[-1]
    # any nucleotide
    return "n"


def detect_one_letter_name(atoms: List[Atom]) -> str:
    """Guess a nucleotide one-letter code based on expected base atoms.

    A simple scoring scheme compares the observed atom names with expected
    base-atom sets in ``BASE_ATOMS`` for A, C, G, U, T.

    Args:
        atoms (List[Atom]): Atoms belonging to a single residue.

    Returns:
        str: Best-scoring nucleotide (A/C/G/U/T) or '?' if no match is found.
    """
    return detect_one_letter_name_from_names({atom.name for atom in atoms})


def detect_one_letter_name_from_names(atom_names: Set[str]) -> str:
    """Guess a nucleotide one-letter code from a set of atom names.

    Args:
        atom_names: Names of all atoms present in a single residue.

    Returns:
        str: Best-scoring nucleotide (A/C/G/U/T) or '?' if no match is found.
    """
    score = {}
    for candidate in "ACGUT":
        atom_names_expected = BASE_ATOMS[candidate]
        count = sum(1 for atom in atom_names_expected if atom in atom_names) / len(
            atom_names_expected
        )
        score[candidate] = count
    items = sorted(score.items(), key=lambda kv: kv[1], reverse=True)
    if items[0][1] == 0:
        return "?"
    return items[0][0]


def _mmcif_value(s: Optional[str]) -> Optional[str]:
    """Return *None* when *s* is an mmCIF missing-data marker (``?`` or ``.``).

    In mmCIF files, ``?`` means *unknown* and ``.`` means *inapplicable*.
    Both should be treated as absent/None in the data model.
    """
    if s in ("?", "."):
        return None
    return s


def try_parse_int(s: Optional[str]) -> Optional[int]:
    """Try to convert a string to int, returning None on failure.

    Args:
        s (str): String to parse.

    Returns:
        Parsed integer, or None if conversion fails.
    """
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _filter_clashing_atoms_single_model(
    atoms: List[Atom], clash_distance: float = 0.5
) -> List[Atom]:
    # First, remove duplicate atoms
    unique_atoms = {}

    for i, atom in enumerate(atoms):
        key = (atom.label, atom.auth, atom.name)
        if key not in unique_atoms or atom.occupancy > unique_atoms[key].occupancy:
            unique_atoms[key] = atom

    unique_atoms_list = list(unique_atoms.values())

    # If there are zero or one atoms, no clashes can occur
    if len(unique_atoms_list) <= 1:
        return unique_atoms_list

    # Now handle clashing atoms
    coords = np.array([(atom.x, atom.y, atom.z) for atom in unique_atoms_list])
    tree = KDTree(coords)

    pairs = tree.query_pairs(r=clash_distance)

    atoms_to_keep = set(range(len(unique_atoms_list)))

    for i, j in pairs:
        if (
            unique_atoms_list[i].occupancy is None
            or unique_atoms_list[j].occupancy is None
        ):
            continue
        if unique_atoms_list[i].occupancy > unique_atoms_list[j].occupancy:
            atoms_to_keep.discard(j)
        else:
            atoms_to_keep.discard(i)

    return [unique_atoms_list[i] for i in atoms_to_keep]


def filter_clashing_atoms(atoms: List[Atom], clash_distance: float = 0.5) -> List[Atom]:
    """Remove duplicate and clashing atoms per model, keeping the higher-occupancy ones.

    The function groups atoms by model, deduplicates atoms within each model by
    (label, auth, atom name) using occupancy, and then uses a KDTree to detect
    close contacts below the given distance and resolves them according to
    occupancy.

    Args:
        atoms (List[Atom]): Input list of atoms.
        clash_distance (float): Distance threshold (in Å) for detecting clashes.

    Returns:
        Filtered list of atoms.
    """
    atoms_by_model: Dict[int, List[Atom]] = {}
    for atom in atoms:
        atoms_by_model.setdefault(atom.model, []).append(atom)

    filtered: List[Atom] = []
    for model_atoms in atoms_by_model.values():
        filtered.extend(
            _filter_clashing_atoms_single_model(model_atoms, clash_distance)
        )
    return filtered
