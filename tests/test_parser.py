import gzip
import io

from rnapolis.parser import read_3d_structure


def test_nucleic_acid_only():
    with open("tests/184D.cif") as f:
        structure3d = read_3d_structure(f, 1, nucleic_acid_only=False)
    assert len(structure3d.residues) == 114

    with open("tests/184D.cif") as f:
        structure3d = read_3d_structure(f, 1, nucleic_acid_only=True)
    assert len(structure3d.residues) == 14


def test_1ato():
    with open("tests/1ATO.pdb") as f:
        structure3d = read_3d_structure(f)
    sequence = "".join([residue.one_letter_name for residue in structure3d.residues])
    assert sequence == "GGCACCUCCUCGCGGUGCC"


def test_4qln_no_duplicate_atoms():
    for ext in (".pdb", ".cif"):
        with open(f"tests/4qln{ext}") as f:
            structure3d = read_3d_structure(f)

        chain_a = [r for r in structure3d.residues if r.auth.chain == "A"]
        residues_to_check = [r for r in chain_a if r.auth.number in (18, 19, 20)]

        for residue in residues_to_check:
            atom_names = [atom.name for atom in residue.atoms]
            assert len(atom_names) == len(set(atom_names)), (
                f"Duplicate atoms found in residue {residue.auth}"
            )


def test_1gid():
    expected_sequence = "GAAUUGCGGGAAAGGGGUCAACAGCCGUUCAGUACCAAGUCUCAGGGGAAACUUUGAGAUGGCCUUGCAAAGGGUAUGGUAAUAAGCUGACGGACAUGGUCCUAACCACGCAGCCAAGUCCUAAGUCAACAGAUCUUCUGUUGAUAUGGAUGCAGUUC"

    with gzip.open("tests/1gid.cif.gz", "rt") as f:
        structure3d = read_3d_structure(f, nucleic_acid_only=True)

    residues_a = [r for r in structure3d.residues if r.auth.chain == "A"]
    residues_b = [r for r in structure3d.residues if r.auth.chain == "B"]
    assert len(residues_a) == len(expected_sequence)
    assert len(residues_b) == len(expected_sequence)

    actual_sequence_a = "".join([residue.one_letter_name for residue in residues_a])
    actual_sequence_b = "".join([residue.one_letter_name for residue in residues_b])
    assert actual_sequence_a == expected_sequence
    assert actual_sequence_b == expected_sequence


def test_missing_residues_from_pdb_remark_465():
    with open("tests/4qln.pdb") as f:
        structure3d = read_3d_structure(f)

    missing = [
        (r.chain, r.number, r.one_letter_name) for r in structure3d.missing_residues
    ]
    assert ("A", 1, "G") in missing
    assert ("A", 17, "A") in missing
    assert ("A", 38, "U") in missing
    assert all(r.label is None for r in structure3d.missing_residues)
    assert len(structure3d.sequence_by_entity) == 0


def test_missing_residues_from_mmcif_header():
    with open("tests/1a9n.cif") as f:
        structure3d = read_3d_structure(f)

    missing = [
        (r.chain, r.number, r.one_letter_name) for r in structure3d.missing_residues
    ]
    assert ("A", 1, "M") in missing
    assert ("A", 164, "G") in missing
    assert ("A", 176, "R") in missing
    # entity sequences come from the header and are exposed for downstream use
    assert any(
        len(sequence) > 100 for sequence in structure3d.sequence_by_entity.values()
    )


def test_missing_residues_empty_when_header_absent():
    with open("tests/184D.cif") as f:
        structure3d = read_3d_structure(f)

    assert structure3d.missing_residues == []


def test_multimodel_mmcif_preserves_distinct_models():
    # Two models within 0.2 Å (< 0.5 Å clash threshold) to verify both dedup and KDTree are per-model
    cif = "\n".join(
        [
            "data_MULTIMODEL",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_comp_id",
            "_atom_site.auth_asym_id",
            "_atom_site.auth_atom_id",
            "_atom_site.pdbx_PDB_model_num",
            "ATOM 1 P P . G A 1 1 ? 1.000 2.000 3.000 1.00 0.00 1 G A P 1",
            "ATOM 2 P P . G A 1 1 ? 1.200 2.000 3.000 1.00 0.00 1 G A P 2",
        ]
    )
    s1 = read_3d_structure(io.StringIO(cif), model=1)
    s2 = read_3d_structure(io.StringIO(cif), model=2)
    assert s1.residues[0].model == 1
    assert s2.residues[0].model == 2
    assert s1.residues[0].atoms[0].x == 1.0
    assert s2.residues[0].atoms[0].x == 1.2


def test_multimodel_pdb_preserves_distinct_models():
    pdb = "\n".join(
        [
            "MODEL        1",
            "ATOM      1  P     G A   1       1.000   2.000   3.000  1.00  0.00           P",
            "ENDMDL",
            "MODEL        2",
            "ATOM      1  P     G A   1       1.200   2.000   3.000  1.00  0.00           P",
            "ENDMDL",
        ]
    )
    s1 = read_3d_structure(io.StringIO(pdb), model=1)
    s2 = read_3d_structure(io.StringIO(pdb), model=2)
    assert s1.residues[0].model == 1
    assert s2.residues[0].model == 2
    assert s1.residues[0].atoms[0].x == 1.0
    assert s2.residues[0].atoms[0].x == 1.2
