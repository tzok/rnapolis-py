"""Tests for biological-assembly symmetry metadata and NAPAIR copy chains."""

import io

from rnapolis.adapters.napair import parse_napair_output
from rnapolis.common import ResidueAuth, ResidueLabel
from rnapolis.structure_index import StructureIndex
from rnapolis.symmetry import (
    Assembly,
    AssemblyGenerator,
    SymmetryInfo,
    SymmetryOperation,
    assembly_covers,
    attach_symmetry_copies,
    copy_chain_name,
    parse_oper_expression,
    read_symmetry_info,
)
from rnapolis.tertiary import Atom, Residue3D

IDENTITY = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
TWO_FOLD = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))


def make_residue(chain: str, number: int) -> Residue3D:
    label = ResidueLabel(chain, number, "A")
    auth = ResidueAuth(chain, number, None, "A")
    atoms = tuple(
        Atom(None, label, auth, 1, name, 0.0, 0.0, 0.0, 1.0)
        for name in ("P", "O5'", "O3'", "C1'", "N9")
    )
    return Residue3D(
        label,
        auth,
        1,
        "A",
        atoms,
        "A",
        nucleotide_hint=True,
    )


def make_assembly(chains=("A",)) -> Assembly:
    return Assembly(
        id="1",
        details="author_defined_assembly",
        oligomeric_count=2,
        generators=(
            AssemblyGenerator(
                oper_ids=frozenset({"1", "2"}),
                chains=frozenset(chains),
            ),
        ),
    )


def test_parse_oper_expression():
    assert parse_oper_expression("1,2") == frozenset({"1", "2"})
    assert parse_oper_expression("1,3-5") == frozenset({"1", "3", "4", "5"})
    assert parse_oper_expression("") == frozenset()


def test_assembly_covers_uses_operator_and_chain():
    assembly = make_assembly(chains=("A",))
    assert assembly_covers(assembly, "2", "A", "A")
    assert not assembly_covers(assembly, "2", "B", "A")
    assert not assembly_covers(assembly, "2", "A", "B")
    assert not assembly_covers(assembly, "9", "A", "A")


def test_read_symmetry_info_from_minimal_cif():
    cif = """data_test
#
loop_
_atom_site.group_PDB
_atom_site.id
ATOM 1
#
loop_
_pdbx_struct_oper_list.id
_pdbx_struct_oper_list.name
_pdbx_struct_oper_list.matrix[1][1]
_pdbx_struct_oper_list.matrix[1][2]
_pdbx_struct_oper_list.matrix[1][3]
_pdbx_struct_oper_list.matrix[2][1]
_pdbx_struct_oper_list.matrix[2][2]
_pdbx_struct_oper_list.matrix[2][3]
_pdbx_struct_oper_list.matrix[3][1]
_pdbx_struct_oper_list.matrix[3][2]
_pdbx_struct_oper_list.matrix[3][3]
_pdbx_struct_oper_list.vector[1]
_pdbx_struct_oper_list.vector[2]
_pdbx_struct_oper_list.vector[3]
1 1_555 1 0 0 0 1 0 0 0 1 0 0 0
2 2_555 -1 0 0 0 1 0 0 0 -1 0 0 0
#
loop_
_pdbx_struct_assembly_gen.assembly_id
_pdbx_struct_assembly_gen.oper_expression
_pdbx_struct_assembly_gen.asym_id_list
1 1,2 A
#
loop_
_pdbx_struct_assembly.id
_pdbx_struct_assembly.details
_pdbx_struct_assembly.oligomeric_count
1 author_defined_assembly 2
#
"""
    info = read_symmetry_info(io.StringIO(cif))
    assert set(info.operations) == {"1", "2"}
    assert info.operations["2"].name == "2_555"
    assert info.assemblies["1"].generators[0].oper_ids == frozenset({"1", "2"})
    assert info.assemblies["1"].generators[0].chains == frozenset({"A"})
    assert info.preferred_assembly_id() == "1"


def test_attach_symmetry_copies_clones_residues(tmp_path):
    structure = StructureIndex([make_residue("A", 1), make_residue("A", 2)])
    copies = {("A", copy_chain_name("A", "2")): "2"}
    cloned = attach_symmetry_copies(structure, copies)

    assert cloned == 2
    assert len(structure.residues) == 4
    assert structure.copy_chains["A#2"] == {
        "copy_of": "A",
        "symmetry_id": "2",
    }
    assert structure.find_residue(ResidueLabel("A#2", 1, "A"), None) is not None


def test_parse_napair_output_moves_symmetry_partner_to_copy_chain(tmp_path):
    structure = StructureIndex([make_residue("A", 1), make_residue("A", 2)])
    info = SymmetryInfo(
        operations={
            "1": SymmetryOperation("1", "1_555", IDENTITY, (0.0, 0.0, 0.0)),
            "2": SymmetryOperation("2", "2_555", TWO_FOLD, (0.0, 0.0, 0.0)),
        },
        assemblies={"1": make_assembly()},
    )
    csv_path = tmp_path / "TEST.csv"
    csv_path.write_text(
        "pdbid,model,family,label_comp_id1,label_asym_id1,label_seq_id1,"
        "auth_seq_id1,auth_comp_id1,auth_asym_id1,label_comp_id2,"
        "label_asym_id2,label_seq_id2,auth_seq_id2,auth_comp_id2,"
        "auth_asym_id2,label_alt_id1,label_alt_id2,symmetry_id1,"
        "symmetry_operation1\n"
        "TEST,1,cWW,A,A,1,1,A,A,A,A,2,2,A,A,,,2,2_555\n"
    )

    interactions = parse_napair_output(
        [str(csv_path)],
        structure,
        symmetry=info,
        assembly_id="1",
    )

    assert len(interactions.base_pairs) == 1
    pair = interactions.base_pairs[0]
    assert pair.nt1.chain == "A#2"
    assert pair.nt2.chain == "A"
    assert structure.copy_chains["A#2"]["symmetry_id"] == "2"
    assert len(structure.residues) == 4
