"""Regression tests for zero-length elements and sequence completion.

The two behaviours locked in here are:

* a "single strand" must contain at least one unpaired nucleotide, so the
  all-paired ``(``, ``)``, ``)(``, ``((`` and ``))`` fragments produced at
  strand breaks or between abutting helices are never emitted;
* a zero-linker loop (a multi-way junction whose strands are exclusively
  paired boundary residues) is a real structural element and must be kept.
"""

from rnapolis.common import (
    BaseInteractions,
    BasePair,
    BpSeq,
    DotBracket,
    Entry,
    LeontisWesthof,
    MissingResidue,
    MultiStrandDotBracket,
    Residue,
    ResidueAuth,
    ResidueLabel,
)
from rnapolis.tertiary import Atom, Residue3D, Structure3D, extract_secondary_structure


def build_bpseq(pairs, sequence, strand_breaks=None):
    pair_map = {}
    for i, j in pairs:
        pair_map[i] = j
        pair_map[j] = i
    entries = [
        Entry(index, sequence[index - 1], pair_map.get(index, 0))
        for index in range(1, len(sequence) + 1)
    ]
    return BpSeq(entries, strand_breaks=strand_breaks)


def assert_no_all_paired_single_strands(bpseq, single_strands):
    for single_strand in single_strands:
        segment = bpseq.entries[
            single_strand.strand.first - 1 : single_strand.strand.last
        ]
        assert any(entry.pair == 0 for entry in segment), (
            f"all-paired fragment emitted as a single strand: {single_strand}"
        )


def pure_stem_loops(loops):
    return [
        loop
        for loop in loops
        if all(set(strand.structure) <= {"(", ")"} for strand in loop.strands)
    ]


def test_all_paired_fragments_are_not_single_strands():
    # Two abutting helices with a zero-nucleotide linker.  The boundary
    # residues are all paired, so no fragment is a real single strand.
    bpseq = build_bpseq([(1, 5), (2, 4), (6, 10), (7, 9)], "A" * 10)
    stems, single_strands, hairpins, loops = bpseq.elements

    assert len(stems) == 2
    assert_no_all_paired_single_strands(bpseq, single_strands)
    assert single_strands == []


def test_single_strands_at_break_are_not_emitted():
    # Blunt duplex: residues 1-13 pair 26..14.  A break between 13 and 14
    # used to produce SingleStrand3p 13 13 and SingleStrand5p 14 14, although
    # both residues are part of the stem.
    sequence = "A" * 26
    pairs = [(i, 27 - i) for i in range(1, 14)]
    bpseq = build_bpseq(pairs, sequence, strand_breaks=[13])
    stems, single_strands, hairpins, loops = bpseq.elements

    assert len(stems) == 1
    assert hairpins == []
    assert single_strands == []
    assert_no_all_paired_single_strands(bpseq, single_strands)


def test_real_tails_are_still_single_strands():
    # A genuine 5' tail (with unpaired nucleotides) must survive the guard.
    bpseq = build_bpseq([(5, 12), (6, 11), (7, 10), (8, 9)], "A" * 12)
    stems, single_strands, hairpins, loops = bpseq.elements

    assert [(s.strand.first, s.strand.last) for s in single_strands] == [(1, 5)]
    assert single_strands[0].is5p is True
    assert single_strands[0].is3p is False
    assert single_strands[0].contains_unobserved is False
    assert_no_all_paired_single_strands(bpseq, single_strands)


def test_zero_linker_four_way_junction_loop_is_kept():
    # Minimal zero-nucleotide 4-way junction: four all-paired strands, no
    # unpaired linker nucleotides.  This is a real loop, not four single
    # strands.
    sequence = "A" * 8
    structure = "(()()())"
    bpseq = BpSeq.from_dotbracket(DotBracket(sequence, structure))
    stems, single_strands, hairpins, loops = bpseq.elements

    found = pure_stem_loops(loops)
    assert len(found) == 1
    assert len(found[0].strands) == 4
    assert found[0].contains_unobserved is False
    assert [(s.first, s.last) for s in found[0].strands] == [
        (1, 2),
        (3, 4),
        (5, 6),
        (7, 8),
    ]
    assert single_strands == []


def _residue(label_number, name, letter, entity_id="1", nucleotide=True, atoms=()):
    label = ResidueLabel("A", label_number, name)
    auth = ResidueAuth("A", label_number, None, name)
    return Residue3D(
        label,
        auth,
        1,
        letter,
        atoms,
        name,
        nucleotide_hint=nucleotide,
        entity_id_hint=entity_id,
    )


def _pair(residue_i, residue_j):
    return BasePair(
        Residue(residue_i.label, residue_i.auth),
        Residue(residue_j.label, residue_j.auth),
        LeontisWesthof.cWW,
        None,
    )


def test_unobserved_loop_is_inserted_and_rendered_as_dash():
    """Unobserved loop residues are unpaired BpSeq entries and '-' chars."""
    first = _residue(1, "DG", "G")
    last = _residue(4, "DC", "C")
    missing = [
        MissingResidue(
            ResidueLabel("A", 2, "DA"),
            ResidueAuth("A", 2, None, "DA"),
            "DA",
        ),
        MissingResidue(
            ResidueLabel("A", 3, "DG"),
            ResidueAuth("A", 3, None, "DG"),
            "DG",
        ),
    ]
    structure = Structure3D(
        [first, last],
        missing_residues=missing,
        sequence_by_entity={"1": "GAGC"},
        entity_poly_seq={"1": [(1, "DG"), (2, "DA"), (3, "DG"), (4, "DC")]},
    )
    interactions = BaseInteractions([_pair(first, last)], [], [], [], [])

    structure2d, mapping = extract_secondary_structure(structure, interactions)

    assert mapping.bpseq.sequence == "GAGC"
    assert [entry.observed for entry in mapping.bpseq.entries] == [
        True,
        False,
        False,
        True,
    ]
    assert mapping.bpseq.entries[0].pair == 4
    assert mapping.bpseq.entries[1].pair == 0
    assert mapping.bpseq.entries[2].pair == 0
    assert structure2d.dot_bracket.splitlines()[-1] == "(--)"
    assert [(h.strand.first, h.strand.last) for h in structure2d.hairpins] == [(1, 4)]
    assert structure2d.hairpins[0].strand.structure == "(--)"
    assert structure2d.hairpins[0].contains_unobserved is True
    assert mapping.bpseq_status == {
        1: "modelled",
        2: "unobserved",
        3: "unobserved",
        4: "modelled",
    }


def test_modelled_non_nucleotide_position_is_rendered_as_dash():
    """A modelled linker (e.g. S02 in 1cs7) is a '-' position, not a loop."""
    first = _residue(1, "DG", "G")
    linker = _residue(2, "S02", "X", nucleotide=False)
    last = _residue(3, "DC", "C")
    structure = Structure3D(
        [first, linker, last],
        sequence_by_entity={"1": "GXC"},
        entity_poly_seq={"1": [(1, "DG"), (2, "S02"), (3, "DC")]},
    )
    interactions = BaseInteractions([_pair(first, last)], [], [], [], [])

    structure2d, mapping = extract_secondary_structure(structure, interactions)

    assert mapping.bpseq.sequence == "GXC"
    assert [entry.observed for entry in mapping.bpseq.entries] == [True, False, True]
    assert structure2d.dot_bracket.splitlines()[-1] == "(-)"
    assert mapping.bpseq_status[2] == "non_nucleotide"


def test_complete_sequence_can_be_disabled():
    first = _residue(1, "DG", "G")
    linker = _residue(2, "S02", "X", nucleotide=False)
    last = _residue(3, "DC", "C")
    structure = Structure3D(
        [first, linker, last],
        sequence_by_entity={"1": "GXC"},
        entity_poly_seq={"1": [(1, "DG"), (2, "S02"), (3, "DC")]},
    )
    interactions = BaseInteractions([_pair(first, last)], [], [], [], [])

    structure2d, mapping = extract_secondary_structure(
        structure, interactions, complete_sequence=False
    )

    assert mapping.bpseq.sequence == "GC"
    assert all(entry.observed for entry in mapping.bpseq.entries)
    assert structure2d.dot_bracket.splitlines()[-1] == "()"


def _atom(name, x=0.0, y=0.0, z=0.0):
    label = ResidueLabel("A", 1, name)
    auth = ResidueAuth("A", 1, None, name)
    return Atom("1", label, auth, 1, name, x, y, z, None)


def test_connectivity_break_detected_for_missing_phosphate():
    first = _residue(1, "DG", "G", atoms=(_atom("O3'"),))
    second = _residue(2, "DC", "C", atoms=(_atom("C1'"),))  # no 5' P
    structure = Structure3D([first, second])
    empty = BaseInteractions([], [], [], [], [])

    _, mapping = extract_secondary_structure(structure, empty)
    assert mapping.bpseq.strand_breaks == [1]

    _, mapping_without = extract_secondary_structure(
        structure, empty, detect_strand_breaks=False
    )
    assert mapping_without.bpseq.strand_breaks in (None, [])


def test_connectivity_is_not_tested_across_inserted_residues():
    first = _residue(1, "DG", "G", atoms=(_atom("O3'"),))
    last = _residue(3, "DC", "C", atoms=(_atom("C1'"),))  # no 5' P
    missing = [
        MissingResidue(
            ResidueLabel("A", 2, "DA"),
            ResidueAuth("A", 2, None, "DA"),
            "DA",
        )
    ]
    structure = Structure3D(
        [first, last],
        missing_residues=missing,
        sequence_by_entity={"1": "GAC"},
        entity_poly_seq={"1": [(1, "DG"), (2, "DA"), (3, "DC")]},
    )
    empty = BaseInteractions([], [], [], [], [])

    _, mapping = extract_secondary_structure(structure, empty)

    # The unobserved residue between the two modelled positions means the
    # distance is explained by missing coordinates, not by a strand break.
    assert mapping.bpseq.strand_breaks in (None, [])


def test_multistrand_dot_bracket_accepts_dashes():
    multi = MultiStrandDotBracket.from_multiline_string(
        ">A\nGAGC\n(--)\n"
    )

    assert multi.structure == "(--)"
    bpseq = BpSeq.from_dotbracket(multi)
    assert [entry.observed for entry in bpseq.entries] == [True, False, False, True]
    assert bpseq.entries[0].pair == 4


def test_multistrand_dot_bracket_accepts_lowercase_and_unknown_letters():
    multi = MultiStrandDotBracket.from_multiline_string(
        ">A\ngaX?\n(--)\n"
    )

    assert multi.sequence == "gaX?"
    assert multi.structure == "(--)"
    assert [entry.sequence for entry in BpSeq.from_dotbracket(multi).entries] == [
        "g",
        "a",
        "X",
        "?",
    ]


def test_dot_bracket_dash_round_trip():
    bpseq = BpSeq.from_dotbracket(DotBracket("GAGC", "(--)"))

    assert [entry.observed for entry in bpseq.entries] == [True, False, False, True]
    assert bpseq.entries[0].pair == 4
    assert bpseq.entries[1].pair == 0
    assert bpseq.dot_bracket.structure == "(--)"
