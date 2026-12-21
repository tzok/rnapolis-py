"""Tests for NAPASCO scores and Leontis-Westhof edge conflict resolution."""

import csv

import orjson

from rnapolis.adapters.napair import parse_napair_output
from rnapolis.common import (
    BasePair,
    LeontisWesthof,
    Residue,
    ResidueAuth,
    ResidueLabel,
    Saenger,
    resolve_base_pair_conflicts,
)
from rnapolis.structure_index import StructureIndex
from rnapolis.tertiary import Atom, Residue3D


def make_residue(chain: str, number: int, name: str) -> Residue3D:
    label = ResidueLabel(chain, number, name)
    auth = ResidueAuth(chain, number, None, name)
    atoms = tuple(
        Atom(None, label, auth, 1, atom_name, 0.0, 0.0, 0.0, 1.0)
        for atom_name in ("P", "O5'", "O3'", "C1'", "N9")
    )
    return Residue3D(
        label,
        auth,
        1,
        name,
        atoms,
        name,
        nucleotide_hint=True,
    )


def residue(chain: str, number: int, name: str) -> Residue:
    return Residue(
        ResidueLabel(chain, number, name),
        ResidueAuth(chain, number, None, name),
    )


def write_napair_csv(path, rows):
    fieldnames = [
        "pdbid",
        "model",
        "family",
        "label_comp_id1",
        "label_asym_id1",
        "label_seq_id1",
        "auth_seq_id1",
        "auth_comp_id1",
        "auth_asym_id1",
        "label_comp_id2",
        "label_asym_id2",
        "label_seq_id2",
        "auth_seq_id2",
        "auth_comp_id2",
        "auth_asym_id2",
        "label_alt_id1",
        "label_alt_id2",
        "symmetry_id1",
        "symmetry_operation1",
        "symmetry_id2",
        "symmetry_operation2",
        "napasco",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            base = {field: "" for field in fieldnames}
            base.update(
                {
                    "pdbid": "TEST",
                    "model": "1",
                    "label_asym_id1": "A",
                    "auth_asym_id1": "A",
                    "label_asym_id2": "A",
                    "auth_asym_id2": "A",
                    "symmetry_id1": "1",
                    "symmetry_id2": "1",
                }
            )
            base.update(row)
            writer.writerow(base)


def test_napasco_selects_one_pair_per_watson_crick_edge(tmp_path):
    structure = StructureIndex(
        [
            make_residue("A", 1, "A"),
            make_residue("A", 2, "U"),
            make_residue("A", 3, "U"),
            make_residue("A", 4, "U"),
        ]
    )
    csv_path = tmp_path / "test.csv"
    write_napair_csv(
        csv_path,
        [
            {
                "family": "cWW",
                "label_comp_id1": "A",
                "label_seq_id1": "1",
                "auth_seq_id1": "1",
                "auth_comp_id1": "A",
                "label_comp_id2": "U",
                "label_seq_id2": "2",
                "auth_seq_id2": "2",
                "auth_comp_id2": "U",
                "napasco": "1.26",
            },
            {
                "family": "cWW",
                "label_comp_id1": "A",
                "label_seq_id1": "1",
                "auth_seq_id1": "1",
                "auth_comp_id1": "A",
                "label_comp_id2": "U",
                "label_seq_id2": "3",
                "auth_seq_id2": "3",
                "auth_comp_id2": "U",
                "napasco": "0.02",
            },
            {
                "family": "cWH",
                "label_comp_id1": "U",
                "label_seq_id1": "4",
                "auth_seq_id1": "4",
                "auth_comp_id1": "U",
                "label_comp_id2": "A",
                "label_seq_id2": "1",
                "auth_seq_id2": "1",
                "auth_comp_id2": "A",
                "napasco": "3.5",
            },
        ],
    )

    interactions = parse_napair_output([str(csv_path)], structure)

    assert len(interactions.base_pairs) == 2
    cww = [pair for pair in interactions.base_pairs if pair.lw == LeontisWesthof.cWW]
    assert len(cww) == 1
    assert cww[0].nt1.label.number == 1
    assert cww[0].nt2.label.number == 2
    assert cww[0].napasco == 1.26
    assert any(
        pair.lw == LeontisWesthof.cWH and pair.napasco == 3.5
        for pair in interactions.base_pairs
    )


def test_resolve_conflicts_is_greedy_and_uses_different_edges():
    a1 = residue("A", 1, "A")
    u2 = residue("A", 2, "U")
    u3 = residue("A", 3, "U")
    u4 = residue("A", 4, "U")
    u5 = residue("A", 5, "U")

    pairs = [
        BasePair(a1, u2, LeontisWesthof.cWW, Saenger.XIX, napasco=2.0),
        BasePair(a1, u3, LeontisWesthof.cWW, Saenger.XIX, napasco=5.0),
        BasePair(u2, u4, LeontisWesthof.cWW, Saenger.XIX, napasco=1.0),
        BasePair(u5, a1, LeontisWesthof.cWH, Saenger.XIX, napasco=99.0),
    ]

    kept = resolve_base_pair_conflicts(pairs)

    # u5(W)-a1(H) survives because it uses a1's Hoogsteen edge; a1(W)-u3
    # wins over a1(W)-u2; u2(W)-u4 then uses two free edges.
    assert [(pair.nt1.label.number, pair.nt2.label.number) for pair in kept] == [
        (1, 3),
        (2, 4),
        (5, 1),
    ]


def test_resolve_conflicts_handles_missing_scores_and_duplicates():
    a1 = residue("A", 1, "A")
    u2 = residue("A", 2, "U")

    pairs = [
        BasePair(a1, u2, LeontisWesthof.cWW, Saenger.XIX, napasco=None),
        BasePair(a1, u2, LeontisWesthof.cWW, Saenger.XIX, napasco=float("nan")),
        BasePair(a1, u2, LeontisWesthof.cWW, Saenger.XIX, napasco=4.0),
    ]

    kept = resolve_base_pair_conflicts(pairs)

    assert len(kept) == 1
    assert kept[0].napasco == 4.0


def test_napasco_is_preserved_in_json():
    pair = BasePair(
        residue("A", 1, "A"),
        residue("A", 2, "U"),
        LeontisWesthof.cWW,
        Saenger.XIX,
        napasco=1.26,
    )

    data = orjson.loads(orjson.dumps(pair))

    assert data["napasco"] == 1.26
