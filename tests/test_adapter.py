import csv
import inspect
import argparse
import json

from pathlib import Path

import pytest

from rnapolis.adapter import ExternalTool, process_external_tool_output
from rnapolis.annotator import add_common_output_arguments
from rnapolis.parser import read_3d_structure
from rnapolis.util import handle_input_file


def test_removed_adapter_options_are_not_exposed():
    """Adapter API and shared CLI no longer expose gap/geometry experiments."""
    assert "find_gaps" not in inspect.signature(process_external_tool_output).parameters

    parser = argparse.ArgumentParser()
    add_common_output_arguments(parser)
    options = {option for action in parser._actions for option in action.option_strings}
    assert "--pml" not in options
    assert "--inter-stem-csv" not in options


def test_adapter_fr3d():
    """Test adapter with FR3D output for 1A4D structure."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"
    fr3d_path = test_dir / "1A4D_1_A-B-basepair_detail.txt"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(fr3d_path)],
        ExternalTool.FR3D,
        str(cif_path),
    )

    # Check the dot-bracket output
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......(((((((...
>strand_B
UCCCCAUGCGAGAGUAGGCC
..))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_bpnet():
    """Test adapter with BPNet output for 1A4D structure."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"
    bpnet_path = test_dir / "1A4D_1_A-B-input_basepair.json"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(bpnet_path)],
        ExternalTool.BPNET,
        str(cif_path),
    )

    # Check the dot-bracket output
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......(((((((...
>strand_B
UCCCCAUGCGAGAGUAGGCC
..))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_rnaview():
    """Test adapter with RNAView output for 1A4D structure."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"
    rnaview_path = test_dir / "1A4D_1_A-B-input.cif.out"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(rnaview_path)],
        ExternalTool.RNAVIEW,
        str(cif_path),
    )

    # Check the dot-bracket output
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......(((((((...
>strand_B
UCCCCAUGCGAGAGUAGGCC
..))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_rnaview_gz():
    """Test adapter with RNAView output and a gzipped mmCIF structure input."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif.gz"
    rnaview_path = test_dir / "1A4D_1_A-B-input.cif.out"

    # Read 3D structure (handle_input_file transparently decompresses .gz)
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output, passing the .cif.gz path as input_file_path
    _, mapping = process_external_tool_output(
        structure3d,
        [str(rnaview_path)],
        ExternalTool.RNAVIEW,
        str(cif_path),
    )

    # The gzipped structure input must produce the same result as the plain one
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......(((((((...
>strand_B
UCCCCAUGCGAGAGUAGGCC
..))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_maxit():
    """Test adapter with MAXIT output for 1A4D structure."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"
    maxit_path = test_dir / "1A4D_1_A-B-output.cif"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(maxit_path)],
        ExternalTool.MAXIT,
        str(cif_path),
    )

    # Check the dot-bracket output
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......((((((((..
>strand_B
UCCCCAUGCGAGAGUAGGCC
.)))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_maxit_gz():
    """Test adapter with MAXIT output delivered as a gzipped mmCIF file."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"
    maxit_path = test_dir / "1A4D_1_A-B-output.cif.gz"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output, passing the gzipped MAXIT output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(maxit_path)],
        ExternalTool.MAXIT,
        str(cif_path),
    )

    # The gzipped MAXIT output must produce the same result as the plain one
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......((((((((..
>strand_B
UCCCCAUGCGAGAGUAGGCC
.)))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_dssr():
    """Test adapter with DSSR output for 1A4D structure."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"
    dssr_path = test_dir / "1A4D_1_A-B-dssr.json"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(dssr_path)],
        ExternalTool.DSSR,
        str(cif_path),
    )

    # Check the dot-bracket output
    expected_dot_bracket = """>strand_A
GGCCGAUGGUAGUGUGGGGUC
((((.......((((((((..
>strand_B
UCCCCAUGCGAGAGUAGGCC
.)))))))).......))))"""

    assert mapping.dot_bracket == expected_dot_bracket


def test_adapter_auto_detection():
    """Test that auto-detection works correctly for different file types."""
    test_dir = Path(__file__).parent

    # Test auto-detection for each tool
    test_cases = [
        (test_dir / "1A4D_1_A-B-basepair_detail.txt", ExternalTool.FR3D),
        (test_dir / "1A4D_1_A-B-input_basepair.json", ExternalTool.BPNET),
        (test_dir / "1A4D_1_A-B-input.cif.out", ExternalTool.RNAVIEW),
        (test_dir / "1A4D_1_A-B-output.cif", ExternalTool.MAXIT),
        (test_dir / "1A4D_1_A-B-dssr.json", ExternalTool.DSSR),
        (test_dir / "napair/1ehz/1ehz.csv", ExternalTool.NAPAIR),
        (test_dir / "napair/1ehz/1ehz.json", ExternalTool.NAPAIR),
        (test_dir / "napair/1ehz/1ehz.jsonl", ExternalTool.NAPAIR),
    ]

    from rnapolis.adapter import auto_detect_tool

    for file_path, expected_tool in test_cases:
        detected_tool = auto_detect_tool([str(file_path)])
        assert detected_tool == expected_tool, (
            f"Auto-detection failed for {file_path}: expected {expected_tool}, got {detected_tool}"
        )


def test_adapter_auto_detection_napair_filtered_header(tmp_path):
    """Detect filtered NAPAIR CSVs independent of column order and extras."""
    from rnapolis.adapter import auto_detect_tool

    header = [
        "family",
        "auth_seq_id1",
        "label_asym_id1",
        "label_comp_id1",
        "auth_comp_id1",
        "label_seq_id1",
        "auth_asym_id1",
        "pdbid",
        "model",
        "auth_seq_id2",
        "label_asym_id2",
        "label_comp_id2",
        "auth_comp_id2",
        "label_seq_id2",
        "auth_asym_id2",
        "additional_export_column",
    ]
    csv_path = tmp_path / "filtered.csv"
    csv_path.write_text(",".join(header) + "\n", encoding="utf-8")

    assert auto_detect_tool([str(csv_path)]) == ExternalTool.NAPAIR


def test_adapter_auto_detection_legacy_short_name_csv_not_napair(tmp_path):
    """Legacy short-name CSVs (chain/nr/res) are no longer auto-detected as NAPAIR."""
    from rnapolis.adapter import auto_detect_tool

    header = [
        "pdbid",
        "model",
        "family",
        "class",
        "chain1",
        "nr1",
        "res1",
        "chain2",
        "nr2",
        "res2",
    ]
    csv_path = tmp_path / "legacy.csv"
    csv_path.write_text(",".join(header) + "\n", encoding="utf-8")

    assert auto_detect_tool([str(csv_path)]) == ExternalTool.MAXIT


def test_napair_parser_preserves_label_and_auth_residues():
    """Parse label/auth identifiers and normalize an empty insertion code."""
    from rnapolis.adapters.napair import _parse_residues
    from rnapolis.common import ResidueAuth, ResidueLabel

    row = {
        "label_asym_id1": "A",
        "label_seq_id1": 15,
        "label_comp_id1": "G",
        "auth_asym_id1": "A",
        "auth_seq_id1": 15,
        "auth_comp_id1": "G",
        "pdbx_PDB_ins_code1": None,
        "label_asym_id2": "A",
        "label_seq_id2": 48,
        "label_comp_id2": "C",
        "auth_asym_id2": "A",
        "auth_seq_id2": 48,
        "auth_comp_id2": "C",
        "pdbx_PDB_ins_code2": "?",
    }

    residue1, residue2 = _parse_residues(row)

    assert residue1.label == ResidueLabel("A", 15, "G")
    assert residue1.auth == ResidueAuth("A", 15, None, "G")
    assert residue2.label == ResidueLabel("A", 48, "C")
    assert residue2.auth == ResidueAuth("A", 48, None, "C")

    # NAPAIR's JSON output omits null keys entirely, so a missing insertion
    # code key must behave like an empty CSV field
    json_row = dict(row)
    del json_row["pdbx_PDB_ins_code1"]
    del json_row["pdbx_PDB_ins_code2"]

    json_residue1, json_residue2 = _parse_residues(json_row)

    assert json_residue1.auth == ResidueAuth("A", 15, None, "G")
    assert json_residue2.auth == ResidueAuth("A", 48, None, "C")


def test_adapter_empty_files_maxit():
    """Test adapter with empty external files (should default to MAXIT)."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "1A4D_1_A-B.cif"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process with empty external files (should use MAXIT with input file)
    structure2d, mapping = process_external_tool_output(
        structure3d,
        [],  # Empty external files
        ExternalTool.MAXIT,
        str(cif_path),
    )

    # Should still produce some output (even if empty interactions)
    assert mapping.dot_bracket is not None
    assert structure2d is not None


@pytest.mark.parametrize(
    "external_file",
    ["1ehz.csv", "1ehz.json", "1ehz.jsonl"],
)
def test_adapter_napair(external_file):
    """Test adapter with NAPAIR output for 1EHZ structure."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "napair/1ehz/1ehz.cif"
    napair_path = test_dir / "napair/1ehz" / external_file

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, mapping = process_external_tool_output(
        structure3d,
        [str(napair_path)],
        ExternalTool.NAPAIR,
        str(cif_path),
    )

    # Check the dot-bracket output
    expected_dot_bracket = """>strand_A
GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA
(((((((..((((........)))).((((.........)))).....(((((.......))))))))))))...."""

    assert mapping.dot_bracket == expected_dot_bracket

    if napair_path.suffix == ".csv":
        with open(napair_path) as f:
            i = sum(1 for _ in csv.DictReader(f))
    elif napair_path.suffix == ".jsonl":
        with open(napair_path) as f:
            i = sum(1 for line in f if line.strip())
    else:
        with open(napair_path) as f:
            data = json.load(f)
        i = sum(len(value) for value in data.values() if isinstance(value, list))

    # Check that the number of base pairs matches
    assert len(mapping.base_pairs2d) == i
    assert len(mapping.base_pairs) == i * 2


def _write_napair_subset(tmp_path, requested):
    """Write a NAPAIR CSV with selected 1EHZ rows and modified altloc/symmetry fields."""
    test_dir = Path(__file__).parent
    source = test_dir / "napair/1ehz/1ehz.csv"
    with open(source, newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        source_rows = list(reader)

    by_pair = {}
    for row in source_rows:
        key = tuple(
            sorted((int(row["label_seq_id1"]), int(row["label_seq_id2"])))
        )
        by_pair.setdefault(key, row)

    rows = []
    for (first, last), alt1, alt2, symmetry in requested:
        row = dict(by_pair[(min(first, last), max(first, last))])
        row["label_alt_id1"] = alt1
        row["label_alt_id2"] = alt2
        row["symmetry_operation1"] = symmetry
        row["symmetry_operation2"] = ""
        rows.append(row)

    path = tmp_path / "napair-altloc.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_napair_altloc_first_keeps_one_conformer_and_skips_symmetry(tmp_path):
    """The default altloc policy keeps the first conformer; symmetry is always skipped."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "napair/1ehz/1ehz.cif"
    napair_path = _write_napair_subset(
        tmp_path,
        [
            ((1, 72), "A", "A", ""),
            ((1, 72), "B", "B", ""),
            ((2, 71), "", "A", ""),
            ((2, 71), "", "B", ""),
            ((3, 70), "", "", "2_555"),
            ((3, 70), "", "", ""),
        ],
    )

    structure3d = read_3d_structure(handle_input_file(str(cif_path)), None)

    _, mapping_first = process_external_tool_output(
        structure3d,
        [str(napair_path)],
        ExternalTool.NAPAIR,
        str(cif_path),
    )
    assert len(mapping_first.base_pairs2d) == 3

    _, mapping_skip = process_external_tool_output(
        structure3d,
        [str(napair_path)],
        ExternalTool.NAPAIR,
        str(cif_path),
        altloc="skip",
    )
    assert len(mapping_skip.base_pairs2d) == 1


def test_adapter_dnatco_deprecated_alias():
    """The deprecated 'dnatco' tool name dispatches to the NAPAIR parser."""
    test_dir = Path(__file__).parent
    cif_path = test_dir / "napair/1ehz/1ehz.cif"
    napair_path = test_dir / "napair/1ehz/1ehz.csv"

    # Read 3D structure
    file = handle_input_file(str(cif_path))
    structure3d = read_3d_structure(file, None)

    # Process external tool output
    _, napair_mapping = process_external_tool_output(
        structure3d,
        [str(napair_path)],
        ExternalTool.NAPAIR,
        str(cif_path),
    )
    _, dnatco_mapping = process_external_tool_output(
        structure3d,
        [str(napair_path)],
        ExternalTool.DNATCO,
        str(cif_path),
    )

    assert dnatco_mapping.dot_bracket == napair_mapping.dot_bracket
    assert dnatco_mapping.bpseq == napair_mapping.bpseq
