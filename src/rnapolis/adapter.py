#! /usr/bin/env python
import argparse
import logging
import os
from enum import Enum
from typing import List, Tuple

from rnapolis.adapters.barnaba import parse_barnaba_output
from rnapolis.adapters.bpnet import parse_bpnet_output
from rnapolis.adapters.dssr import parse_dssr_output
from rnapolis.adapters.fr3d import parse_fr3d_output
from rnapolis.adapters.maxit import parse_maxit_output
from rnapolis.adapters.mc_annotate import parse_mcannotate_output
from rnapolis.adapters.napair import is_napair_file, parse_napair_output
from rnapolis.adapters.rnaview import parse_rnaview_output
from rnapolis.annotator import (
    add_common_output_arguments,
    handle_output_arguments,
)
from rnapolis.common import BaseInteractions, Structure2D
from rnapolis.contracts import StructureLike
from rnapolis.structure_index import read_structure_index
from rnapolis.symmetry import SymmetryInfo, read_symmetry_info
from rnapolis.tertiary import (
    Mapping2D3D,
    extract_secondary_structure,
)
from rnapolis.util import handle_input_file


class ExternalTool(Enum):
    FR3D = "fr3d"
    DSSR = "dssr"
    RNAVIEW = "rnaview"
    BPNET = "bpnet"
    MAXIT = "maxit"
    BARNABA = "barnaba"
    MCANNOTATE = "mc-annotate"
    NAPAIR = "napair"
    DNATCO = "dnatco"  # deprecated alias for NAPAIR


logging.basicConfig(level=os.getenv("LOGLEVEL", "INFO").upper())


NAPAIR_SUFFIXES = (
    ".csv",
    ".csv.gz",
    ".json",
    ".json.gz",
    ".jsonl",
    ".jsonl.gz",
    ".jsonnd",
    ".jsonnd.gz",
)


def auto_detect_tool(external_files: List[str]) -> ExternalTool:
    """
    Auto-detect the external tool based on file patterns.

    Args:
        external_files: List of external tool output file paths

    Returns:
        ExternalTool enum value based on detected patterns
    """
    if not external_files:
        return ExternalTool.MAXIT

    for file_path in external_files:
        basename = os.path.basename(file_path)

        # Check for FR3D pattern
        if basename.endswith("basepair_detail.txt"):
            return ExternalTool.FR3D

        # Check for RNAView pattern
        if basename.endswith(".out"):
            return ExternalTool.RNAVIEW

        # Check for BPNet pattern
        if basename.endswith("basepair.json"):
            return ExternalTool.BPNET

        # Check for MC-Annotate pattern
        if basename.endswith("stdout.txt"):
            return ExternalTool.MCANNOTATE

        # Check for Barnaba pattern
        if "pairing" in basename or "stacking" in basename:
            return ExternalTool.BARNABA

        # Check content of NAPAIR output files (CSV, JSON, or JSON Lines)
        if basename.endswith(NAPAIR_SUFFIXES) and is_napair_file(file_path):
            return ExternalTool.NAPAIR

        # Check for JSON files (DSSR)
        if basename.endswith(".json"):
            return ExternalTool.DSSR

    # Default to MAXIT if no patterns match
    return ExternalTool.MAXIT


def parse_external_output(
    file_paths: List[str],
    tool: ExternalTool,
    structure3d: StructureLike,
    altloc: str = "first",
    model: int = 1,
    symmetry: SymmetryInfo | None = None,
    assembly_id: str | None = None,
    full_assembly: bool = False,
) -> BaseInteractions:
    """
    Parse the output from an external tool (FR3D, DSSR, etc.) and convert it to BaseInteractions.

    Args:
        file_paths: List of paths to external tool output files
        tool: The external tool that generated the output
        structure3d: The 3D structure parsed from PDB/mmCIF
        altloc: Alternative-location policy for NAPAIR input (``first`` or ``skip``)
        model: NAPAIR model number to keep (default 1; 0 keeps all models)
        symmetry: Operator/assembly metadata for the structure
        assembly_id: Biological assembly to keep (NAPAIR only)
        full_assembly: Also materialise copies without NAPAIR pairs (NAPAIR only)

    Returns:
        BaseInteractions object containing the interactions found by the external tool
    """
    if tool == ExternalTool.FR3D:
        return parse_fr3d_output(file_paths, structure3d)
    elif tool == ExternalTool.DSSR:
        return parse_dssr_output(file_paths, structure3d)
    elif tool == ExternalTool.MAXIT:
        return parse_maxit_output(file_paths, structure3d)
    elif tool == ExternalTool.BPNET:
        return parse_bpnet_output(file_paths, structure3d)
    elif tool == ExternalTool.RNAVIEW:
        return parse_rnaview_output(file_paths, structure3d)
    elif tool == ExternalTool.BARNABA:
        return parse_barnaba_output(file_paths, structure3d)
    elif tool == ExternalTool.MCANNOTATE:
        return parse_mcannotate_output(file_paths, structure3d)
    elif tool in (ExternalTool.NAPAIR, ExternalTool.DNATCO):
        if tool == ExternalTool.DNATCO:
            logging.warning("'dnatco' is a deprecated alias for 'napair'")
        return parse_napair_output(
            file_paths,
            structure3d,
            altloc=altloc,
            model=model,
            symmetry=symmetry,
            assembly_id=assembly_id,
            full_assembly=full_assembly,
        )
    else:
        raise ValueError(f"Unsupported external tool: {tool}")


def process_external_tool_output(
    structure3d: StructureLike,
    external_file_paths: List[str],
    tool: ExternalTool,
    input_file_path: str,
    decompose_pseudoknot_free: bool = False,
    complete_sequence: bool = True,
    detect_strand_breaks: bool = True,
    altloc: str = "first",
    model: int = 1,
    symmetry: SymmetryInfo | None = None,
    assembly_id: str | None = None,
    full_assembly: bool = False,
) -> Tuple[Structure2D, Mapping2D3D]:
    """
    Process external tool output and create a secondary structure representation.

    This function can be used from other code to process external tool outputs
    and get a Structure2D object with the secondary structure information.

    Args:
        structure3d: The structure parsed from PDB/mmCIF
        external_file_paths: List of paths to external tool output files (empty for MAXIT)
        tool: The external tool that generated the output (FR3D, DSSR, etc.)
        input_file_path: Path to the input file (used when external_file_paths is empty)
        decompose_pseudoknot_free: If True, structural elements are decomposed from the
            pseudoknot-free structure while retaining pseudoknot characters in
            dot-bracket strings. Pseudoknotted stems are reported separately.
        complete_sequence: If True, represent the full polymer sequence (insert
            unobserved/non-nucleotide positions as unpaired '-' entries).
        detect_strand_breaks: If True, detect connectivity-based strand breaks.
        altloc: Alternative-location policy for NAPAIR input: ``"first"``
            (default) keeps one conformer, ``"skip"`` drops every altloc row.
        model: NAPAIR model number to keep (default 1; 0 keeps all models).
        symmetry: Operator/assembly metadata for the structure.
        assembly_id: Biological assembly to keep (NAPAIR only).
        full_assembly: Also materialise copies without NAPAIR pairs (NAPAIR only).

    Returns:
        A tuple containing the Structure2D object and the Mapping2D3D object.
    """
    # Parse external tool output
    if not external_file_paths:
        # For MAXIT or when no external files are provided, use the input file
        file_paths_to_process = [input_file_path]
    elif tool == ExternalTool.MCANNOTATE or tool == ExternalTool.RNAVIEW:
        # MC-Annotate and RNAView requires both the stdout and the PDB file
        file_paths_to_process = external_file_paths + [input_file_path]
    else:
        # Process all external files
        file_paths_to_process = external_file_paths

    base_interactions = parse_external_output(
        file_paths_to_process,
        tool,
        structure3d,
        altloc=altloc,
        model=model,
        symmetry=symmetry,
        assembly_id=assembly_id,
        full_assembly=full_assembly,
    )

    # Extract secondary structure using the external tool's interactions
    return extract_secondary_structure(
        structure3d,
        base_interactions,
        complete_sequence=complete_sequence,
        detect_strand_breaks=detect_strand_breaks,
        decompose_pseudoknot_free=decompose_pseudoknot_free,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Path to PDB or mmCIF file")
    parser.add_argument(
        "external_files",
        nargs="*",
        help="Path(s) to external tool output file(s) (FR3D, DSSR, etc.)",
    )
    parser.add_argument(
        "--tool",
        choices=[t.value for t in ExternalTool],
        help="External tool that generated the output file (auto-detected if not specified)",
    )
    parser.add_argument(
        "--complete-sequence",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "represent the full polymer sequence in the BPSEQ: unobserved "
            "residues and modelled non-nucleotide positions are inserted as "
            "unpaired entries and rendered as '-' in dot-bracket notation "
            "(default: enabled)"
        ),
    )
    parser.add_argument(
        "--detect-strand-breaks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "detect strand breaks from missing O3'-P covalent links between "
            "adjacent modelled residues (default: enabled)"
        ),
    )
    add_common_output_arguments(parser)
    parser.add_argument(
        "--altloc",
        choices=["first", "skip"],
        default="first",
        help=(
            "alternative-location policy for NAPAIR input: keep the first "
            "conformer label and drop the others (default), or skip every "
            "row that mentions an alternative location"
        ),
    )
    parser.add_argument(
        "--model",
        type=int,
        default=1,
        help=(
            "NAPAIR model number to keep (default: 1); use 0 to keep all "
            "models"
        ),
    )
    parser.add_argument(
        "--symmetry",
        choices=["skip", "biological"],
        default="skip",
        help=(
            "NAPAIR symmetry policy: skip every symmetry-generated row "
            "(default), or keep rows that belong to --assembly and move the "
            "symmetry partner to a synthetic copy chain (e.g. A#2)"
        ),
    )
    parser.add_argument(
        "--assembly",
        help=(
            "biological assembly id to keep; requires --symmetry biological. "
            "Use --list-assemblies to see the available ids"
        ),
    )
    parser.add_argument(
        "--full-assembly",
        action="store_true",
        help=(
            "with --symmetry biological, also materialise assembly copies "
            "that carry no NAPAIR pair"
        ),
    )
    parser.add_argument(
        "--list-assemblies",
        action="store_true",
        help="print the structure's biological assemblies as TSV and exit",
    )
    args = parser.parse_args()

    if args.symmetry == "biological" and args.assembly is None:
        parser.error("--symmetry biological requires --assembly ID")
    if args.assembly is not None and args.symmetry != "biological":
        parser.error("--assembly requires --symmetry biological")

    file = handle_input_file(args.input)
    symmetry_info = None
    if args.symmetry == "biological" or args.list_assemblies:
        symmetry_info = read_symmetry_info(file)

    if args.list_assemblies:
        if symmetry_info is None or not symmetry_info.assemblies:
            return
        preferred = symmetry_info.preferred_assembly_id()
        print("# assembly_id\tdetails\toligomeric_count\tpreferred")
        for assembly_id in sorted(
            symmetry_info.assemblies,
            key=lambda value: (
                int(value) if value.isdigit() else 10**9,
                value,
            ),
        ):
            assembly = symmetry_info.assemblies[assembly_id]
            print(
                f"{assembly.id}\t{assembly.details}\t"
                f"{assembly.oligomeric_count}\t"
                f"{int(assembly.id == preferred)}"
            )
        return

    structure = read_structure_index(file, None)

    # Auto-detect tool if not specified
    if args.tool is not None:
        tool = ExternalTool(args.tool)
    else:
        tool = auto_detect_tool(args.external_files)
        logging.info(f"Auto-detected tool: {tool.value}")

    # Process external tool output files and get secondary structure
    # Always call process_external_tool_output, even for MAXIT (empty external files)
    structure2d, mapping = process_external_tool_output(
        structure,
        args.external_files,
        tool,
        args.input,
        args.decompose_pseudoknot_free,
        args.complete_sequence,
        args.detect_strand_breaks,
        args.altloc,
        args.model,
        symmetry_info,
        args.assembly,
        args.full_assembly,
    )

    if symmetry_info is not None and args.assembly is not None:
        assembly = symmetry_info.assemblies.get(args.assembly)
        if assembly is not None:
            structure2d.assembly = {
                "id": assembly.id,
                "details": assembly.details,
                "oligomeric_count": assembly.oligomeric_count,
                "preferred": (
                    assembly.id == symmetry_info.preferred_assembly_id()
                ),
            }

    handle_output_arguments(args, structure2d, mapping, args.input)


if __name__ == "__main__":
    main()
