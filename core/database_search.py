"""
Database Search for AAAIM

Handles database searches for annotation candidates.
Currently supports ChEBI, extensible to other databases.
"""

import os
import re
import gzip
import json
import lzma
from pathlib import Path
import sys
from contextlib import contextmanager
from contextvars import ContextVar

# Make repo root importable when this module is executed directly (e.g. via debugger)
# or when the working directory is not the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
import pickle
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple
from dataclasses import dataclass
import logging
from collections import Counter, defaultdict
import chromadb
from chromadb.utils import embedding_functions
from utils.constants import (
    REF_CHEBI2FORMULA,
    REF_CHEBI2LABEL,
    REF_CHEBI_STRUCTURE,
    REF_NAMES2CHEBI,
    REF_NCBIGENE2LABEL,
    REF_NAMES2NCBIGENE,
    REF_UNIPROT2LABEL,
    REF_NAMES2UNIPROT,
)
from utils.constants import REF_CHEBI2KEGG_COMPOUND, REF_KEGG_REACTION2NAME, REF_KEGG2EC, REF_KEGG_REACTION_FEATURES
# from utils.constants import SYNONYM_WORDS_TO_REMOVE
from core.data_types import Recommendation
from core.reaction.kegg_definition import extract_classifications


logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)

# Global ChromaDB client cache to avoid conflicts
_CHROMADB_CLIENTS = {}

# Cache for loaded dictionaries
_CHEBI_CLEANNAMES_DICT: Optional[Dict[str, List[str]]] = None
_CHEBI_LABEL_DICT: Optional[Dict[str, str]] = None
_CHEBI_FORMULA_DICT: Optional[Dict[str, str]] = None
_CHEBI_STRUCTURE_DICT: Optional[Dict[str, Dict[str, Optional[str]]]] = None
_NCBIGENE_NAMES_DICT: Optional[Dict[str, List[str]]] = None
_NCBIGENE_LABEL_DICT: Optional[Dict[str, str]] = None
_UNIPROT_NAMES_DICT: Optional[Dict[str, List[str]]] = None
_UNIPROT_LABEL_DICT: Optional[Dict[str, str]] = None
_CHEBI2KEGG_DICT: Optional[Dict[str, str]] = None
_KEGG_REACTION2NAME_DICT: Optional[Dict[str, str]] = None
_KEGG2EC_DICT: Optional[Dict[str, Dict[str, List[str]]]] = None
_KEGG_REACTION_FEATURES_DICT: Optional[Dict[str, Dict[str, Any]]] = None
_NORMALIZED_TAXON_NAMES_CACHE: Dict[Tuple[str, Optional[str], Optional[str]], Dict[str, List[str]]] = {}
_UNIPROT_REFERENCE_DIR: ContextVar[Optional[Path]] = ContextVar(
    "uniprot_reference_dir", default=None
)

def get_data_dir() -> Path:
    """Get the path to the AAAIM data directory."""
    current_dir = Path(__file__).parent.parent
    return current_dir / "data"


def _uniprot_data_dir() -> Path:
    return _UNIPROT_REFERENCE_DIR.get() or get_data_dir() / "uniprot"


@contextmanager
def use_uniprot_reference_dir(directory: Optional[str] = None):
    """Temporarily select alternate UniProt dictionaries for direct retrieval."""
    if directory is None:
        yield
        return
    path = Path(directory).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"UniProt reference directory not found: {path}")
    token = _UNIPROT_REFERENCE_DIR.set(path)
    try:
        yield
    finally:
        _UNIPROT_REFERENCE_DIR.reset(token)

def load_chebi_cleannames_dict() -> Dict[str, List[str]]:
    """
    Load the ChEBI clean names to ChEBI ID dictionary.

    Returns:
        Dictionary mapping clean names to lists of ChEBI IDs
    """
    global _CHEBI_CLEANNAMES_DICT

    if _CHEBI_CLEANNAMES_DICT is None:
        data_file = get_data_dir() / "chebi" / REF_NAMES2CHEBI

        if not data_file.exists():
            raise FileNotFoundError(f"ChEBI cleannames data file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _CHEBI_CLEANNAMES_DICT = pickle.load(f)

    return _CHEBI_CLEANNAMES_DICT

def load_chebi_label_dict() -> Dict[str, str]:
    """
    Load the ChEBI ID to label dictionary.

    Returns:
        Dictionary mapping ChEBI IDs to their labels
    """
    global _CHEBI_LABEL_DICT

    if _CHEBI_LABEL_DICT is None:
        data_file = get_data_dir() / "chebi" / REF_CHEBI2LABEL

        if not data_file.exists():
            raise FileNotFoundError(f"ChEBI label data file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _CHEBI_LABEL_DICT = pickle.load(f)

    return _CHEBI_LABEL_DICT


def load_chebi_formula_dict() -> Dict[str, str]:
    """Load ChEBI identifiers mapped to hydrogen-independent formulas."""
    global _CHEBI_FORMULA_DICT

    if _CHEBI_FORMULA_DICT is None:
        data_file = get_data_dir() / "chebi" / REF_CHEBI2FORMULA
        if not data_file.exists():
            raise FileNotFoundError(f"ChEBI formula data file not found: {data_file}")
        with lzma.open(data_file, "rb") as handle:
            _CHEBI_FORMULA_DICT = pickle.load(handle)
    return _CHEBI_FORMULA_DICT


def load_chebi_structure_dict() -> Dict[str, Dict[str, Optional[str]]]:
    """Load ChEBI structure metadata, including canonical SMILES when known."""
    global _CHEBI_STRUCTURE_DICT

    if _CHEBI_STRUCTURE_DICT is None:
        data_file = get_data_dir() / "chebi" / REF_CHEBI_STRUCTURE
        if not data_file.exists():
            raise FileNotFoundError(f"ChEBI structure data file not found: {data_file}")
        with gzip.open(data_file, "rt", encoding="utf-8") as handle:
            _CHEBI_STRUCTURE_DICT = json.load(handle)
    return _CHEBI_STRUCTURE_DICT

def load_ncbigene_names_dict(tax_id: str = None) -> Dict[str, List[str]]:
    """
    Load the NCBI gene names to NCBI gene ID dictionary.

    Args:
        tax_id: If provided, loads organism-specific reference file.
                If None, tries to load the old combined file for backwards compatibility.

    Returns:
        Dictionary mapping clean names to lists of NCBI gene IDs
    """
    global _NCBIGENE_NAMES_DICT

    # Use a cache key that includes tax_id to handle multiple organisms
    cache_key = f"ncbigene_names_{tax_id or 'combined'}"

    # Check if we have this specific version cached
    if not hasattr(load_ncbigene_names_dict, '_cache'):
        load_ncbigene_names_dict._cache = {}

    if cache_key in load_ncbigene_names_dict._cache:
        return load_ncbigene_names_dict._cache[cache_key]

    if tax_id:
        # Load organism-specific file
        data_file = get_data_dir() / "ncbigene" / f"names2ncbigene_tax{tax_id}_protein-coding.lzma"
    else:
        # Try to load combined file
        data_file = get_data_dir() / "ncbigene" / REF_NAMES2NCBIGENE

    if not data_file.exists():
        if tax_id:
            raise FileNotFoundError(f"NCBI gene names data file not found for tax_id {tax_id}: {data_file}")
        else:
            raise FileNotFoundError(f"NCBI gene names data file not found: {data_file}")

    with lzma.open(data_file, 'rb') as f:
        names_dict = pickle.load(f)

    # Cache the result
    load_ncbigene_names_dict._cache[cache_key] = names_dict

    return names_dict

def load_ncbigene_label_dict(tax_id: Any = None) -> Dict[str, str]:
    """
    Load the NCBI gene ID to label dictionary.

    Returns:
        Dictionary mapping NCBI gene IDs to their labels
    """
    global _NCBIGENE_LABEL_DICT

    if _NCBIGENE_LABEL_DICT is None:
        data_file = get_data_dir() / "ncbigene" / REF_NCBIGENE2LABEL

        if not data_file.exists():
            raise FileNotFoundError(f"NCBI gene label data file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _NCBIGENE_LABEL_DICT = pickle.load(f)

    if not tax_id:
        return _NCBIGENE_LABEL_DICT
    labels = dict(_NCBIGENE_LABEL_DICT)
    tax_ids = tax_id if isinstance(tax_id, list) else [tax_id]
    for tid in tax_ids:
        specific = get_data_dir() / "ncbigene" / f"ncbigene2label_tax{tid}_protein-coding.lzma"
        if specific.exists():
            with lzma.open(specific, "rb") as handle:
                labels.update(pickle.load(handle))
    return labels

def load_uniprot_names_dict(tax_id: str = None) -> Dict[str, List[str]]:
    """
    Load the UniProt clean names to UniProt ID dictionary.

    Args:
        tax_id: If provided, loads organism-specific reference file.
                If None, tries to load the old combined file for backwards compatibility.

    Returns:
        Dictionary mapping clean names to lists of UniProt IDs
    """
    global _UNIPROT_NAMES_DICT

    # Use a cache key that includes tax_id to handle multiple organisms
    cache_key = f"uniprot_names_{_uniprot_data_dir()}_{tax_id or 'combined'}"

    # Check if we have this specific version cached
    if not hasattr(load_uniprot_names_dict, '_cache'):
        load_uniprot_names_dict._cache = {}

    if cache_key in load_uniprot_names_dict._cache:
        return load_uniprot_names_dict._cache[cache_key]

    if tax_id:
        # Load organism-specific file
        data_file = _uniprot_data_dir() / f"names2uniprot_tax{tax_id}.lzma"
    else:
        # Try to load combined file
        data_file = _uniprot_data_dir() / REF_NAMES2UNIPROT

    if not data_file.exists():
        if tax_id:
            raise FileNotFoundError(f"UniProt names data file not found for tax_id {tax_id}: {data_file}")
        else:
            raise FileNotFoundError(f"UniProt names data file not found: {data_file}")

    with lzma.open(data_file, 'rb') as f:
        names_dict = pickle.load(f)

    # Cache the result
    load_uniprot_names_dict._cache[cache_key] = names_dict

    return names_dict

def load_uniprot_label_dict(tax_id: Any = None) -> Dict[str, str]:
    """
    Load the UniProt ID to label dictionary.

    Args:
        tax_id: If provided, loads an organism-specific reference file. A
                list of taxonomy identifiers merges the corresponding files.
                If None, loads the combined reference file.

    Returns:
        Dictionary mapping UniProt IDs to their labels
    """
    if isinstance(tax_id, list):
        labels: Dict[str, str] = {}
        for tid in tax_id:
            labels.update(load_uniprot_label_dict(tax_id=tid))
        return labels

    cache_key = f"uniprot_labels_{_uniprot_data_dir()}_{tax_id or 'combined'}"
    if not hasattr(load_uniprot_label_dict, "_cache"):
        load_uniprot_label_dict._cache = {}
    if cache_key in load_uniprot_label_dict._cache:
        return load_uniprot_label_dict._cache[cache_key]

    if tax_id:
        # Load organism-specific file
        data_file = _uniprot_data_dir() / f"uniprot2label_tax{tax_id}.lzma"
    else:
        # Try to load combined file
        data_file = _uniprot_data_dir() / REF_UNIPROT2LABEL

    if not data_file.exists():
        if tax_id:
            raise FileNotFoundError(f"UniProt label data file not found for tax_id {tax_id}: {data_file}")
        else:
            raise FileNotFoundError(f"UniProt label data file not found: {data_file}")

    with lzma.open(data_file, 'rb') as f:
        label_dict = pickle.load(f)

    load_uniprot_label_dict._cache[cache_key] = label_dict
    return label_dict


def _load_uniprot_entry_names(tax_id: str) -> Dict[str, List[str]]:
    """Load accession-specific names when a gene label denotes multiple proteins."""
    if not hasattr(_load_uniprot_entry_names, "_cache"):
        _load_uniprot_entry_names._cache = {}
    cache = _load_uniprot_entry_names._cache
    cache_key = (str(_uniprot_data_dir()), str(tax_id))
    if cache_key not in cache:
        data_file = _uniprot_data_dir() / f"uniprot2names_tax{tax_id}.lzma"
        with lzma.open(data_file, "rb") as handle:
            cache[cache_key] = pickle.load(handle)
    return cache[cache_key]


def load_chebi2kegg_dict() -> Dict[str, str]:
    """
    Load the reference ChEBI → KEGG compound mapping (pickled).

    Values are typically a single KEGG compound id but may be lists where one
    ChEBI maps to several compounds. For graph/scoring code, normalize with
    ``hierarchy_relaxation.merge_chebi_to_kegg_mapping``.

    Returns:
        Raw mapping as loaded from disk (ChEBI id → KEGG id(s)).
    """
    global _CHEBI2KEGG_DICT

    if _CHEBI2KEGG_DICT is None:
        data_file = get_data_dir() / "kegg" / REF_CHEBI2KEGG_COMPOUND

        if not data_file.exists():
            raise FileNotFoundError(f"ChEBI to KEGG compound mapping file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _CHEBI2KEGG_DICT = pickle.load(f)

    return _CHEBI2KEGG_DICT

def load_kegg_label_dict():
    # For KEGG reaction annotation, we don't currently maintain a species/reaction-id → label
    # dictionary analogous to ChEBI/NCBIGene/UniProt. Returning an empty dict keeps downstream
    # code paths consistent (callers expect a mapping with ``.get``).
    return {}

def load_kegg_reaction2name_dict() -> Dict[str, str]:
    """
    Load the KEGG reaction ID to name dictionary.

    Returns:
        Dictionary mapping KEGG reaction IDs to their names
    """
    global _KEGG_REACTION2NAME_DICT

    if _KEGG_REACTION2NAME_DICT is None:
        data_file = get_data_dir() / "kegg" / REF_KEGG_REACTION2NAME

        if not data_file.exists():
            raise FileNotFoundError(f"KEGG reaction to name mapping file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _KEGG_REACTION2NAME_DICT = pickle.load(f)

    return _KEGG_REACTION2NAME_DICT

def load_kegg2ec_dict() -> Dict[str, Dict[str, List[str]]]:
    """
    Load the KEGG ID to EC number mapping dictionary.

    Returns:
        Dictionary mapping KEGG IDs to EC numbers with additional metadata
    """
    global _KEGG2EC_DICT

    if _KEGG2EC_DICT is None:
        data_file = get_data_dir() / "kegg" / REF_KEGG2EC

        if not data_file.exists():
            raise FileNotFoundError(f"KEGG to EC mapping file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _KEGG2EC_DICT = pickle.load(f)

    return _KEGG2EC_DICT

def load_kegg_reaction_features_dict() -> Dict[str, Dict[str, Any]]:
    """
    Load the parsed KEGG reactions dictionary containing detailed reaction features.

    The dictionary contains information about KEGG reactions including:
        {'R01600': {
            'ENTRY': 'R01600                      Reaction',
            'NAME': 'ATP:beta-D-glucose 6-phosphotransferase',
            'DEFINITION': 'ATP + beta-D-Glucose <=> ADP + beta-D-Glucose 6
            'EQUATION': 'C00002 + C00221 <=> C00008 + C01172',
            'RCLASS': 'RC00002  C00002_C00008\nRC00017  C00221_C01172',
            'ENZYME': '2.7.1.1         2.7.1.2',
            'PATHWAY': 'rn00010  Glycolysis / Gluconeogenesis\nrn01100
            'BRITE': 'Enzymatic reactions [BR:br08201]\n2. Transferase
            'ORTHOLOGY': 'K00844  hexokinase [EC:2.7.1.1]\nK00845  glucoki
            }
        }

    Returns:
        Dictionary mapping KEGG reaction IDs to their feature dictionaries
    """
    global _KEGG_REACTION_FEATURES_DICT

    if _KEGG_REACTION_FEATURES_DICT is None:
        data_file = get_data_dir() / "kegg" / REF_KEGG_REACTION_FEATURES

        if not data_file.exists():
            raise FileNotFoundError(f"KEGG reaction features data file not found: {data_file}")

        with lzma.open(data_file, 'rb') as f:
            _KEGG_REACTION_FEATURES_DICT = pickle.load(f)

    return _KEGG_REACTION_FEATURES_DICT


def remove_symbols(text: str) -> str:
    """
    Remove all characters except numbers and letters.

    Args:
        text: Input text to clean

    Returns:
        Text with only alphanumeric characters
    """
    return re.sub(r'[^a-zA-Z0-9]', '', text)


def expand_lookup_synonyms(synonyms: List[str], database: str) -> List[str]:
    """Expand composite LLM names into safe direct-lookup terms.

    Gene and protein responses commonly contain a complete entry such as
    ``MAP2K1 (MEK1), MAP2K2 (MEK2)`` in one quoted field.  Direct matching used
    to treat that entire field as one name and therefore miss every component.
    For NCBI Gene and UniProt we retain the original text and additionally
    expose top-level entries, parenthetical aliases, slash-delimited aliases,
    and versions without transcript descriptors.  Chemical punctuation is
    intentionally left alone because commas are often meaningful in chemical
    names.
    """
    raw = [str(value).strip().strip('"\'') for value in (synonyms or [])]
    raw = [value for value in raw if value]
    if database not in {"ncbigene", "uniprot"}:
        return list(dict.fromkeys(raw))

    expanded: List[str] = []

    def add(value: str) -> None:
        value = " ".join(value.strip().strip('"\'').strip(" ,;").split())
        if value and value.upper() != "UNK":
            expanded.append(value)

    for value in raw:
        add(value)
        # Split semicolon-delimited entries and commas that introduce another
        # symbol-with-parentheses entry.  Do not split arbitrary prose commas.
        entries = re.split(r"\s*;\s*|\s*,\s*(?=[A-Za-z0-9_.+-]+\s*\()", value)
        for entry in entries:
            add(entry)
            parenthetical = re.findall(r"\(([^()]*)\)", entry)
            base = re.sub(r"\([^()]*\)", " ", entry)
            add(base)
            for aliases in parenthetical:
                for alias in re.split(r"\s*[/|;,]\s*", aliases):
                    add(alias)
                    add(re.sub(
                        r"\b(?:mRNA|messenger\s+RNA|transcript)\b", " ", alias,
                        flags=re.IGNORECASE,
                    ))

            # Transcript/state descriptors are useful context for the LLM but
            # are not part of gene symbols in the local lookup dictionaries.
            without_transcript = re.sub(
                r"\b(?:mRNA|messenger\s+RNA|transcript)\b", " ", base,
                flags=re.IGNORECASE,
            )
            add(without_transcript)

    deduplicated: List[str] = []
    seen: Set[str] = set()
    for value in expanded:
        key = remove_symbols(value.lower())
        if key and key not in seen:
            seen.add(key)
            deduplicated.append(value)
    return deduplicated or raw


def _identity_label_key(label: str) -> str:
    """Return a taxon-independent comparison key for a gene/protein label."""
    text = re.sub(r"_(?:HUMAN|MOUSE|RAT)$", "", str(label).upper())
    return remove_symbols(text)


# Human and mouse. Used when a gene/protein search omits tax_id.
DEFAULT_GENE_PROTEIN_TAX_IDS = ["9606", "10090"]


def _gene_protein_tax_ids(tax_id: Any) -> Any:
    if not tax_id:
        return list(DEFAULT_GENE_PROTEIN_TAX_IDS)
    return tax_id


def _select_taxonomic_identities(
    records: List[Dict[str, Any]],
    top_k: Optional[int],
) -> Tuple[List[str], List[str], List[float], List[Optional[str]], List[str], List[int]]:
    """Rank biological identities, then expand their taxon accessions.

    Records are clustered by exact normalized canonical label. Within each
    taxon, all accessions tied for that label's best match score are retained.
    ``top_k`` limits identity clusters, not the number of accession rows.
    """
    if not records:
        return [], [], [], [], [], []

    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for left in range(len(records)):
        left_key = _identity_label_key(records[left]["name"])
        for right in range(left + 1, len(records)):
            right_key = _identity_label_key(records[right]["name"])
            if left_key == right_key:
                union(left, right)

    groups: Dict[int, List[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[find(index)].append(index)

    ranked_groups = sorted(
        groups.values(),
        key=lambda indexes: (
            -max(float(records[index]["score"]) for index in indexes),
            min(int(records[index]["order"]) for index in indexes),
        ),
    )
    if top_k:
        ranked_groups = ranked_groups[:top_k]

    candidates: List[str] = []
    names: List[str] = []
    scores: List[float] = []
    taxa: List[Optional[str]] = []
    identities: List[str] = []
    identity_ranks: List[int] = []
    for identity_rank, indexes in enumerate(ranked_groups, start=1):
        best_score_by_taxon: Dict[str, float] = {}
        for index in indexes:
            taxon = str(records[index].get("tax_id"))
            score = float(records[index]["score"])
            best_score_by_taxon[taxon] = max(
                score, best_score_by_taxon.get(taxon, float("-inf"))
            )
        tied_indexes = [
            index for index in indexes
            if float(records[index]["score"])
            == best_score_by_taxon[str(records[index].get("tax_id"))]
        ]
        # Prefer a label that exactly matches a query; this keeps a misleading
        # alias such as RAF1->RNASE3 from naming the identity cluster.
        anchor = min(
            tied_indexes,
            key=lambda index: (
                _identity_label_key(records[index]["name"])
                not in {str(value).upper() for value in records[index]["query_keys"]},
                records[index]["order"],
            ),
        )
        identity = str(records[anchor]["name"])
        for index in sorted(tied_indexes, key=lambda value: records[value]["order"]):
            record = records[index]
            candidates.append(str(record["id"]))
            names.append(str(record.get("rank_label") or record["name"]))
            scores.append(float(record["score"]))
            taxa.append(record.get("tax_id"))
            identities.append(identity)
            identity_ranks.append(identity_rank)
    return candidates, names, scores, taxa, identities, identity_ranks


def _describe_ambiguous_uniprot_records(records: List[Dict[str, Any]]) -> None:
    """Show distinct protein names when one taxon's entries share a gene label."""
    counts = Counter(
        (_identity_label_key(record["name"]), str(record.get("tax_id")))
        for record in records
    )
    for record in records:
        tax_id = str(record.get("tax_id"))
        if counts[(_identity_label_key(record["name"]), tax_id)] < 2:
            continue
        names: List[str] = []
        try:
            names = _load_uniprot_entry_names(tax_id).get(str(record["id"]), [])
        except OSError:
            pass
        distinct_name = next(
            (name for name in names if re.search(r"\bisoforms?\b", name, re.I)),
            "",
        )
        record["rank_label"] = (
            f"{record['name']} ({distinct_name or record['id']})"
        )


# def clean_synonym(synonym: str) -> str:
#     """
#     Clean a synonym by removing unwanted words and normalizing.

#     This function:
#     1. Converts to lowercase
#     # 2. Removes words from SYNONYM_WORDS_TO_REMOVE (case-insensitive, whole word match)
#     3. Removes symbols (keeps only alphanumeric characters)

#     Args:
#         synonym: The synonym string to clean

#     Returns:
#         Cleaned and normalized synonym
#     """
#     if not synonym or synonym == 'UNK':
#         return synonym

#     # Convert to lowercase
#     text = synonym.lower()

#     # # Remove unwanted words (whole word match, case-insensitive)
#     # # Sort by length descending to remove longer phrases first (e.g., "plasma membrane" before "membrane")
#     # words_to_remove = sorted(SYNONYM_WORDS_TO_REMOVE, key=len, reverse=True)
#     # for word in words_to_remove:
#     #     # Use word boundary to match whole words only
#     #     # Handle multi-word phrases and single words
#     #     pattern = r'\b' + re.escape(word.lower()) + r'\b'
#     #     text = re.sub(pattern, '', text)

#     # # Remove extra whitespace
#     # text = ' '.join(text.split())

#     # # Strip leading/trailing whitespace and common punctuation artifacts
#     # text = text.strip(' -_,;:')

#     return text


# def clean_synonyms(synonyms: List[str]) -> List[str]:
#     """
#     Clean a list of synonyms by removing unwanted words and normalizing.

#     If cleaning removes all content from a synonym, the normalized original
#     (lowercase, symbols removed) is kept to avoid losing potentially useful terms.

#     Args:
#         synonyms: List of synonym strings to clean

#     Returns:
#         List of cleaned synonyms (duplicates are removed)
#     """
#     cleaned = []
#     seen = set()

#     for synonym in synonyms:
#         clean_syn = clean_synonym(synonym)

#         # If cleaning removed everything, use the normalized original
#         if not clean_syn:
#             clean_syn = synonym.lower().strip()

#         if clean_syn and clean_syn not in seen:
#             cleaned.append(clean_syn)
#             seen.add(clean_syn)

#     return cleaned if cleaned else synonyms  # Return original if all cleaned to empty


def get_species_recommendations_direct(species_ids: List[str], synonyms_dict, database: str = "chebi", tax_id: Any = None, top_k: int = 3) -> List[Recommendation]:
    """
    Find recommendations by directly matching against database synonyms.

    Parameters:
    - species_ids (list): List of species IDs to evaluate.
    - synonyms_dict (dict): Mapping of species IDs to synonyms.
    - database (str): Database to search ("chebi", "ncbigene", "uniprot")
    - tax_id (str/list): For ncbigene/uniprot database, the organism's tax_id for organism-specific lookup. If list, search all tax_ids for each species.
    - top_k (int): Number of top candidates to return per species based on hit_count.

    Returns:
    - list: List of Recommendation objects with candidates and names.
    """
    if database == "chebi":
        return _get_chebi_recommendations_direct(species_ids, synonyms_dict, top_k=top_k)
    elif database == "ncbigene":
        return _get_ncbigene_recommendations_direct(species_ids, synonyms_dict, tax_id=tax_id, top_k=top_k)
    elif database == "uniprot":
        return _get_uniprot_recommendations_direct(species_ids, synonyms_dict, tax_id=tax_id, top_k=top_k)
    elif database == "kegg":
        return _get_kegg_recommendations_direct(species_ids, synonyms_dict, top_k=top_k)
    else:
        logger.error(f"Database {database} not supported for direct search")
        return []

def _get_chebi_recommendations_direct(species_ids: List[str], synonyms_dict, top_k: int = 3) -> List[Recommendation]:
    """
    Find ChEBI recommendations by directly matching against ChEBI synonyms.
    """
    cleannames_dict = load_chebi_cleannames_dict()
    label_dict = load_chebi_label_dict()

    recommendations = []

    for spec_id in species_ids:
        # Get synonyms for this species ID
        if isinstance(synonyms_dict, dict):
            synonyms = synonyms_dict.get(spec_id, [spec_id])
        elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
            # If it's a tuple with two items (dict and reason)
            synonyms = synonyms_dict[0].get(spec_id, [spec_id])
        else:
            synonyms = [spec_id]

        # Skip if only 'UNK' synonym
        if synonyms == ['UNK'] or (len(synonyms) == 1 and synonyms[0] == 'UNK'):
            # Create empty recommendation for UNK
            recommendation = Recommendation(
                id=spec_id,
                synonyms=synonyms,
                candidates=[],
                candidate_names=[],
                match_score=[]
            )
            recommendations.append(recommendation)
            continue


        all_candidates = []
        all_candidate_names = []
        hit_count = {}  # Dictionary to track how many times each candidate appears

        # Query for each synonym
        for synonym in synonyms:
            norm_synonym = remove_symbols(synonym.lower())
            # Check all entries in cleannames dict for matches
            for ref_name, chebi_ids in cleannames_dict.items():
                if norm_synonym == ref_name.lower():
                    for chebi_id in chebi_ids:
                        chebi_name = label_dict.get(chebi_id, chebi_id)

                        if chebi_id not in all_candidates:
                            all_candidates.append(chebi_id)
                            all_candidate_names.append(chebi_name)
                            hit_count[chebi_id] = 1
                        else:
                            hit_count[chebi_id] += 1

        # Sort candidates by hit_count (descending) and take top_k
        if all_candidates:
            # Create list of (candidate, name, hit_count) tuples
            candidate_tuples = [(candidate, name, hit_count[candidate])
                               for candidate, name in zip(all_candidates, all_candidate_names)]

            # Sort by hit_count descending
            candidate_tuples.sort(key=lambda x: x[2], reverse=True)

            # Take top_k candidates
            top_candidates = candidate_tuples[:top_k]

            # Extract sorted lists
            all_candidates = [candidate for candidate, _, _ in top_candidates]
            all_candidate_names = [name for _, name, _ in top_candidates]

        # Calculate normalized match scores (hit_count / number_of_synonyms)
        num_synonyms = len(synonyms)
        match_score_list = [hit_count.get(candidate, 0) / num_synonyms for candidate in all_candidates]

        # Create recommendation object
        recommendation = Recommendation(
            id=spec_id,
            synonyms=synonyms,
            candidates=all_candidates,
            candidate_names=all_candidate_names,
            match_score=match_score_list
        )
        recommendations.append(recommendation)

    return recommendations

def _legacy_get_ncbigene_recommendations_direct(species_ids: List[str], synonyms_dict, tax_id: Any = None, top_k: int = 3) -> List[Recommendation]:
    """
    Find NCBI gene recommendations by directly matching against NCBI gene synonyms.
    Args:
        species_ids: List of species IDs to evaluate
        synonyms_dict: Mapping of species IDs to synonyms
        tax_id: Organism's tax_id for each species (str, list). If list, search all tax_ids for each species.
        top_k: Number of top candidates to return per species based on hit_count.
    """
    label_dict = load_ncbigene_label_dict()
    recommendations = []
    for spec_id in species_ids:
        # Get synonyms for this species ID
        if isinstance(synonyms_dict, dict):
            synonyms = synonyms_dict.get(spec_id, [spec_id])
        elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
            # If it's a tuple with two items (dict and reason)
            synonyms = synonyms_dict[0].get(spec_id, [spec_id])
        else:
            synonyms = [spec_id]
        # Skip if only 'UNK' synonym
        if synonyms == ['UNK'] or (len(synonyms) == 1 and synonyms[0] == 'UNK'):
            # Create empty recommendation for UNK
            recommendation = Recommendation(
                id=spec_id,
                synonyms=synonyms,
                candidates=[],
                candidate_names=[],
                match_score=[]
            )
            recommendations.append(recommendation)
            continue

        # # Clean synonyms to remove unwanted words before search
        # cleaned_synonyms = clean_synonyms(synonyms)

        all_candidates = []
        all_candidate_names = []
        hit_count = {}
        # Determine which tax_ids to search
        if isinstance(tax_id, list):
            tax_ids_to_search = tax_id
        else:
            tax_ids_to_search = [tax_id]
        # Query for each synonym and each tax_id
        for synonym in synonyms:
            norm_synonym = remove_symbols(synonym.lower())
            for tid in tax_ids_to_search:
                try:
                    names_dict = load_ncbigene_names_dict(tax_id=tid)
                except Exception as e:
                    logger.warning(f"Error loading NCBI gene names for tax_id {tid}: {e}")
                    continue
                for ref_name, gene_ids in names_dict.items():
                    if norm_synonym == ref_name.lower():
                        for gene_id in gene_ids:
                            gene_name = label_dict.get(gene_id, gene_id)
                            if gene_id not in all_candidates:
                                all_candidates.append(gene_id)
                                all_candidate_names.append(gene_name)
                                hit_count[gene_id] = 1
                            else:
                                hit_count[gene_id] += 1

        # Sort candidates by hit_count (descending) and take top_k
        if all_candidates:
            # Create list of (candidate, name, hit_count) tuples
            candidate_tuples = [(candidate, name, hit_count[candidate])
                               for candidate, name in zip(all_candidates, all_candidate_names)]

            # Sort by hit_count descending
            candidate_tuples.sort(key=lambda x: x[2], reverse=True)

            # Take top_k candidates
            top_candidates = candidate_tuples[:top_k]

            # Extract sorted lists
            all_candidates = [candidate for candidate, _, _ in top_candidates]
            all_candidate_names = [name for _, name, _ in top_candidates]

        num_synonyms = len(synonyms)
        match_score_list = [hit_count.get(candidate, 0) / num_synonyms for candidate in all_candidates]

        # Create recommendation object
        recommendation = Recommendation(
            id=spec_id,
            synonyms=synonyms,
            candidates=all_candidates,
            candidate_names=all_candidate_names,
            match_score=match_score_list
        )
        recommendations.append(recommendation)
    return recommendations

def _legacy_get_uniprot_recommendations_direct(species_ids: List[str], synonyms_dict, tax_id: Any = None, top_k: int = 3) -> List[Recommendation]:
    """
    Find UniProt recommendations by directly matching against UniProt synonyms.
    Args:
        species_ids: List of species IDs to evaluate
        synonyms_dict: Mapping of species IDs to synonyms
        tax_id: Organism's tax_id for each species (str, list). If list, search all tax_ids for each species.
        top_k: Number of top candidates to return per species based on hit_count.
    """
    label_dict = load_uniprot_label_dict(tax_id=tax_id)
    recommendations = []
    for spec_id in species_ids:
        # Get synonyms for this species ID
        if isinstance(synonyms_dict, dict):
            synonyms = synonyms_dict.get(spec_id, [spec_id])
        elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
            # If it's a tuple with two items (dict and reason)
            synonyms = synonyms_dict[0].get(spec_id, [spec_id])
        else:
            synonyms = [spec_id]
        # Skip if only 'UNK' synonym
        if synonyms == ['UNK'] or (len(synonyms) == 1 and synonyms[0] == 'UNK'):
            # Create empty recommendation for UNK
            recommendation = Recommendation(
                id=spec_id,
                synonyms=synonyms,
                candidates=[],
                candidate_names=[],
                match_score=[]
            )
            recommendations.append(recommendation)
            continue

        # # Clean synonyms to remove unwanted words before search
        # cleaned_synonyms = clean_synonyms(synonyms)

        all_candidates = []
        all_candidate_names = []
        hit_count = {}
        # Determine which tax_ids to search
        if isinstance(tax_id, list):
            tax_ids_to_search = tax_id
        else:
            tax_ids_to_search = [tax_id]
        # Query for each cleaned synonym and each tax_id
        for synonym in synonyms:
            norm_synonym = remove_symbols(synonym.lower())
            # print(f"Norm synonym: {norm_synonym}, synonym: {synonym}")
            for tid in tax_ids_to_search:
                try:
                    names_dict = load_uniprot_names_dict(tax_id=tid)
                except Exception as e:
                    logger.warning(f"Error loading UniProt names for tax_id {tid}: {e}")
                    continue
                for ref_name, uniprot_ids in names_dict.items():
                    if norm_synonym == ref_name.lower():
                        for uniprot_id in uniprot_ids:
                            # print(f"Uniprot id: {uniprot_id}, ref_name: {ref_name}")
                            uniprot_name = label_dict.get(uniprot_id, uniprot_id)
                            if uniprot_id not in all_candidates:
                                all_candidates.append(uniprot_id)
                                all_candidate_names.append(uniprot_name)
                                hit_count[uniprot_id] = 1
                            else:
                                hit_count[uniprot_id] += 1

        # Sort candidates by hit_count (descending) and take top_k
        if all_candidates:
            # Create list of (candidate, name, hit_count) tuples
            candidate_tuples = [(candidate, name, hit_count[candidate])
                               for candidate, name in zip(all_candidates, all_candidate_names)]

            # Sort by hit_count descending
            candidate_tuples.sort(key=lambda x: x[2], reverse=True)

            # Take top_k candidates
            top_candidates = candidate_tuples[:top_k]

            # Extract sorted lists
            all_candidates = [candidate for candidate, _, _ in top_candidates]
            all_candidate_names = [name for _, name, _ in top_candidates]

        num_synonyms = len(synonyms)
        match_score_list = [hit_count.get(candidate, 0) / num_synonyms for candidate in all_candidates]

        # Create recommendation object
        recommendation = Recommendation(
            id=spec_id,
            synonyms=synonyms,
            candidates=all_candidates,
            candidate_names=all_candidate_names,
            match_score=match_score_list
        )
        recommendations.append(recommendation)
    return recommendations


def _get_taxonomic_recommendations_direct(
    species_ids: List[str],
    synonyms_dict,
    *,
    database: str,
    tax_id: Any,
    top_k: int,
) -> List[Recommendation]:
    """Direct lookup shared by NCBI Gene and UniProt.

    Candidate IDs are first grouped into biological identities across requested
    taxa. ``top_k`` is applied to those identities and all accessions belonging
    to a selected identity are then emitted with explicit taxon provenance.
    Omitted ``tax_id`` searches human (9606) and mouse (10090).
    """
    tax_id = _gene_protein_tax_ids(tax_id)
    if database == "ncbigene":
        label_dict = load_ncbigene_label_dict(tax_id=tax_id)
        names_loader = load_ncbigene_names_dict
    else:
        label_dict = load_uniprot_label_dict(tax_id=tax_id)
        names_loader = load_uniprot_names_dict

    tax_ids = tax_id if isinstance(tax_id, list) else [tax_id]
    tax_ids = [str(value) if value is not None else None for value in tax_ids]
    normalized_by_taxon: Dict[Optional[str], Dict[str, List[str]]] = {}
    for tid in tax_ids:
        cache_key = (
            database, tid,
            str(_uniprot_data_dir()) if database == "uniprot" else None,
        )
        if cache_key in _NORMALIZED_TAXON_NAMES_CACHE:
            normalized_by_taxon[tid] = _NORMALIZED_TAXON_NAMES_CACHE[cache_key]
            continue
        try:
            names_dict = names_loader(tax_id=tid)
        except Exception as exc:
            logger.warning(
                "Error loading %s names for tax_id %s: %s",
                database.upper(), tid, exc,
            )
            continue
        normalized: Dict[str, List[str]] = defaultdict(list)
        for ref_name, database_ids in names_dict.items():
            key = remove_symbols(str(ref_name).lower())
            for database_id in database_ids:
                value = str(database_id)
                if value not in normalized[key]:
                    normalized[key].append(value)
        normalized_by_taxon[tid] = normalized
        _NORMALIZED_TAXON_NAMES_CACHE[cache_key] = normalized

    recommendations: List[Recommendation] = []
    for species_id in species_ids:
        if isinstance(synonyms_dict, dict):
            original_synonyms = synonyms_dict.get(species_id, [species_id])
        elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
            original_synonyms = synonyms_dict[0].get(species_id, [species_id])
        else:
            original_synonyms = [species_id]

        if original_synonyms == ["UNK"]:
            recommendations.append(Recommendation(
                id=species_id, synonyms=original_synonyms, candidates=[],
                candidate_names=[], match_score=[],
            ))
            continue

        search_synonyms = expand_lookup_synonyms(original_synonyms, database)
        record_by_id: Dict[str, Dict[str, Any]] = {}
        order = 0
        for synonym in search_synonyms:
            query_key = remove_symbols(synonym.lower())
            if not query_key:
                continue
            for tid in tax_ids:
                for database_id in normalized_by_taxon.get(tid, {}).get(query_key, []):
                    if database_id not in record_by_id:
                        label = label_dict.get(database_id, database_id)
                        record_by_id[database_id] = {
                            "id": database_id,
                            "name": str(label),
                            "tax_id": tid,
                            "hits": 0,
                            "query_keys": set(),
                            "order": order,
                        }
                        order += 1
                    record = record_by_id[database_id]
                    if query_key not in record["query_keys"]:
                        record["hits"] += 1
                        record["query_keys"].add(query_key)

        denominator = max(len(search_synonyms), 1)
        records = list(record_by_id.values())
        for record in records:
            record["score"] = record["hits"] / denominator
        if database == "uniprot":
            _describe_ambiguous_uniprot_records(records)
        candidates, names, scores, taxa, identities, identity_ranks = (
            _select_taxonomic_identities(records, top_k)
        )
        recommendations.append(Recommendation(
            id=species_id,
            synonyms=original_synonyms,
            candidates=candidates,
            candidate_names=names,
            match_score=scores,
            candidate_taxa=taxa,
            candidate_identities=identities,
            candidate_identity_ranks=identity_ranks,
            candidate_ranks=list(range(1, len(candidates) + 1)),
        ))
    return recommendations


def _get_ncbigene_recommendations_direct(
    species_ids: List[str], synonyms_dict, tax_id: Any = None, top_k: int = 3,
) -> List[Recommendation]:
    """Find direct NCBI Gene matches, ranking identity before taxon accessions."""
    return _get_taxonomic_recommendations_direct(
        species_ids, synonyms_dict, database="ncbigene", tax_id=tax_id, top_k=top_k,
    )


def _get_uniprot_recommendations_direct(
    species_ids: List[str], synonyms_dict, tax_id: Any = None, top_k: int = 3,
) -> List[Recommendation]:
    """Find direct UniProt matches, ranking identity before taxon accessions."""
    return _get_taxonomic_recommendations_direct(
        species_ids, synonyms_dict, database="uniprot", tax_id=tax_id, top_k=top_k,
    )


def _get_kegg_recommendations_direct(reaction_ids: List[str], synonyms_dict, top_k: int = 3) -> List[Recommendation]:
    """
    Find KEGG recommendations by directly matching against KEGG compound synonyms.
    Args:
        reaction_ids: List of species IDs to evaluate
        synonyms_dict: Mapping of species IDs to synonyms
        top_k: Number of top candidates to return per species based on hit_count.
    """
    # Load necessary KEGG dictionaries
    logger.info(f"Loading KEGG reaction data...")
    kegg_reaction_features_dict = load_kegg_reaction_features_dict()
    logger.info(f"Loaded {len(kegg_reaction_features_dict)} KEGG reactions")

    recommendations = []

    for reaction_id in reaction_ids:
        # Get synonyms for this species ID
        if isinstance(synonyms_dict, dict):
            synonyms = synonyms_dict.get(reaction_id, [reaction_id])
        elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
            # If it's a tuple with two items (dict and reason)
            synonyms = synonyms_dict[0].get(reaction_id, [reaction_id])
        else:
            synonyms = [reaction_id]

        # Skip if only 'UNK' synonym
        if synonyms == ['UNK'] or (len(synonyms) == 1 and synonyms[0] == 'UNK'):
            # Create empty recommendation for UNK
            recommendation = Recommendation(
                id=reaction_id,
                synonyms=synonyms,
                candidates=[],
                candidate_names=[],
                match_score=[]
            )
            recommendations.append(recommendation)
            continue

        # # Clean synonyms to remove unwanted words before search
        # cleaned_synonyms = clean_synonyms(synonyms)

        all_candidates = []
        all_candidate_names = []
        hit_count = {}

        # Query for each cleaned synonym
        for synonym in synonyms:
            norm_synonym = remove_symbols(synonym.lower())

            if norm_synonym.startswith('R') and len(norm_synonym)==5 and norm_synonym[-5:].isdigit():
                kegg_reaction_id = norm_synonym.upper()
                if kegg_reaction_id in kegg_reaction_features_dict:
                    kegg_name = kegg_reaction_features_dict.get(kegg_id, kegg_id).get("NAME", "")

                    if kegg_id not in all_candidates:
                        all_candidates.append(kegg_id)
                        all_candidate_names.append(kegg_name)
                        hit_count[kegg_id] = 1
                    else:
                        hit_count[kegg_id] += 1

            # Then try direct name matching with KEGG reaction names
            for kegg_id in kegg_reaction_features_dict:
                name = kegg_reaction_features_dict.get(kegg_id, kegg_id).get("NAME", "")
                if norm_synonym == remove_symbols(name.lower()): # this could benefit from fuzzy matching
                    kegg_name = name

                    if kegg_id not in all_candidates:
                        all_candidates.append(kegg_id)
                        all_candidate_names.append(kegg_name)
                        hit_count[kegg_id] = 1
                    else:
                        hit_count[kegg_id] += 1

            # Also check for partial matches in reaction orthology/names if no direct matches found
            # if not all_candidates:
            for kegg_id in kegg_reaction_features_dict:
                orthology = kegg_reaction_features_dict.get(kegg_id, kegg_id).get("ORTHOLOGY", "")
                clean_orthology = remove_symbols(extract_classifications(orthology, 'orthology').lower())
                name = kegg_reaction_features_dict.get(kegg_id, kegg_id).get("NAME", "")
                clean_name = remove_symbols(name.lower())

                if (norm_synonym in clean_orthology or clean_orthology in norm_synonym) and clean_orthology:
                    kegg_orthology = orthology

                    if kegg_id not in all_candidates:
                        all_candidates.append(kegg_id)
                        all_candidate_names.append(kegg_orthology)
                        # Lower confidence for partial matches
                        hit_count[kegg_id] = 0.5
                    else:
                        hit_count[kegg_id] += 0.5

                elif (norm_synonym in clean_name or clean_name in norm_synonym) and clean_name:
                    kegg_name = name

                    if kegg_id not in all_candidates:
                        all_candidates.append(kegg_id)
                        all_candidate_names.append(kegg_name)
                        # Lower confidence for partial matches
                        hit_count[kegg_id] = 0.5
                    else:
                        hit_count[kegg_id] += 0.5


        # Sort candidates by hit_count (descending) and take top_k
        if all_candidates:
            # Create list of (candidate, name, hit_count) tuples
            candidate_tuples = [(candidate, name, hit_count[candidate])
                               for candidate, name in zip(all_candidates, all_candidate_names)]

            # Sort by hit_count descending
            candidate_tuples.sort(key=lambda x: x[2], reverse=True)

            # Take top_k candidates
            if top_k:
                top_candidates = candidate_tuples[:top_k]
            else:
                top_candidates = candidate_tuples


            # Extract sorted lists
            all_candidates = [candidate for candidate, _, _ in top_candidates]
            all_candidate_names = [name for _, name, _ in top_candidates]

        num_synonyms = len(synonyms)
        match_score_list = [hit_count.get(candidate, 0) / num_synonyms for candidate in all_candidates]

        # Create recommendation object
        recommendation = Recommendation(
            id=reaction_id,
            synonyms=synonyms,
            candidates=all_candidates,
            candidate_names=all_candidate_names,
            match_score=match_score_list
        )
        recommendations.append(recommendation)

    return recommendations


def get_embedding_function(model_type: str = "default"):
    """
    Get the appropriate embedding function based on model type.

    Args:
        model_type: Type of embedding model ("default", "openai")

    Returns:
        ChromaDB embedding function
    """
    if model_type == "openai":
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY environment variable is required for OpenAI embeddings")
        logger.info("Using OpenAI text-embedding-ada-002 model")
        return embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.environ.get("OPENAI_API_KEY"),
            model_name="text-embedding-ada-002",
        )
    else:  # default
        logger.info("Using sentence transformer all-MiniLM-L6-v2 model")
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

def get_chromadb_client(persist_directory: str, collection_name: str, model_type: str = "default"):
    """
    Get or create a ChromaDB client and collection, handling conflicts properly.

    Args:
        persist_directory: Directory for ChromaDB storage
        collection_name: Name of the collection
        model_type: Type of embedding model

    Returns:
        Tuple of (client, collection)
    """
    client_key = f"{persist_directory}_{collection_name}_{model_type}"

    if client_key in _CHROMADB_CLIENTS:
        return _CHROMADB_CLIENTS[client_key]

    try:
        # Try to initialize ChromaDB client
        client = chromadb.PersistentClient(path=persist_directory)

        # Get embedding function
        embedding_function = get_embedding_function(model_type)

        # Get the collection
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_function
        )

        # Cache the client and collection
        _CHROMADB_CLIENTS[client_key] = (client, collection)

        logger.info(f"Using RAG embeddings from collection '{collection_name}' with {model_type} model")

        return client, collection

    except Exception as e:
        error_msg = str(e).lower()

        # Handle the specific "already exists" error
        if "already exists" in error_msg and "different settings" in error_msg:
            logger.warning(f"ChromaDB client conflict detected. Attempting to use in-memory client as fallback.")

            try:
                # Try using an in-memory client as fallback (this won't persist but will work for queries)
                client = chromadb.Client()

                # Try to load the collection from persistent storage manually
                # This is a workaround - the collection might not be available in memory
                raise ValueError(f"ChromaDB client conflict. Please restart Python session or check for other running processes using {persist_directory}")

            except Exception as fallback_error:
                logger.error(f"Fallback client also failed: {fallback_error}")
                raise ValueError(f"ChromaDB unavailable due to client conflict. Error: {e}")
        else:
            logger.error(f"Could not access ChromaDB collection '{collection_name}': {e}")
            raise ValueError(f"ChromaDB collection not available. Make sure embeddings have been created first. Error: {e}")

def force_clear_chromadb():
    """
    Force clear ChromaDB cache and try to cleanup any hanging clients.
    """
    global _CHROMADB_CLIENTS

    # Clear our cache
    _CHROMADB_CLIENTS.clear()

    # Try to garbage collect
    import gc
    gc.collect()

    logger.info("Forced ChromaDB cleanup completed")

def get_species_recommendations_rag(
    species_ids: List[str],
    synonyms_dict,
    model_type: str = "default",
    persist_directory: str = "chroma_storage",
    collection_name: str = None,
    top_k: int = 3,
    database: str = "chebi",
    tax_id: str = None,
    reaction_participants: List[str] = None
) -> List[Recommendation]:
    """
    Find recommendations using RAG embeddings.

    Parameters:
    - species_ids (list): List of species IDs to evaluate.
    - synonyms_dict (dict): Mapping of species IDs to synonyms.
    - collection_name (str): ChromaDB collection name. If None, will be set to default collection name.
    - model_type (str): Type of embedding model ("default", "openai").
    - persist_directory (str): ChromaDB storage directory.
    - top_k (int): Number of top candidates to retrieve per species.
    - database (str): Database to search ("chebi", "ncbigene").
    - tax_id (str/list): For ncbigene/uniprot, one taxonomy id or a list. When omitted, human (9606) and mouse (10090) are both searched.

    Returns:
    - list: List of Recommendation objects with candidates and similarity scores.
    """
    persist_directory = os.path.join(get_data_dir(), persist_directory)
    recommendations = []
    if database in ("ncbigene", "uniprot"):
        tax_id = _gene_protein_tax_ids(tax_id)

    # Helper to get collection for a given tax_id
    def get_collection_for_taxid(tid):
        if database == "ncbigene":
            cname = f"ncbigene_default_tax{tid}"
        elif database == "uniprot":
            cname = f"uniprot_default_tax{tid}"
        else:
            cname = f"{database}_default_tax{tid}"
        client, collection = get_chromadb_client(persist_directory, cname, model_type)
        return collection
    # If database is ncbigene/uniprot and tax_id is a list, aggregate results
    if database in ["ncbigene", "uniprot"] and isinstance(tax_id, list):
        for spec_id in species_ids:
            if isinstance(synonyms_dict, dict):
                synonyms = synonyms_dict.get(spec_id, [spec_id])
            elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
                synonyms = synonyms_dict[0].get(spec_id, [spec_id])
            else:
                synonyms = [spec_id]
            if synonyms == ['UNK'] or (len(synonyms) == 1 and synonyms[0] == 'UNK'):
                recommendation = Recommendation(
                    id=spec_id,
                    synonyms=synonyms,
                    candidates=[],
                    candidate_names=[],
                    match_score=[]
                )
                recommendations.append(recommendation)
                continue

            search_synonyms = expand_lookup_synonyms(synonyms, database)
            records_by_id: Dict[str, Dict[str, Any]] = {}
            order = 0
            for tid in tax_id:
                try:
                    collection = get_collection_for_taxid(tid)
                except Exception as e:
                    logger.warning(f"Could not access {database.upper()} RAG collection for tax_id {tid}: {e}")
                    continue
                for synonym in search_synonyms:
                    try:
                        results = collection.query(
                            query_texts=[synonym],
                            n_results=top_k,
                            include=["metadatas", "distances"]
                        )
                        for metadata, distance in zip(results['metadatas'][0], results['distances'][0]):
                            id_field = "ncbigene_id" if database == "ncbigene" else "uniprot_id"
                            db_id = str(metadata.get(id_field, 'Unknown'))
                            db_name = metadata.get('name', 'Unknown')
                            similarity_score = round(1 - distance, 3)
                            query_key = remove_symbols(synonym.lower())
                            if db_id not in records_by_id:
                                records_by_id[db_id] = {
                                    "id": db_id,
                                    "name": db_name,
                                    "tax_id": str(tid),
                                    "score": similarity_score,
                                    "query_keys": {query_key},
                                    "order": order,
                                }
                                order += 1
                            else:
                                record = records_by_id[db_id]
                                record["score"] = max(record["score"], similarity_score)
                                record["query_keys"].add(query_key)
                    except Exception as e:
                        logger.warning(f"Error querying synonym '{synonym}' for species '{spec_id}' in tax_id {tid}: {e}")
                        continue
            records = list(records_by_id.values())
            if database == "uniprot":
                _describe_ambiguous_uniprot_records(records)
            all_candidates, all_candidate_names, match_score_list, taxa, identities, identity_ranks = (
                _select_taxonomic_identities(records, top_k)
            )
            recommendation = Recommendation(
                id=spec_id,
                synonyms=synonyms,
                candidates=all_candidates,
                candidate_names=all_candidate_names,
                match_score=match_score_list,
                candidate_taxa=taxa,
                candidate_identities=identities,
                candidate_identity_ranks=identity_ranks,
                candidate_ranks=list(range(1, len(all_candidates) + 1)),
            )
            recommendations.append(recommendation)
        return recommendations
    # If database is ncbigene/uniprot and tax_id is a str or None (single organism)
    if database in ["ncbigene", "uniprot"]:
        if collection_name is None and model_type == "default":
            collection_name = f"{database}_default_tax{tax_id}"
        elif collection_name is None and model_type == "openai":
            collection_name = f"{database}_openai_tax{tax_id}"
        try:
            client, collection = get_chromadb_client(persist_directory, collection_name, model_type)
        except Exception as e:
            logger.error(f"Could not access {database.upper()} RAG collection '{collection_name}': {e}")
            raise
    elif database == "chebi":
        if collection_name is None and model_type == "default":
            collection_name = "chebi_default_numonly"
        elif collection_name is None and model_type == "openai":
            collection_name = "chebi_openai_numonly"
        try:
            client, collection = get_chromadb_client(persist_directory, collection_name, model_type)
        except Exception as e:
            logger.error(f"Could not access ChEBI RAG collection '{collection_name}': {e}")
            raise
    elif database == "kegg":
        if collection_name is None and model_type == "default":
            collection_name = "kegg_reactions_default"
        try:
            client, collection = get_chromadb_client(persist_directory, collection_name, model_type)
        except Exception as e:
            logger.error(f"Could not access KEGG RAG collection '{collection_name}': {e}")
            raise
    else:
        logger.error(f"Database {database} not supported for RAG search")
        return []
    # Standard single-collection logic
    for spec_id in species_ids:
        if isinstance(synonyms_dict, dict):
            synonyms = synonyms_dict.get(spec_id, [spec_id])
        elif isinstance(synonyms_dict, tuple) and len(synonyms_dict) == 2:
            synonyms = synonyms_dict[0].get(spec_id, [spec_id])
        else:
            synonyms = [spec_id]
        if synonyms == ['UNK'] or (len(synonyms) == 1 and synonyms[0] == 'UNK'):
            recommendation = Recommendation(
                id=spec_id,
                synonyms=synonyms,
                candidates=[],
                candidate_names=[],
                match_score=[]
            )
            recommendations.append(recommendation)
            continue

        search_synonyms = expand_lookup_synonyms(synonyms, database)
        all_candidates = []
        all_candidate_names = []
        candidate_scores = {}
        candidate_names = {}  # Keep track of candidate names separately

        for synonym in search_synonyms:
            try:
                if database=='kegg':
                    #  model_info -> reactions
                    # split each string by ':' and then extract the participants
                    query = f"Reaction type: {synonym}\nParticipants:{reaction_participants}"
                    # cake
                    results = collection.query(
                        query_texts=[query],
                        n_results=top_k,
                        include=["metadatas", "distances"]
                    )
                else:
                    results = collection.query(
                        query_texts=[synonym],
                        n_results=top_k,
                        include=["metadatas", "distances"]
                    )
                for metadata, distance in zip(results['metadatas'][0], results['distances'][0]):
                    if database == "chebi":
                        db_id = metadata.get('chebi_id', 'Unknown')
                    elif database == "ncbigene":
                        db_id = metadata.get('ncbigene_id', 'Unknown')
                    elif database == "uniprot":
                        db_id = metadata.get('uniprot_id', 'Unknown')
                    elif database == "kegg":
                        db_id = metadata.get('kegg_id', 'Unknown')
                    else:
                        db_id = metadata.get('id', 'Unknown')
                    db_name = metadata.get('name', 'Unknown')
                    similarity_score = round(1 - distance, 3)
                    if db_id not in candidate_scores:
                        all_candidates.append(db_id)
                        all_candidate_names.append(db_name)
                        candidate_scores[db_id] = similarity_score
                        candidate_names[db_id] = db_name  # Store name mapping
                    else:
                        candidate_scores[db_id] = max(candidate_scores[db_id], similarity_score)
                        # Keep the name from first occurrence or update if needed
                        if db_id not in candidate_names:
                            candidate_names[db_id] = db_name
                # Only keep the top_k candidates
                if len(candidate_scores) > top_k:
                    sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
                    all_candidates = [db_id for db_id, _ in sorted_candidates]
                    all_candidate_names = [candidate_names[db_id] for db_id, _ in sorted_candidates]
                    candidate_scores = dict(sorted_candidates)
            except Exception as e:
                logger.warning(f"Error querying synonym '{synonym}' for species '{spec_id}': {e}")
                continue
        match_score_list = [candidate_scores.get(candidate, 0.0) for candidate in all_candidates]
        is_taxonomic = database in {"ncbigene", "uniprot"}
        recommendation = Recommendation(
            id=spec_id,
            synonyms=synonyms,
            candidates=all_candidates,
            candidate_names=all_candidate_names,
            match_score=match_score_list,
            candidate_taxa=[str(tax_id)] * len(all_candidates) if is_taxonomic else [],
            candidate_identities=list(all_candidate_names) if is_taxonomic else [],
            candidate_identity_ranks=(
                list(range(1, len(all_candidates) + 1)) if is_taxonomic else []
            ),
            candidate_ranks=list(range(1, len(all_candidates) + 1)),
        )
        recommendations.append(recommendation)
    return recommendations

def search_database(entity_name: str,
                   entity_type: str,
                   database: str = "chebi",
                   max_candidates: int = 10,
                   tax_id: str = None) -> List[Tuple[str, float, str]]:
    """
    Search for annotation candidates in specified database.
    Currently supports ChEBI, NCBI gene, and UniProt, extensible to other databases.

    Args:
        entity_name: Name of entity to search for
        entity_type: Type of entity (chemical, gene, protein)
        database: Database to search in ("chebi", "ncbigene", "uniprot")
        max_candidates: Maximum number of candidates to return
        tax_id: For ncbigene/uniprot database, the organism's tax_id for organism-specific lookup

    Returns:
        List of tuples (database_id, confidence, description)
    """
    if database.lower() == "chebi":
        return _search_chebi(entity_name, max_candidates)
    elif database.lower() == "ncbigene":
        return _search_ncbigene(entity_name, max_candidates, tax_id=tax_id)
    elif database.lower() == "uniprot":
        return _search_uniprot(entity_name, max_candidates, tax_id=tax_id)
    else:
        logger.warning(f"Database {database} not yet supported")
        return []

def _search_chebi(entity_name: str, max_candidates: int = 10) -> List[Tuple[str, float, str]]:
    """
    Search ChEBI database for entity matches.

    Args:
        entity_name: Name to search for
        max_candidates: Maximum number of candidates

    Returns:
        List of tuples (chebi_id, confidence, description)
    """
    try:
        cleannames_dict = load_chebi_cleannames_dict()
        label_dict = load_chebi_label_dict()

        # Normalize entity name
        norm_name = remove_symbols(entity_name.lower())

        candidates = []

        # Direct match search
        for ref_name, chebi_ids in cleannames_dict.items():
            if norm_name == ref_name.lower():
                for chebi_id in chebi_ids:
                    chebi_name = label_dict.get(chebi_id, chebi_id)
                    confidence = 1.0  # Direct match gets highest confidence
                    candidates.append((chebi_id, confidence, chebi_name))

        # Partial match search if no direct matches
        if not candidates:
            for ref_name, chebi_ids in cleannames_dict.items():
                if norm_name in ref_name.lower() or ref_name.lower() in norm_name:
                    for chebi_id in chebi_ids:
                        chebi_name = label_dict.get(chebi_id, chebi_id)
                        # Calculate confidence based on string similarity
                        confidence = min(len(norm_name), len(ref_name.lower())) / max(len(norm_name), len(ref_name.lower()))
                        candidates.append((chebi_id, confidence, chebi_name))

        # Sort by confidence and limit results
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:max_candidates]

    except Exception as e:
        logger.error(f"ChEBI search failed for {entity_name}: {e}")
        return []

def _search_ncbigene(entity_name: str, max_candidates: int = 10, tax_id: str = None) -> List[Tuple[str, float, str]]:
    """
    Search NCBI gene database for entity matches.

    Args:
        entity_name: Name to search for
        max_candidates: Maximum number of candidates
        tax_id: Organism's tax_id for organism-specific gene lookup

    Returns:
        List of tuples (ncbigene_id, confidence, description)
    """
    try:
        names_dict = load_ncbigene_names_dict(tax_id=tax_id)
        label_dict = load_ncbigene_label_dict()

        # Normalize entity name
        norm_name = remove_symbols(entity_name.lower())

        candidates = []

        # Direct match search
        for ref_name, gene_ids in names_dict.items():
            if norm_name == ref_name.lower():
                for gene_id in gene_ids:
                    gene_name = label_dict.get(gene_id, gene_id)
                    confidence = 1.0  # Direct match gets highest confidence
                    candidates.append((gene_id, confidence, gene_name))

        # Partial match search if no direct matches
        if not candidates:
            for ref_name, gene_ids in names_dict.items():
                if norm_name in ref_name.lower() or ref_name.lower() in norm_name:
                    for gene_id in gene_ids:
                        gene_name = label_dict.get(gene_id, gene_id)
                        # Calculate confidence based on string similarity
                        confidence = min(len(norm_name), len(ref_name.lower())) / max(len(norm_name), len(ref_name.lower()))
                        candidates.append((gene_id, confidence, gene_name))

        # Sort by confidence and limit results
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:max_candidates]

    except Exception as e:
        logger.error(f"NCBI gene search failed for {entity_name}: {e}")
        return []

def _search_uniprot(entity_name: str, max_candidates: int = 10, tax_id: str = None) -> List[Tuple[str, float, str]]:
    """
    Search UniProt database for entity matches.

    Args:
        entity_name: Name to search for
        max_candidates: Maximum number of candidates
        tax_id: Organism's tax_id for organism-specific UniProt lookup

    Returns:
        List of tuples (uniprot_id, confidence, description)
    """
    try:
        names_dict = load_uniprot_names_dict(tax_id=tax_id)
        label_dict = load_uniprot_label_dict(tax_id=tax_id)

        # Normalize entity name
        norm_name = remove_symbols(entity_name.lower())

        candidates = []

        # Direct match search
        for ref_name, uniprot_ids in names_dict.items():
            if norm_name == ref_name.lower():
                for uniprot_id in uniprot_ids:
                    uniprot_name = label_dict.get(uniprot_id, uniprot_id)
                    confidence = 1.0  # Direct match gets highest confidence
                    candidates.append((uniprot_id, confidence, uniprot_name))

        # Partial match search if no direct matches
        if not candidates:
            for ref_name, uniprot_ids in names_dict.items():
                if norm_name in ref_name.lower() or ref_name.lower() in norm_name:
                    for uniprot_id in uniprot_ids:
                        uniprot_name = label_dict.get(uniprot_id, uniprot_id)
                        # Calculate confidence based on string similarity
                        confidence = min(len(norm_name), len(ref_name.lower())) / max(len(norm_name), len(ref_name.lower()))
                        candidates.append((uniprot_id, confidence, uniprot_name))

        # Sort by confidence and limit results
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:max_candidates]

    except Exception as e:
        logger.error(f"UniProt search failed for {entity_name}: {e}")
        return []

def is_database_available(database: str) -> bool:
    """
    Check if a database is available for searching.

    Args:
        database: Database name to check

    Returns:
        True if database is available
    """
    if database.lower() == "chebi":
        try:
            data_dir = get_data_dir()
            cleannames_file = data_dir / "chebi" / REF_NAMES2CHEBI
            labels_file = data_dir / "chebi" / REF_CHEBI2LABEL
            return cleannames_file.exists() and labels_file.exists()
        except Exception:
            return False
    elif database.lower() == "ncbigene":
        try:
            data_dir = get_data_dir()
            names_file = data_dir / "ncbigene" / REF_NAMES2NCBIGENE
            labels_file = data_dir / "ncbigene" / REF_NCBIGENE2LABEL
            return names_file.exists() and labels_file.exists()
        except Exception:
            return False
    elif database.lower() == "uniprot":
        try:
            data_dir = get_data_dir()
            # Check for organism-specific files (common tax_ids: 9606 for human, 10090 for mouse)
            common_tax_ids = ["9606", "10090"]
            for tax_id in common_tax_ids:
                names_file = data_dir / "uniprot" / f"names2uniprot_tax{tax_id}.lzma"
                labels_file = data_dir / "uniprot" / f"uniprot2label_tax{tax_id}.lzma"
                if names_file.exists() and labels_file.exists():
                    return True
            # Also check for old combined files for backwards compatibility
            names_file = data_dir / "uniprot" / REF_NAMES2UNIPROT
            labels_file = data_dir / "uniprot" / REF_UNIPROT2LABEL
            return names_file.exists() and labels_file.exists()
        except Exception:
            return False
    elif database.lower() == "kegg":
        try:
            data_dir = get_data_dir()
            chebi_to_kegg_map_file = data_dir / "kegg" / REF_CHEBI2KEGG_COMPOUND
            names_file = data_dir / "kegg" / REF_KEGG_REACTION2NAME
            ec_file = data_dir / "kegg" / REF_KEGG2EC
            reactions_file = data_dir / "kegg" / "parsed_kegg_reactions.lzma"
            return (chebi_to_kegg_map_file.exists() and
                   names_file.exists() and
                   ec_file.exists() and
                   reactions_file.exists())
        except Exception:
            return False

    return False

def get_available_databases() -> List[str]:
    """
    Get list of available databases.

    Returns:
        List of available database names
    """
    available = []

    if is_database_available("chebi"):
        available.append("chebi")

    if is_database_available("ncbigene"):
        available.append("ncbigene")

    if is_database_available("uniprot"):
        available.append("uniprot")

    if is_database_available("kegg"):
        available.append("kegg")

    # Future databases can be added here
    # if is_database_available("go"):
    #     available.append("go")

    return available

def clear_chromadb_cache():
    """Clear the ChromaDB client cache."""
    global _CHROMADB_CLIENTS
    for client in _CHROMADB_CLIENTS.values():
        try:
            client.reset()
        except Exception:
            pass
    _CHROMADB_CLIENTS.clear()
    logger.info("ChromaDB cache cleared")

def list_available_organisms(data_dir=None):
    """
    List available organism-specific NCBI gene reference files.

    Args:
        data_dir: Directory containing reference files (default: auto-detect)

    Returns:
        list: List of available tax_ids
    """
    if data_dir is None:
        data_dir = get_data_dir() / "ncbigene"
    else:
        data_dir = Path(data_dir)

    # Look for organism-specific files
    pattern = "names2ncbigene_tax*_protein-coding.lzma"
    files = list(data_dir.glob(pattern))

    tax_ids = []
    for f in files:
        # Extract tax_id from filename: names2ncbigene_tax{tax_id}_protein_coding.lzma
        parts = f.stem.split('_')
        if len(parts) >= 2 and parts[1].startswith('tax'):
            tax_id = parts[1][3:]  # Remove 'tax' prefix
            tax_ids.append(tax_id)

    tax_ids.sort()
    return tax_ids

def get_organism_files_info(data_dir=None):
    """
    Get information about available organism-specific files.

    Args:
        data_dir: Directory containing reference files (default: auto-detect)

    Returns:
        dict: Information about available files per organism
    """
    if data_dir is None:
        data_dir = get_data_dir() / "ncbigene"
    else:
        data_dir = Path(data_dir)

    tax_ids = list_available_organisms(data_dir)

    organism_info = {}
    for tax_id in tax_ids:
        names2gene_file = data_dir / f"names2ncbigene_tax{tax_id}_protein-coding.lzma"
        gene2names_file = data_dir / f"ncbigene2names_tax{tax_id}_protein-coding.lzma"

        organism_info[tax_id] = {
            'has_names2gene': names2gene_file.exists(),
            'has_gene2names': gene2names_file.exists(),
            'names2gene_file': str(names2gene_file) if names2gene_file.exists() else None,
            'gene2names_file': str(gene2names_file) if gene2names_file.exists() else None,
            'complete': names2gene_file.exists() and gene2names_file.exists()
        }

    return organism_info
