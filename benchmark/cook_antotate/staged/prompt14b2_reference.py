"""Build private reaction reference records from published models and a pinned KEGG catalog."""

import argparse
import csv
from collections import Counter
from fractions import Fraction
import hashlib
import json
import lzma
from pathlib import Path
import pickle
import re
import sys
from xml.etree import ElementTree as ET


HERE = Path(__file__).resolve().parent
CASE = HERE.parent
REPO = CASE.parents[1]
PRIMARY = REPO.parents[2]
SOURCE = PRIMARY / "benchmark/case_studies/cook_antotate"
CATALOG = REPO / "data/kegg/kegg_reaction_features.lzma"
CATALOG_SHA = "00acb4de1bbfb1ddae0298a09d218f93eb22241844179439ff34a2912fba046c"
PRELIMINARY = SOURCE / "cook_antotate_preliminary_reaction_annotations.csv"
PRELIMINARY_SHA = "0a6783234d64b4a5c053f0db940aab0d482f3c898abbf432236ba4f38aeec843"
PRIVATE = HERE / "_prompt14b2_private"
AGGREGATE = HERE / "reaction_reference_construction_results.json"
REG001 = "ba906649e201096bbad6a9b5ab0d7b581af847ec"
PUBLICATION = "https://doi.org/10.1371/journal.pcbi.1014227"
DECLARATION = re.compile(r"(\w+)\s*:\s*(.*?)\s*->\s*(.*?)\s*;")
ANNOTATION = re.compile(r'(\w+) identity "(https?://identifiers\.org/[^"]+)";')
KEGG_ID = re.compile(r"https?://identifiers\.org/kegg[/:]([CDG]\d{5})")
ENZYME = re.compile(r"[eh]EC(\d+)")
# KEGG's cross-namespace "Same as" records, checked on 2026-12-20.
BRIDGES = {
    "D00002": ("C00003", "D00002"), "D00004": ("C00011", "C00011"),
    "D00010": ("C00033", "D00010"), "D00011": ("C00037", "D00011"),
    "D00014": ("C00051", "D00014"), "D00037": ("C00158", "D00037"),
    "D02308": ("C00122", "D02308"), "D02310": ("C00163", "D02310"),
    "D02769": ("C00020", "D02769"), "D06542": ("C00469", "D06542"),
    "D08646": ("C00002", "D08646"), "G11113": ("C00008", "G11113"),
}
URL = "https://www.kegg.jp/entry/"
PROTON = "C00080"
WATER = "C00001"
COMPLEX_COMPONENTS = {
    "R00209": ({"1.2.4.1", "2.3.1.12", "1.8.1.4"}, [URL + "R00209"]),
    "R08549": ({"1.2.4.2", "2.3.1.61", "1.8.1.4"}, [URL + "R08549"]),
    "R01933": ({"1.2.4.2", "2.3.1.61", "1.8.1.4"},
               [URL + "R01933", URL + "K15791", "https://www.rcsb.org/structure/6U3J"]),
}

# Review only applies when every difference is the stated single-coefficient
# substitution on the same side. This does not change published species identities.
NEAR_REVIEW = {
    "R00742": ({"C00011": "C00288"}, "no_exact_kegg_equivalent_established",
               "The catalog carboxylation consumes bicarbonate. The model explicitly uses carbon dioxide.",
               ["C00011", "C00288"]),
    "R00344": ({"C00011": "C00288"}, "no_exact_kegg_equivalent_established",
               "The catalog carboxylation consumes bicarbonate. The model explicitly uses carbon dioxide.",
               ["C00011", "C00288"]),
    "R01221": ({"C01342": "C00014"}, "ambiguous_mapping_requiring_review",
               "Glycine cleavage has the same overall chemistry except that the published model uses ammonium and the KEGG equation uses ammonia. Review proton and charge conventions.",
               ["C01342", "C00014"]),
    "R00220": ({"C00716": "C00065", "C01342": "C00014"}, "ambiguous_mapping_requiring_review",
               "The catalog uses L-serine and ammonia. The published accessions specify unqualified serine and ammonium.",
               ["C00716", "C00065", "C01342", "C00014"]),
    "R08648": ({"C00659": "C06006"}, "ambiguous_mapping_requiring_review",
               "The model symbol suggests the S product, but the published accession has unspecified stereochemistry.",
               ["C00659", "C06006"]),
    "R00945": ({"C00716": "C00065"}, "ambiguous_mapping_requiring_review",
               "The catalog requires L-serine. The published serine accession does not specify a stereoisomer.",
               ["C00716", "C00065"]),
    "R09099": ({"C00716": "C00065"}, "ambiguous_mapping_requiring_review",
               "The catalog requires L-serine. The published serine accession does not specify a stereoisomer.",
               ["C00716", "C00065"]),
    "R00371": ({"C01656": "C03508"}, "insufficient_reference_information",
               "The model symbol suggests an amino-oxo substrate, but the published accession describes a generic 3-oxo acid and does not establish the specific L-2-amino-3-oxobutanoate.",
               ["C01656", "C03508"]),
}
FOCUSED_REVIEW = {
    "R01221": ("RHEA:27761 links the same overall glycine cleavage chemistry to R01221 and uses ammonium, "
               "but its balanced equation does not consume the additional explicit proton present in the "
               "reverse model equation. The published identifiers do not settle whether that proton is bookkeeping.",
               "Can the explicit proton be removed when interpreting the published ammonium species?",
               ["https://www.rhea-db.org/rhea/27761", URL + "R03815"]),
    "R00220": ("RHEA:19172 corroborates ammonium as an alternate representation and still requires "
               "L-serine. The model's C00716 explicitly leaves D versus L unspecified.",
               "Was C00716 intended specifically as L-serine?",
               ["https://www.rhea-db.org/rhea/19172"]),
    "R08648": ("RHEA:27657 corroborates the S product. The model identifier begins with S, but the "
               "published C00659 has no specified stereochemistry. The external reaction cannot reconcile "
               "the two model fields.",
               "Should the source identifier or the published generic product accession control stereochemistry?",
               ["https://www.rhea-db.org/rhea/27657"]),
    "R00945": ("RHEA:15484 and the IUBMB reaction in KEGG both require L-serine. The published generic "
               "serine accession does not establish that identity, although the folate pair matches.",
               "Did the source authors intend L-serine for the tetrahydrofolate reaction?",
               ["https://www.rhea-db.org/rhea/15484", URL + "2.1.2.1"]),
    "R09099": ("KEGG specifies L-serine for the methanopterin version. Its cofactor pair matches the "
               "published model, but its stereospecific serine does not follow from C00716.",
               "Did the source authors intend L-serine for this methanopterin reaction?",
               [URL + "2.1.2.1", URL + "R00945"]),
    "R00742": ("RHEA:11311 independently requires hydrogencarbonate. Replacing CO2 with bicarbonate "
               "requires an additional hydration and proton convention and is not a KEGG identity bridge.",
               "Was CO2 intentional, or was it meant to represent the dissolved inorganic carbon pool?",
               ["https://www.rhea-db.org/rhea/11311"]),
    "R00344": ("RHEA:20847 independently confirms hydrogencarbonate. The named carboxylase is consistent "
               "with the overall process, but the model and database identify different substrates.",
               "Was the pyruvate carboxylation meant to consume bicarbonate or the modeled CO2 species?",
               ["https://www.rhea-db.org/rhea/20847"]),
    "R00371": ("RHEA:20739 corroborates the specific (2S)-amino substrate. The generic C01656 class "
               "and model abbreviation do not establish that specific identity.",
               "Can the authors confirm that _2A3OxoBAc is L-2-amino-3-oxobutanoate?",
               ["https://www.rhea-db.org/rhea/20739"]),
}
SINK_STATUS = "confirmed_modeling_sink_structural_exclusion"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def terms(side, identifiers):
    """Parse fixed rational coefficients and explicit identifiers, retaining side membership."""
    counts = Counter()
    for term in side.split(" + ") if side else ():
        match = re.fullmatch(rf"(?:(\d+(?:[./]\d+)?)\s+)?({identifiers})", term)
        if not match:
            raise ValueError(f"Unsupported equation term: {term}")
        value = Fraction(match[1] or "1")
        require(value > 0, f"Nonpositive coefficient: {term}")
        counts[match[2]] += value
    return counts


def serialize(sides):
    return [{key: str(value) for key, value in side.items()} for side in sides]


def read_antimony(path):
    reactions, formulas, annotations = {}, {}, {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if match := DECLARATION.fullmatch(line):
            rid, left, right = match.groups()
            require(rid not in reactions, f"Duplicate declaration: {rid}")
            reactions[rid] = (number, left, right)
        elif match := re.fullmatch(r"(\w+)\s*:?=\s*(.+);", line):
            formulas[match[1]] = (number, match[2])
        elif match := ANNOTATION.fullmatch(line):
            annotations.setdefault(match[1], []).append(match[2])
    return reactions, formulas, annotations


def extract(source):
    declarations, formulas, annotations = read_antimony(source)
    rows = {}
    for rid, (line, left_text, right_text) in declarations.items():
        left, right = (terms(side, r"\w+") for side in (left_text, right_text))
        enzymes = {name for name in left.keys() | right.keys() if ENZYME.fullmatch(name)}
        require(len(enzymes) == 1, f"{rid}: expected one enzyme pool")
        enzyme = enzymes.pop()
        digits = ENZYME.fullmatch(enzyme)[1]
        ec = "1.17.1.9" if enzyme == "hEC11719" else ".".join([*digits[:3], digits[3:]])
        rate_line, rate = formulas[rid]
        sink = not right
        if sink:
            require(rid == f"D_{enzyme}" and left == {enzyme: 1}
                    and re.sub(r"\s+", "", rate) == f"kdeg_{enzyme}*{enzyme}",
                    f"{rid}: sink structure or rate disagrees")
            forward = reverse = None
            chemical_sides = None
        else:
            forward, reverse = (formulas[f"{rid}_{suffix}"] for suffix in ("f", "r"))
            require(left[enzyme] == right[enzyme] == 1
                    and all(re.match(rf"{enzyme}\s*\*", expression) for _, expression in (forward, reverse))
                    and re.sub(r"\s+", "", rate) == f"{rid}_f-{rid}_r",
                    f"{rid}: inconsistent catalyst or forward/reverse rates")
            chemical_sides = (Counter({k: v for k, v in left.items() if k != enzyme}),
                              Counter({k: v for k, v in right.items() if k != enzyme}))
        rows[rid] = {
            "sink": sink, "enzyme": enzyme, "associated_ec": ec,
            "line": line, "equation": f"{left_text} -> {right_text}".strip(),
            "sides": (left, right), "chemical_sides": chemical_sides,
            "rate": (rate_line, rate), "forward": forward, "reverse": reverse,
        }
    require(len(rows) == 94 and sum(row["sink"] for row in rows.values()) == 37,
            "Unexpected source reaction inventory")
    return rows, annotations


def verify_secondary(rows, annotations, source):
    other, _ = extract(source / "pcbi.1014227.s001.txt")
    require(rows == other and list(rows) == list(other), "S001/S004 declarations or rates differ")
    model = ET.parse(source / "pcbi.1014227.s005.sbml").getroot().find("{*}model")
    species = {element.attrib["id"]: {value for child in element.findall(".//{*}li")
                for value in child.attrib.values() if value.startswith("http://identifiers.org/")}
               for element in model.findall("{*}listOfSpecies/{*}species")}
    require(all(set(urls) <= species[name] for name, urls in annotations.items()),
            "S004 published identity missing from S005")
    checked = {}
    for element in model.findall("{*}listOfReactions/{*}reaction"):
        checked[element.attrib["id"]] = tuple(
            Counter({term.attrib["species"]: Fraction(term.get("stoichiometry", "1"))
                     for term in element.findall(f"{{*}}{tag}/{{*}}speciesReference")})
            for tag in ("listOfReactants", "listOfProducts")
        )
    require(list(checked) == list(rows) and all(row["sides"] == checked[rid] for rid, row in rows.items()),
            "S005 reaction order, participants or stoichiometry differs")


def verify_preliminary(rows, path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        preliminary = list(reader)
        fields = reader.fieldnames
    require([row["reaction_id"] for row in preliminary] == list(rows), "Preliminary row order differs")
    for item in preliminary:
        rid = item["reaction_id"]
        row = rows[rid]
        require(item["model_enzyme_id"] == row["enzyme"] and item["associated_enzyme_ec"] == row["associated_ec"]
                and item["preliminary_reaction_ec"] == ("" if row["sink"] else row["associated_ec"])
                and item["reaction_type"] == ("enzyme_degradation_sink" if row["sink"] else "biochemical_transformation")
                and item["model_equation"].strip() == row["equation"], f"{rid}: preliminary assertion disagrees")
        for column, entry in (("declaration", (row["line"],)), ("forward", row["forward"]),
                              ("reverse", row["reverse"]), ("rate", row["rate"])):
            require(item[f"source_line_{column}"] == (str(entry[0]) if entry else ""),
                    f"{rid}: source {column} line differs")
        if chemical := row["chemical_sides"]:
            sides = item["chemical_equation_without_enzyme"].split(" -> ")
            require(tuple(terms(side, r"\w+") for side in sides) == chemical,
                    f"{rid}: catalyst-free equation differs")
    return fields, preliminary


def resolve_species(names, annotations):
    result = {}
    for name in sorted(names):
        urls = annotations.get(name, [])
        ids = sorted({match[1] for url in urls if (match := KEGG_ID.fullmatch(url))})
        compounds = set()
        bridges = {}
        for accession in ids:
            if accession in BRIDGES:
                compound, source = BRIDGES[accession]
                compounds.add(compound)
                bridges[accession] = {"compound": compound, "url": URL + source, "basis": "KEGG Same as"}
            elif accession.startswith(("C", "G")):
                compounds.add(accession)
        result[name] = {"published_urls": urls, "kegg_accessions": ids, "bridges": bridges,
                        "comparison_id": next(iter(compounds)) if len(compounds) == 1 else None}
    return result


def load_catalog():
    require(sha(CATALOG) == CATALOG_SHA, "Frozen catalog checksum differs")
    with lzma.open(CATALOG, "rb") as handle:
        return pickle.load(handle)  # Trusted repository artifact checked by pinned SHA-256.


def read_catalog():
    records = load_catalog()
    parsed = {}
    for rid, record in sorted(records.items()):
        try:
            left, arrow, right = re.split(r"\s+(<=>|=>|<=|->|<-)\s+", record.get("EQUATION", ""))
            sides = tuple(terms(side, r"[CDG]\d{5}") for side in (left, right))
            require(all(sides), f"{rid}: empty catalog side")
        except ValueError:
            parsed[rid] = None
            continue
        parsed[rid] = (sides, arrow)
    return records, parsed


def compare(model, catalog):
    return tuple({name: str(expected.get(name, 0) - observed.get(name, 0))
                  for name in sorted(expected.keys() | observed.keys())
                  if expected.get(name, 0) != observed.get(name, 0)}
                 for expected, observed in zip(model, catalog))


def reviewed_substitution(difference, substitutions):
    expected = {key: delta for old, new in substitutions.items() for key, delta in ((old, "1"), (new, "-1"))}
    return ({**difference[0], **difference[1]} == expected
            and sum(map(len, difference)) == len(expected)
            and all(any(side.get(old) == "1" and side.get(new) == "-1" for side in difference)
                    for old, new in substitutions.items()))


def has_same_accession_sides(model, equation):
    sides = re.split(r"\s+(?:<=>|=>|<=|->|<-)\s+", equation)
    accessions = [set(re.findall(r"\b[CDG]\d{5}\b", side)) for side in sides]
    expected = [set(side) for side in model]
    return accessions in (expected, expected[::-1])


def compare_catalog(row, species, records, parsed):
    model = (Counter(), Counter())
    missing = set()
    for names, compounds in zip(row["chemical_sides"], model):
        for name, coefficient in names.items():
            if accession := species[name]["comparison_id"]:
                compounds[accession] += coefficient
            else:
                missing.add(name)
    evidence = {}
    exact, representation, symbolic, reviewed = [], [], [], {}
    for rid, record in records.items():
        ec_match = row["associated_ec"] in record.get("ENZYME", "").split()
        orientations = {}
        if parsed[rid]:
            sides, arrow = parsed[rid]
            for label, side_pair in (("as_written", sides), ("reversed", sides[::-1])):
                difference = compare(model, side_pair)
                changed = set(difference[0]) | set(difference[1])
                known_overlap = all(set(a) & set(b) for a, b in zip(model, side_pair))
                missing_explains = (missing and known_overlap and all(
                    Fraction(delta) <= 0 for side in difference for delta in side.values())
                    and sum(len(side) for side in difference) <= len(missing) + 2)
                near = NEAR_REVIEW.get(rid)
                if near and not missing and reviewed_substitution(difference, near[0]):
                    reviewed[rid] = {"status": near[1], "reason": near[2],
                                     "urls": [URL + accession for accession in (rid, *near[3])]}
                if ec_match or (not changed or changed <= {PROTON, WATER}) or missing_explains or rid in reviewed:
                    orientations[label] = {"model_minus_kegg": difference, "arrow": arrow,
                                           "catalog_permits_model_forward": arrow == "<=>" or
                                           (arrow in {"=>", "->"}) == (label == "as_written")}
                if not missing and not changed:
                    # All fixed equations in this snapshot are reversible. A
                    # directional record would need review against the signed model rate.
                    (exact if arrow == "<=>" else representation).append(rid)
                elif not missing and changed and changed <= {PROTON, WATER}:
                    representation.append(rid)
        elif has_same_accession_sides(model, record.get("EQUATION", "")):
            symbolic.append(rid)
        if ec_match or orientations or rid in symbolic:
            evidence[rid] = {"ec_agrees": ec_match, "comparisons": orientations}
    return (sorted(set(exact)), sorted(set(representation)), sorted(symbolic),
            sorted(missing), serialize(model), evidence, reviewed)


def protected(sources):
    roots = ["_approvals", "_runs", "_prompt12a_private", "_prompt12b_private",
             "_prompt13_private", "_prompt14a_private"]
    files = [*sources, CATALOG]
    files += [path for root in roots for path in (HERE / root).rglob("*") if path.is_file()]
    files += [path for path in (CASE / "prediction_inputs").rglob("*") if path.is_file()]
    return {str(path): sha(path) for path in sorted(set(files))}


def check_environment():
    require(Path(sys.executable).resolve() == (PRIMARY / "aaaim/Scripts/python.exe").resolve(),
            "Use the existing primary aaaim Python environment")


def protected_digest(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def build():
    paths = {key: SOURCE / f"pcbi.1014227.{key.lower()}.{extension}"
             for key, extension in (("S001", "txt"), ("S004", "txt"), ("S005", "sbml"))}
    preliminary = PRELIMINARY
    before = protected([*paths.values(), preliminary])
    inventory = json.loads((CASE / "metadata_audit/model_inventory.json").read_text(encoding="utf-8"))
    require(all(before[str(path)] == inventory["source_files"][key]["sha256"]
                for key, path in paths.items()), "Source model checksum differs")
    rows, annotations = extract(paths["S004"])
    verify_secondary(rows, annotations, SOURCE)
    fields, output = verify_preliminary(rows, preliminary)
    records, parsed = read_catalog()
    species = resolve_species({name for row in rows.values() if row["chemical_sides"]
                               for side in row["chemical_sides"] for name in side}, annotations)
    used, evidence = set(), {}
    for item in output:
        rid = item["reaction_id"]
        row = rows[rid]
        details = {**row, "sides": serialize(row["sides"]),
                   "chemical_sides": serialize(row["chemical_sides"]) if row["chemical_sides"] else None}
        supported = []
        if row["sink"]:
            status = "confirmed_modeling_sink_expected_abstention"
            reason = "Single enzyme pool drains to an empty product side with first-order degradation rate. The enzyme EC describes the consumed pool."
        else:
            exact, representation, symbolic, missing, comparison, candidates, reviewed = compare_catalog(
                row, species, records, parsed)
            used.update(candidates)
            component_support = {candidate: COMPLEX_COMPONENTS[candidate][1] for candidate in exact
                                 if candidate in COMPLEX_COMPONENTS
                                 and row["associated_ec"] in COMPLEX_COMPONENTS[candidate][0]}
            details.update(exact=exact, representation_or_direction_variants=representation,
                           symbolic_same_accession_sides=symbolic, unresolved_species=missing,
                           comparison_equation=comparison, catalog_comparisons=candidates,
                           reviewed_near_matches=reviewed, complex_component_sources=component_support)
            if missing:
                status, reason = "insufficient_reference_information", "Published identity does not resolve to a unique comparison accession for all participants."
            elif exact:
                supported = [candidate for candidate in exact
                             if candidates[candidate]["ec_agrees"] or candidate in component_support]
                status, reason = "ambiguous_mapping_requiring_review", "Exact compound equation has a distinct or unlisted EC and needs independent justification."
                if supported:
                    status = "unique_supported_kegg_match" if len(supported) == 1 else "multiple_supported_kegg_matches"
                    reason = ("Exact overall compound equation. The model EC describes an enzyme-complex component."
                              if component_support else
                              "Side-specific accession and stoichiometry agreement with matching EC.")
            elif len(reviewed) == 1:
                decision = next(iter(reviewed.values()))
                status, reason = decision["status"], decision["reason"]
            elif representation or symbolic or reviewed:
                status, reason = "ambiguous_mapping_requiring_review", "Candidate differences in direction, chemical specificity or equation representation require review."
            else:
                status, reason = "no_exact_kegg_equivalent_established", "No fixed-stoichiometry equation in the frozen catalog agrees with both complete sides."
        item.update(kegg_reaction_id=";".join(supported), reference_status=status, reference_justification=reason)
        evidence[rid] = {**details, "status": status, "supported_ids": supported, "justification": reason}
    require(evidence["R351"]["supported_ids"] == ["R00199"], "Required R351 verification failed")
    require(before == protected([*paths.values(), preliminary]), "Protected input or earlier artifact changed")
    counts = dict(Counter(item["reference_status"] for item in output))
    return fields + ["reference_justification"], output, {
        "schema": "cook-antotate-reaction-reference-v1",
        "sources_sha256": {path.name: before[str(path)] for path in [*paths.values(), preliminary]},
        "catalog": {"path": "data/kegg/kegg_reaction_features.lzma", "sha256": CATALOG_SHA,
                    "records": len(records), "fixed_equations_compared": sum(value is not None for value in parsed.values()),
                    "snapshot_git_change": "5848be9e7bf5a97a090779526a9f3ae2bb408eb7"},
        "protected_files_verified": len(before),
        "protected_manifest_sha256": protected_digest(before),
        "live_kegg": {"consulted": "2026-12-20", "reaction_compound_update": "2026-12-16",
                      "glycan_update": "2026-11-10", "drug_update": "2026-12-18",
                      "metadata": ["https://rest.kegg.jp/info/kegg", "https://rest.kegg.jp/info/drug"],
                      "spot_checks": [URL + "R00199", URL + "R00236", URL + "1.17.1.9"]},
        "species": species, "counts": counts, "reactions": evidence,
        "catalog_records": {rid: {key: records[rid][key] for key in ("NAME", "DEFINITION", "EQUATION", "ENZYME", "COMMENT", "ORTHOLOGY", "DBLINKS")
                                  if key in records[rid]} for rid in sorted(used)},
    }


def load_output():
    with (PRIVATE / "reaction_reference_annotations.csv").open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader), json.loads(
            (PRIVATE / "reaction_reference_evidence.json").read_text(encoding="utf-8"))


def preserve_draft_inputs(evidence):
    sources = [SOURCE / name for name in evidence["sources_sha256"]]
    expected_sources = {"pcbi.1014227.s001.txt", "pcbi.1014227.s004.txt", "pcbi.1014227.s005.sbml", PRELIMINARY.name}
    require(set(evidence["sources_sha256"]) == expected_sources
            and evidence["sources_sha256"][PRELIMINARY.name] == PRELIMINARY_SHA, "Unexpected source provenance")
    manifest = protected(sources)
    require(len(manifest) == evidence["protected_files_verified"]
            and protected_digest(manifest) == evidence["protected_manifest_sha256"]
            and all(manifest[str(path)] == evidence["sources_sha256"][path.name] for path in sources),
            "Earlier artifacts or verified source inputs differ from the draft")
    return sources, manifest


def validate_assignment(rid, accession, detail, compound_sides, catalog, evidence):
    require(accession in detail["exact"] and accession in catalog, f"{rid}: missing exact catalog accession")
    record = catalog[accession]
    retained = evidence["catalog_records"][accession]
    require(all(record[key] == value for key, value in retained.items()), f"{rid}: catalog evidence differs")
    left, right = record["EQUATION"].split(" <=> ")
    catalog_sides = tuple(terms(side, r"[CDG]\d{5}") for side in (left, right))
    oriented = [label for label, sides in (("as_written", catalog_sides), ("reversed", catalog_sides[::-1]))
                if tuple(compound_sides) == sides]
    comparisons = detail["catalog_comparisons"][accession]["comparisons"]
    require(oriented and all(not any(comparisons[label]["model_minus_kegg"]) for label in oriented),
            f"{rid}: independent equation or orientation differs")
    component = detail["complex_component_sources"].get(accession)
    require(detail["associated_ec"] in record.get("ENZYME", "").split()
            or (component and detail["associated_ec"] in COMPLEX_COMPONENTS[accession][0]
                and component == COMPLEX_COMPONENTS[accession][1]), f"{rid}: missing EC justification")
    return {"accession": accession, "kegg_equation": record["EQUATION"], "orientations": oriented,
            "catalog_ec": record.get("ENZYME", "").split(), "complex_component_sources": component or []}


def finalize(fields, output, evidence):
    catalog = load_catalog()
    with PRELIMINARY.open(encoding="utf-8-sig", newline="") as handle:
        original = list(csv.DictReader(handle))
    require(sha(PRELIMINARY) == PRELIMINARY_SHA
            and len(output) == len(original) == len(evidence["reactions"]) == 94, "Row inventory differs")
    applicable = Counter()
    for item, preliminary in zip(output, original, strict=True):
        rid = item["reaction_id"]
        detail = evidence["reactions"][rid]
        require(all(item[key] == value for key, value in preliminary.items()
                    if key not in {"kegg_reaction_id", "reference_status"}), f"{rid}: original CSV fields differ")
        require(item["kegg_reaction_id"] == ";".join(detail["supported_ids"])
                and item["model_equation"].strip() == detail["equation"]
                and item["associated_enzyme_ec"] == detail["associated_ec"], f"{rid}: draft evidence differs")
        detail["original_csv_source"] = {
            "equation": preliminary["model_equation"], "catalyst_free_equation": preliminary["chemical_equation_without_enzyme"],
            "preliminary_status": preliminary["reference_status"], "review_note": preliminary["review_note"],
            "ec_name_source": preliminary["ec_name_source"],
        }
        item["reference_match_basis"] = ""
        item["reg001_default_status"] = "eligible"
        if detail["sink"]:
            require(detail["sides"] == [{detail["enzyme"]: "1"}, {}]
                    and not detail["supported_ids"] and not item["preliminary_reaction_ec"], f"{rid}: invalid sink")
            reason = ("Single enzyme-pool drain with an empty product side and first-order loss. "
                      "Structurally excluded from retrieval and selection by default under REG-001.")
            item.update(reference_status=SINK_STATUS, reference_justification=reason,
                        reg001_default_status="exchange_skipped")
            detail.update(status=SINK_STATUS, justification=reason,
                          reg001_default={"status": "exchange_skipped", "biological_abstain": None})
            continue
        names = set().union(*(set(side) for side in detail["chemical_sides"]))
        published = {name: evidence["species"][name] for name in sorted(names)}
        detail["published_participants"] = published
        require(published == resolve_species(names, {name: record["published_urls"]
                                                     for name, record in published.items()}),
                f"{rid}: published identity resolution differs")
        compound_sides = (Counter(), Counter())
        for side, compounds in zip(detail["chemical_sides"], compound_sides, strict=True):
            for name, coefficient in side.items():
                if accession := published[name]["comparison_id"]:
                    compounds[accession] += Fraction(coefficient)
        require(serialize(compound_sides) == detail["comparison_equation"], f"{rid}: draft compound equation differs")
        if detail["supported_ids"]:
            detail["validated_assignments"] = [validate_assignment(rid, accession, detail, compound_sides, catalog, evidence)
                                               for accession in detail["supported_ids"]]
            normalized = any(record["bridges"] for record in published.values())
            component = any(a["complex_component_sources"] for a in detail["validated_assignments"])
            chemical_basis = "exact_after_kegg_identity_bridge" if normalized else "exact_published_accessions"
            enzyme_basis = "enzyme_complex_component" if component else "catalog_ec_agreement"
            item["reference_match_basis"] = f"{chemical_basis};{enzyme_basis}"
            detail["match_basis"] = {"chemistry": chemical_basis, "enzyme": enzyme_basis,
                                     "proton_or_water_adjustments": False}
            applicable[item["reference_match_basis"]] += 1
        else:
            details = {}
            for accession, review in detail["reviewed_near_matches"].items():
                resolution, question, sources = FOCUSED_REVIEW[accession]
                require(evidence["catalog_records"][accession]["EQUATION"] == catalog[accession]["EQUATION"],
                        f"{rid}: reviewed equation differs from catalog")
                differences = {label: record["model_minus_kegg"] for label, record
                               in detail["catalog_comparisons"][accession]["comparisons"].items()
                               if reviewed_substitution(record["model_minus_kegg"], NEAR_REVIEW[accession][0])}
                require(differences, f"{rid}: no verified reviewed substitution")
                details[accession] = {**review, "catalog_equation": catalog[accession]["EQUATION"],
                                      "side_specific_residuals": differences,
                                      "authoritative_evidence": resolution, "resolved": False,
                                      "human_question": question, "urls": review["urls"] + sources}
            detail["focused_review"] = details
    counts = Counter(row["reference_status"] for row in output)
    require(counts == {"unique_supported_kegg_match": 49, "ambiguous_mapping_requiring_review": 5,
                       "no_exact_kegg_equivalent_established": 2, "insufficient_reference_information": 1,
                       SINK_STATUS: 37}, "Reference decision totals differ")
    evidence.update(schema="cook-antotate-reaction-reference-v2", counts=dict(counts),
                    supported_match_basis=dict(applicable), case_study_publication=PUBLICATION,
                    reg001={"commit": REG001, "pull_request": "https://github.com/sys-bio/AAAIM/pull/28",
                            "historical_run_used_structural_exclusion": False})
    return list(dict.fromkeys([*fields, "reference_match_basis", "reg001_default_status"])), output, evidence


def unresolved_report(output, evidence):
    lines = ["# Cook–Antotate reactions requiring review", "",
             "Eight reference IDs remain blank. Model equations and identifiers below come from the verified preliminary CSV and the published annotations.", ""]
    for item in output:
        if item["kegg_reaction_id"] or item["reg001_default_status"] == "exchange_skipped":
            continue
        rid = item["reaction_id"]
        detail = evidence["reactions"][rid]
        ids = ", ".join(f"`{name}` {' / '.join(record['kegg_accessions']) or 'unresolved'}"
                        for name, record in detail["published_participants"].items())
        lines.extend([f"## {rid}", "", f"- **Model equation** `{item['model_equation']}`",
                      f"- **Catalyst-free equation** `{item['chemical_equation_without_enzyme']}`",
                      f"- **Published identifiers** {ids}",
                      f"- **Model-implied EC** {item['preliminary_reaction_ec']}",
                      f"- **Reference decision** {item['reference_status'].replace('_', ' ')}. {item['reference_justification']}"])
        for accession, review in detail["focused_review"].items():
            lines.extend([f"- **Plausible match** {accession} · `{review['catalog_equation']}`",
                          f"- **External evidence** {review['authoritative_evidence']} The exact mapping remains unresolved.",
                          f"- **Human review question** {review['human_question']}",
                          "- **Sources** " + " · ".join(f"[{url.rsplit('/', 1)[-1]}]({url})" for url in review["urls"])])
        lines.append("")
    return "\n".join(lines)


def write_output(fields, output, evidence):
    PRIVATE.mkdir(exist_ok=True)
    with (PRIVATE / "reaction_reference_annotations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    (PRIVATE / "reaction_reference_evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (PRIVATE / "unresolved_reactions.md").write_text(unresolved_report(output, evidence), encoding="utf-8")


def aggregate(evidence):
    return {
        "schema": "cook-antotate-reaction-reference-aggregate-v1",
        "source_reactions": 94, "biochemical_transformations": 57, "modeling_sinks": 37,
        "counts": {**evidence["counts"], "multiple_supported_kegg_matches": 0, "uncertain_sink_status": 0},
        **{key: evidence[key] for key in ("catalog", "supported_match_basis", "protected_files_verified", "reg001")},
        "preliminary_csv_sha256": PRELIMINARY_SHA,
        "private_deliverable_sha256": {name: sha(PRIVATE / name) for name in
                                      ("reaction_reference_annotations.csv", "reaction_reference_evidence.json", "unresolved_reactions.md")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--from-draft", action="store_true", help="Finalize previously verified private draft")
    modes.add_argument("--verify", action="store_true", help="Check final reference files without rewriting")
    args = parser.parse_args()
    check_environment()
    fields, output, evidence = load_output() if args.from_draft or args.verify else build()
    sources, manifest = preserve_draft_inputs(evidence)
    if args.verify:
        existing = json.dumps([fields, output, evidence], sort_keys=True)
    fields, output, evidence = finalize(fields, output, evidence)
    if args.verify:
        require(existing == json.dumps([fields, output, evidence], sort_keys=True), "Finalized references differ")
        require((PRIVATE / "unresolved_reactions.md").read_text(encoding="utf-8") == unresolved_report(output, evidence),
                "Unresolved-case report differs")
        require(json.loads(AGGREGATE.read_text(encoding="utf-8")) == aggregate(evidence), "Aggregate differs")
    else:
        write_output(fields, output, evidence)
        AGGREGATE.write_text(json.dumps(aggregate(evidence), indent=2) + "\n", encoding="utf-8")
    require(manifest == protected(sources), "Protected inputs or earlier artifacts changed during finalization")
    print(json.dumps(aggregate(evidence), indent=2))


if __name__ == "__main__":
    main()
