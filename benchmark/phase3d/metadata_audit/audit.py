"""Phase 3D.5a only. No retrieval scoring, network, or answer-table reader."""
import csv
import hashlib
import json
import lzma
import pickle
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from benchmark.scripts.phase3_retrieval import query_text, parse_participant_ids

SPLITS = {"train": (3497, 29, 21), "validation": (969, 18, 12)}
MODEL_KEY = re.compile(rb"(BIOMD[0-9]{10}),")
EC = r"\d+\.\d+\.\d+\.\d+"
EC_ID = re.compile(r"^EC[_:]?(\d+)[p.](\d+)[p.](\d+)[p.](\d+)(?:_\d+|etc(?:_\d+)?)?$", re.I)
EC_TEXT = re.compile(rf"\bEC\s*[:_ -]?\s*({EC})(?![\d.])", re.I)
REACTION_LINK = re.compile(r"kegg\.reaction|/reaction/R\d{5}|\brhea\b|\bmnx(?:ref|r)\b|metanetx\.reaction|reactome|bigg\.reaction|biocyc|sabiork", re.I)
ROOT_FILES = {
    "splits": "benchmark/phase3/splits.csv",
    "reaction_text": "benchmark/data/reaction_text.csv",
    "species_evidence": "benchmark/data/species_evidence.csv",
    "species_names": "benchmark/phase3/species_names.csv",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path, portable=False):
    data = path.read_bytes()
    return hashlib.sha256(data.replace(b"\r\n", b"\n") if portable else data).hexdigest()


def output_json(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def output_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mixed_csv(path, permitted, columns):
    """Frame raw RFC4180 records, decode only allowlisted model records.

    The model key is the first, unquoted column in these frozen exports.
    Quotes only affect framing for skipped records. Payloads are not parsed,
    projected, printed, hashed, or retained for excluded model keys.
    """
    with path.open("rb") as source:
        header = next(csv.reader([source.readline().decode("utf-8-sig")], strict=True))
        if header[0] != "model_id" or set(columns) - set(header):
            raise ValueError(f"Unexpected header in {path.name}")
        selected = False
        inside = False
        record = []
        for line in source:
            if not inside:
                match = MODEL_KEY.match(line)
                if not match:
                    raise ValueError(f"Cannot establish model boundary in {path.name}")
                selected = match[1].decode("ascii") in permitted
                record = []
            if selected:
                record.append(line)
            inside ^= bool(line.count(b'"') % 2)
            if not inside and selected:
                values = next(csv.reader([b"".join(record).decode("utf-8")], strict=True))
                if len(values) != len(header) or values[0] not in permitted:
                    raise ValueError(f"Invalid allowlisted record in {path.name}")
                yield {field: values[header.index(field)] for field in columns}
        if inside:
            raise ValueError(f"Unterminated record in {path.name}")


def scope(path):
    # This is the assignment manifest, explicitly permitted to establish scope.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    model_splits, cluster_splits = defaultdict(set), defaultdict(set)
    for row in rows:
        if row["split"] not in {*SPLITS, "test"}:
            raise ValueError("Unexpected split")
        model_splits[row["model_id"]].add(row["split"])
        cluster_splits[row["cluster_id"]].add(row["split"])
    if any(len(v) != 1 for v in (*model_splits.values(), *cluster_splits.values())):
        raise ValueError("Model or cluster crosses split boundary")
    keep = [r for r in rows if r["split"] in SPLITS]
    for split, expected in SPLITS.items():
        group = [r for r in keep if r["split"] == split]
        assert (len(group), len({r["model_id"] for r in group}), len({r["cluster_id"] for r in group})) == expected
        assert len({(r["model_id"], r["reaction_id"]) for r in group}) == len(group)
    return keep


def baseline_row(eq, substrates, products, model, names, evidence):
    blocks = []
    for sid in parse_participant_ids(eq):
        ev = evidence[model, sid]
        parts = [f"species={sid}"]
        for kind, label in (("chebi", "ChEBI"), ("kegg_compound", "KEGG-compound")):
            items = list(dict.fromkeys(ev.get(kind, [])))
            if items:
                parts.append(label + "=" + ",".join(items))
        blocks.append(f"{names.get((model, sid), sid)} [{'; '.join(parts)}]")
    return query_text({"reaction_equation": eq, "substrate_names": substrates, "product_names": products,
                       "participant_evidence": "; ".join(blocks)})


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def attr(node, name, default=""):
    return next((v for k, v in node.attrib.items() if k.rsplit("}", 1)[-1] == name), default)


def resources(node):
    result = []
    for section in node:
        if tag(section) != "annotation":
            continue
        parents = {child: parent for parent in section.iter() for child in parent}
        for el in section.iter():
            uri = attr(el, "resource")
            if not uri:
                continue
            ancestor = el
            while ancestor in parents and not ancestor.tag.startswith("{http://biomodels.net/biology-qualifiers/}"):
                ancestor = parents[ancestor]
            result.append((tag(ancestor) if ancestor is not section else "", uri))
    return result


def ecs_from_resources(uris):
    return sorted({m[1] for _, uri in uris
                   if (m := re.search(rf"ec-code[/_:]({EC})$", uri, re.I))})


def reaction_metadata(reaction, species, genes):
    rid, name = attr(reaction, "id"), attr(reaction, "name")
    uri = resources(reaction)
    sources = []
    for field, value in (("reaction_id", rid), ("reaction_name", name)):
        for ec in EC_TEXT.findall(value):
            sources.append([ec, field, "", "uncertain"])
        if (m := EC_ID.fullmatch(value)) and ".".join(m.groups()) not in EC_TEXT.findall(value):
            sources.append([".".join(m.groups()), field, "", "uncertain"])
    for ec in ecs_from_resources(uri):
        sources.append([ec, "reaction_cvterm", "", "uncertain"])
    associated = []
    for child in reaction:
        if tag(child) == "listOfModifiers":
            associated.extend(("modifier", attr(ref, "species"), species[attr(ref, "species")]) for ref in child)
        if tag(child) == "geneProductAssociation":
            associated.extend(("gene_product", attr(ref, "geneProduct"), genes[attr(ref, "geneProduct")])
                              for ref in child.iter() if tag(ref) == "geneProductRef" and attr(ref, "geneProduct") in genes)
    proteins, associated_names, assoc_ids = set(), set(), []
    for role, sid, entry in associated:
        node_uris = resources(entry)
        names = [attr(entry, field) for field in ("name", "label") if attr(entry, field)]
        associated_names.update(names)
        assoc_ids.append(f"{role}:{sid}")
        for _, link in node_uris:
            if re.search(r"uniprot|ncbiprotein|refseq|ensembl\.protein", link, re.I):
                proteins.add(link)
        if m := EC_ID.fullmatch(sid):
            sources.append([".".join(m.groups()), role + "_structured_id", sid,
                            "uncertain" if any(REACTION_LINK.search(link) for _, link in node_uris) else "permissible"])
        for ec in set(ecs_from_resources(node_uris)) | {ec for text in names for ec in EC_TEXT.findall(text)}:
            sources.append([ec, role + "_name_or_cvterm", sid, "uncertain"])
    sources = sorted(sources)
    good = sorted({entry[0] for entry in sources if entry[3] == "permissible"})
    informative_name = bool(name.strip() and name.casefold() != rid.casefold()
                            and not re.fullmatch(r"(?:reaction|rxn|v|r)[ _:-]*\d+", name, re.I)
                            and not re.search(r"\bR\d{5}\b", name, re.I))
    return {"reaction_name": name, "informative_reaction_name": informative_name,
            "descriptive_reaction_id_heuristic": bool(re.search(r"[A-Za-z]{3}", rid) and not re.match(r"^(reaction|rxn)[_-]?\d+$", rid, re.I)),
            "model_ec_evidence": json.dumps(sources), "permissible_ec": "|".join(good),
            "uncertain_ec": any(x[3] == "uncertain" for x in sources),
            "associated_ids": "|".join(assoc_ids), "associated_names_audit_only": "|".join(sorted(associated_names)),
            "protein_evidence_audit_only": "|".join(sorted(proteins)),
            "gpr": any(tag(x) == "geneProductAssociation" for x in reaction),
            "reaction_crossref_excluded": any(REACTION_LINK.search(link) or re.search(r"\bR\d{5}\b", link) for _, link in uri),
            "reaction_kegg_token_in_name_or_id": bool(re.search(r"(?<![A-Z0-9])R\d{5}(?!\d)", rid + " " + name, re.I)),
            "reaction_notes": any(tag(x) == "notes" and any(y.strip() for y in x.itertext()) for x in reaction),
            "structured_reaction_notes": any(tag(x) == "notes" and any(tag(y) in {"table", "li", "dl", "a"} for y in x.iter()) for x in reaction),
            "pathway_annotation": any(re.search(r"pathway|reactome", link, re.I) for _, link in uri)}


def lookup_species(base_name, base, raw, labels, mapping):
    chebi = sorted(set(base.get("chebi", [])))
    direct = sorted(set(base.get("kegg_compound", [])))
    # Historical species evidence lacks qualifier status. Check native identity assertions before extension.
    identities = {link.upper() for qualifier, link in raw if qualifier == "is"}
    accepted = [c for c in chebi if any(re.search(r"[/_:]CHEBI[:_]" + c.split(":")[1] + r"$", uri)
                                        or uri.endswith("/CHEBI/" + c.split(":")[1]) for uri in identities)]
    label = labels.get(accepted[0].split(":")[1], "") if len(chebi) == len(accepted) == 1 else ""
    mapped_ids = sorted(set(mapping.get(accepted[0], []))) if len(chebi) == len(accepted) == 1 else []
    conflict = bool(direct and mapped_ids and set(direct).isdisjoint(mapped_ids))
    ambiguous = len(chebi) > 1 or len(direct) > 1 or len(mapped_ids) > 1
    normalized = lambda text: " ".join(text.casefold().split())
    return {"chebi": chebi, "direct_kegg": direct, "qualifier_checked_chebi": accepted,
            "canonical_name": label, "mapped_kegg": mapped_ids, "ambiguous": ambiguous,
            "conflict": conflict, "unsupported": set(chebi) != set(accepted),
            "missing_identity": not (chebi or direct), "missing_label": bool(accepted and len(chebi) == 1 and not label),
            "missing_mapping": bool(accepted and len(chebi) == 1 and not mapped_ids),
            "new_name": label if label and not ambiguous and not conflict and normalized(label) != normalized(base_name) else "",
            "new_compound": mapped_ids[0] if len(mapped_ids) == 1 and not direct and not ambiguous else ""}


def main():
    phase = ROOT / "benchmark/phase3"
    base_cfg = read_json(phase / "retrieval_baselines/config.json")
    fusion = read_json(phase / "phase3b_fusion/config.json")
    grounded = read_json(phase / "phase3c_validation/config.json")
    phase1 = read_json(ROOT / "benchmark/data/VERSION.json")
    verify = {}

    def check(rel, expected, portable=False):
        actual = sha(ROOT / rel, portable)
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {rel} ({actual})")
        verify[rel] = actual

    check(ROOT_FILES["splits"], base_cfg["inputs"][ROOT_FILES["splits"]], True)
    check("benchmark/manifest/models.txt", phase1["manifest_sha256"], True)
    check("benchmark/manifest/model_registry.json", phase1["registry_sha256"], True)
    allowed = scope(ROOT / ROOT_FILES["splits"])
    allowed_models = {r["model_id"] for r in allowed}
    keyset = {(r["model_id"], r["reaction_id"]) for r in allowed}
    for path, expected, portable in [
        (fusion["catalog"]["source_path"], fusion["catalog"]["source_sha256"], False),
        (fusion["catalog"]["path"], fusion["catalog"]["sha256"], True),
        *((r["path"], r["sha256"], True) for r in fusion["components"]),
        (grounded["retrieval"]["fusion_path"], grounded["retrieval"]["fusion_sha256"], False),
        (grounded["population"]["source"], grounded["population"]["sha256"], True),
    ]:
        check(path, expected, portable)
    archive_registry = read_json(ROOT / "benchmark/dist/aaaim-phase3b-selected-epoch1-inference.registry.json")
    archive = archive_registry["archive"]
    check(archive["gitignored_path"], archive["sha256"])
    query_path = "benchmark/phase3/retrieval_baselines/queries.jsonl"
    query_manifest = read_json(phase / "retrieval_baselines/artifact_manifest.json")
    query_sha = next(r["sha256"] for r in query_manifest["files"] if r["path"] == query_path)
    check(query_path, query_sha, True)
    baseline_orig = load_query_archive(ROOT / query_path, allowed, verify)
    model_registry = read_json(ROOT / "benchmark/manifest/model_registry.json")
    model_digests = {r["model_id"]: r["local_sha256"] for r in model_registry["models"] if r["model_id"] in allowed_models}
    ev = defaultdict(lambda: defaultdict(list))
    for row in mixed_csv(ROOT / ROOT_FILES["species_evidence"], allowed_models,
                         ["model_id", "species_id", "annotation", "annotation_type"]):
        ev[row["model_id"], row["species_id"]][row["annotation_type"]].append(row["annotation"])
    names = {(r["model_id"], r["species_id"]): r["species_name"] for r in mixed_csv(
        ROOT / ROOT_FILES["species_names"], allowed_models, ["model_id", "species_id", "species_name"])}
    equations = {}
    mismatches = []
    for r in mixed_csv(ROOT / ROOT_FILES["reaction_text"], allowed_models,
                       ["model_id", "reaction_id", "reaction_equation", "substrate_names", "product_names"]):
        key = r["model_id"], r["reaction_id"]
        if key not in keyset:
            continue
        assert key not in equations
        equations[key] = r["reaction_equation"]
        if key in baseline_orig:
            actual = baseline_row(r["reaction_equation"], r["substrate_names"], r["product_names"], key[0], names, ev)
            if actual != baseline_orig[key]:
                mismatches.append(key)
    assert set(equations) == keyset
    label_file = "data/chebi/chebi2label.lzma"
    mapping_file = "data/kegg/chebi_to_kegg_map.lzma"
    with lzma.open(ROOT / label_file, "rb") as source:
        labels = pickle.load(source)
    with lzma.open(ROOT / mapping_file, "rb") as source:
        mapping = pickle.load(source)
    by_model = defaultdict(list)
    for r in allowed:
        by_model[r["model_id"]].append(r)
    reactions, participants = [], []
    for md, selection in sorted(by_model.items()):
        assert re.fullmatch(r"BIOMD\d{10}", md) and md in allowed_models
        rel = f"benchmark/models/{md}.xml"
        if (ROOT / rel).is_symlink():
            raise ValueError("Model symlink forbidden")
        check(rel, model_digests[md])
        model = next(n for n in ET.parse(ROOT / rel).getroot() if tag(n) == "model")
        species = {attr(n, "id"): n for section in model if tag(section) == "listOfSpecies" for n in section}
        genes = {attr(n, "id"): n for section in model if tag(section) == "listOfGeneProducts" for n in section}
        rxns = {attr(n, "id"): n for section in model if tag(section) == "listOfReactions" for n in section}
        for row in selection:
            rid = row["reaction_id"]
            ids_in_baseline = set(parse_participant_ids(equations[md, rid]))
            reaction = rxns[rid]
            metadata = reaction_metadata(reaction, species, genes)
            identity_flags = []
            first_participant = len(participants)
            for side, role in (("listOfReactants", "reactant"), ("listOfProducts", "product")):
                for section in reaction:
                    if tag(section) != side:
                        continue
                    for ref in section:
                        sid = attr(ref, "species")
                        node = species[sid]
                        raw = resources(node)
                        visible = names.get((md, sid), sid)
                        flags = lookup_species(visible, ev[md, sid], raw, labels, mapping)
                        explicit_enzyme = bool(EC_ID.fullmatch(sid) or any(
                            re.search(r"uniprot|ncbiprotein|ensembl\.protein", link, re.I) for _, link in raw))
                        chemical = not explicit_enzyme
                        if chemical and sid in ids_in_baseline:
                            identity_flags.append(flags)
                        participants.append({"split": row["split"], "model_id": md, "cluster_id": row["cluster_id"],
                            "reaction_id": rid, "species_id": sid, "role": role,
                            "stoichiometry_attribute": attr(ref, "stoichiometry", "1"),
                            "stoichiometry_kind": "math" if any(tag(x) == "stoichiometryMath" for x in ref)
                                                  else "attribute" if attr(ref, "stoichiometry") else "implicit_one",
                            "chemical_proxy": chemical, "baseline_participant": sid in ids_in_baseline,
                            "baseline_species_name": visible, "original_species_name": attr(node, "name"),
                            "compartment": attr(node, "compartment"), "formula": attr(node, "chemicalFormula"),
                            "charge": attr(node, "charge"), **{k: "|".join(v) if isinstance(v, list) else v for k, v in flags.items()}})
            rows_here = participants[first_participant:]
            compartments = {r["compartment"] for r in rows_here if r["compartment"]}
            reactions.append({"split": row["split"], "model_id": md, "cluster_id": row["cluster_id"], "reaction_id": rid,
                **metadata, "A": any(r["new_name"] for r in identity_flags),
                "B": any(r["new_compound"] for r in identity_flags), "C": bool(metadata["permissible_ec"]),
                "E": False, "E_status": "awaiting_source" if metadata["permissible_ec"] else "no_permissible_ec",
                "A_B_eligible_participants": len(identity_flags), "chemical_participants_proxy": sum(r["chemical_proxy"] for r in rows_here),
                "formula_available": any(r["formula"] for r in rows_here), "charge_available": any(r["charge"] for r in rows_here),
                "compartment_available": bool(compartments), "cross_compartment_proxy": len(compartments) > 1,
                "missing_identity": any(r["missing_identity"] for r in identity_flags),
                "ambiguous_identity_or_mapping": any(r["ambiguous"] for r in identity_flags),
                "chemical_mapping_conflict": any(r["conflict"] for r in identity_flags)})
    output_csv("metadata_availability.csv", reactions)
    output_csv("participant_metadata.csv", participants)
    summarize(reactions, participants)
    mapping_audit(reactions, fusion, label_file, mapping_file)
    output_json("benchmark_provenance.json", {
        "phase1_version": "phase1-v1", "phase1_provenance": "benchmark/data/VERSION.json",
        "phase2_freeze_manifest": "benchmark/PHASE2_MANIFEST.json", "split_manifest": ROOT_FILES["splits"],
        "population": {s: dict(zip(("reactions", "models", "clusters"), counts)) for s, counts in SPLITS.items()},
        "validation_pilot_reactions": 163, "verified": verify, "phase3b_checkpoint": archive_registry["selected_model"],
        "historical_bm25": base_cfg["bm25"], "historical_fusion": fusion["rrf"],
        "bm25_tokenizer": base_cfg["tokenizer"], "query_template": base_cfg["query_format"],
        "document_fields": base_cfg["document_fields"], "dense_pooling": "CLS", "dense_normalization": "L2", "dense_max_tokens": 256,
        "validation_baseline_queries_compared": len(baseline_orig), "baseline_query_mismatches": mismatches,
        "archive_applies_to": "full validation only", "scoring_executed": False,
        "excluded_content_policy": "Only split manifest keys and opaque mixed CSV row framing used for isolation.",
        "scope_disclosure": "The preliminary inventory printed part of the historical split-summary JSON, which includes test aggregates and cross-split target-overlap IDs. These were not used by the audit. No held-out reaction records or SBML models were opened."})
    print(f"Audited {len(reactions)} eligible rows and {len(participants)} participant occurrences. Baseline differences: {len(mismatches)}.")


def load_query_archive(path, allowed, verified):
    keys = {(r["model_id"], r["reaction_id"]) for r in allowed if r["split"] == "validation"}
    output = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["model_id"], row["reaction_id"]
            assert key in keys and key not in output and row["split"] == "validation"
            output[key] = row["query"]
    assert set(output) == keys
    verified[path.relative_to(ROOT).as_posix()] = sha(path, True)
    return output


def summarize(reactions, participants):
    result = []
    for split in SPLITS:
        group = [r for r in reactions if r["split"] == split]
        for level, key in (("split", "split"), ("model", "model_id"), ("cluster", "cluster_id")):
            for group_id in sorted({r[key] for r in group}):
                subset = [r for r in group if r[key] == group_id]
                part = [r for r in participants if r["split"] == split and r[key] == group_id and r["chemical_proxy"]]
                measures = {f: sum(bool(r[f]) for r in subset) for f in (
                    "A", "B", "C", "E", "informative_reaction_name", "uncertain_ec", "reaction_crossref_excluded",
                    "ambiguous_identity_or_mapping", "associated_ids", "gpr", "pathway_annotation",
                    "formula_available", "charge_available", "compartment_available", "cross_compartment_proxy",
                    "reaction_notes", "structured_reaction_notes", "protein_evidence_audit_only",
                    "associated_names_audit_only", "descriptive_reaction_id_heuristic", "reaction_kegg_token_in_name_or_id")}
                combinations = Counter("".join(f for f in "ABCE" if r[f]) for r in subset)
                measures.update({f"combination_{combo or 'none'}": combinations[combo]
                                 for combo in ("", "A", "B", "C", "AB", "AC", "BC", "ABC", "E", "AE", "BE", "CE", "ABE", "ACE", "BCE", "ABCE")})
                measures["E_pending_source"] = sum(r["E_status"] == "awaiting_source" for r in subset)
                for field, count in measures.items():
                    result.append({"split": split, "level": level, "group": group_id, "unit": "reaction",
                                   "field": field, "count": count, "denominator": len(subset), "proportion": count/len(subset)})
                for field in ("new_name", "new_compound", "chebi", "direct_kegg", "missing_identity", "missing_mapping",
                              "missing_label", "ambiguous", "conflict", "unsupported", "formula", "charge"):
                    count = sum(bool(r[field]) and (r["baseline_participant"] or field not in {"new_name", "new_compound"}) for r in part)
                    result.append({"split": split, "level": level, "group": group_id, "unit": "chemical_participant_occurrence_proxy",
                                   "field": field, "count": count, "denominator": len(part), "proportion": count/len(part) if part else ""})
                eligible = [r for r in part if r["qualifier_checked_chebi"] and "|" not in r["chebi"]]
                for field in ("missing_mapping", "ambiguous"):
                    count = sum(bool(r[field]) for r in eligible)
                    result.append({"split": split, "level": level, "group": group_id, "unit": "single_accepted_chebi_occurrence",
                                   "field": field, "count": count, "denominator": len(eligible), "proportion": count/len(eligible) if eligible else ""})
    output_csv("metadata_coverage_summary.csv", result)


def mapping_audit(rows, fusion, label_file, mapping_file):
    with lzma.open(ROOT / fusion["catalog"]["source_path"], "rb") as f:
        catalog = pickle.load(f)
    indexed_ecs, ortho = set(), defaultdict(set)
    for fields in catalog.values():
        indexed_ecs.update(re.findall(EC, fields.get("ENZYME") or ""))
        for line in (fields.get("ORTHOLOGY") or "").splitlines():
            if m := re.match(r"K\d{5}\s+(.+?)\s*\[EC:([^\]]+)\]", line.strip()):
                for code in re.findall(EC, m[2]):
                    ortho[code].add(m[1])
    prior = ROOT / "benchmark/case_studies/may_sershen_retrieval_ablation/followup/enzyme_names.csv"
    with prior.open(encoding="utf-8", newline="") as f:
        case_map = {r["original_ec"]: r for r in csv.DictReader(f)}
    observed = {ec for r in rows for ec, *_ in json.loads(r["model_ec_evidence"])}
    permissible = {ec for r in rows for ec in r["permissible_ec"].split("|") if ec}
    data = [{"ec": code, "observed_in_benchmark": code in observed, "permissible": code in permissible,
             "kegg_reaction_catalog_has_ec": code in indexed_ecs, "ko_label_count": len(ortho[code]),
             "ko_labels_audit_only": " | ".join(sorted(ortho[code])),
             "case_study_accepted_label_audit_only": case_map.get(code, {}).get("accepted_name", ""),
             "status_for_primary_E": "source_pending"} for code in sorted(observed | set(case_map))]
    output_csv("enzyme_name_mappings.csv", data)
    paths = (label_file, mapping_file, "data/kegg/kegg2ec.lzma", fusion["catalog"]["source_path"], prior.relative_to(ROOT).as_posix())
    output_json("mapping_resource_manifest.json", {
        "local_files": {p: sha(ROOT / p) for p in paths},
        "catalog_distinct_ecs": len(indexed_ecs), "catalog_ecs_with_ko_label": sum(bool(v) for v in ortho.values()),
        "catalog_ecs_with_multiple_ko_labels": sum(len(v) > 1 for v in ortho.values()),
        "observed_ecs": len(observed), "permissible_ecs": len(permissible),
        "enzyme_snapshot": None, "enzyme_mapping_approved_for_queries": False,
        "case_study_table_role": "case-study subset only; not a benchmark coverage snapshot",
        "considered_source": "https://www.kegg.jp/kegg/annotation/enzyme.html",
        "lookup_snapshot_and_retrieval_date": "pending user decision; no new download"})


if __name__ == "__main__":
    main()
