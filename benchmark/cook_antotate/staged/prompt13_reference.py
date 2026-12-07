"""Candidate-blind reference construction. Does not import prediction loaders."""
from collections import Counter, defaultdict
import csv
import json
import re
import subprocess
from urllib.parse import unquote

from audit_normalization import check, load_json
import prompt13_common as c
from runner import MODEL_SHA256, digest, file_sha, write_new

OUT = c.PRIVATE / 'reference-mapping-frozen.json'
PROOF = c.PRIVATE / 'reference-freeze-proof.json'


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def chebi(value):
    value = unquote(str(value)).strip().upper()
    match = re.fullmatch(r'(?:CHEBI[:_])?(\d+)', value)
    if not match:
        match = re.search(r'(?:/|:)CHEBI[:_](\d+)$', value)
    check(match is not None, 'Unrecognized ChEBI identifier; no name-based inference permitted')
    return 'CHEBI:' + match[1]


def kegg(value):
    value = unquote(str(value)).strip()
    match = re.search(r'(?:^|[:/])([CDG]\d{5})$', value, re.I)
    check(match is not None, 'Unrecognized species KEGG identifier')
    identifier = match[1].upper()
    namespace = {'C': 'kegg.compound', 'D': 'kegg.drug', 'G': 'kegg.glycan'}[identifier[0]]
    for stated in ('kegg.compound', 'kegg.drug', 'kegg.glycan'):
        if stated in value.lower():
            check(stated == namespace, 'Explicit KEGG namespace contradicts accession')
    return namespace, identifier


def inverse_mapping(raw):
    from core.reaction.hierarchy_relaxation import merge_chebi_to_kegg_mapping
    merged = merge_chebi_to_kegg_mapping(raw)
    inverse = defaultdict(set)
    edges, unsupported = set(), 0
    for key, values in merged.items():
        cid = chebi(key)
        for value in values:
            namespace, kid = kegg(value)
            if namespace != 'kegg.compound':
                unsupported += 1
                continue
            edges.add((cid, kid))
            inverse[kid].add(cid)
    return {kid: sorted(values) for kid, values in sorted(inverse.items())}, {
        'raw_keys': len(raw), 'merged_keys': len(merged), 'normalized_unique_edges': len(edges),
        'mapped_kegg_compounds': len(inverse), 'noncompound_edges_excluded': unsupported,
        'one_to_many_relationships_preserved': True, 'ontology_expansion': False}


def construct(population, correspondence, eligibility, primary, secondary, inverse):
    check(population == [r['s001_id'] for r in correspondence] and len(population) == len(set(population)), 'Species correspondence ordering mismatch')
    rows = []
    for pair in correspondence:
        sid = pair['s001_id']
        check(pair['mapping'] == 'one_to_one' and pair['same_structural_record'] == 'True', 'Unverified correspondence')
        a, b = primary[pair['s004_id']], secondary[pair['s005_id']]
        check(a == b, 'S004/S005 published annotation mismatch')
        check(len(a) <= 1, 'Multiple published assertions require explicit handling')
        original = a[0] if a else None
        namespace, identifier = kegg(original['uri']) if original else ('', '')
        options = inverse.get(identifier, []) if namespace == 'kegg.compound' else []
        status = ('missing_reference' if original is None else 'unsupported_namespace' if namespace != 'kegg.compound' else
                  'unique' if len(options) == 1 else 'multiple' if options else 'unmapped_compound')
        phase = eligibility[sid]
        rows.append({'species_id': sid, 's004_id': pair['s004_id'], 's005_id': pair['s005_id'],
            'published': original is not None, 'published_uri': original['uri'] if original else '',
            'published_identifier': identifier, 'published_namespace': namespace,
            'published_qualifier': original['qualifier'] if original else '', 'secondary_consistent': True,
            'mapping_status': status, 'mapped_chebi_ids': list(options),
            'unique_mapping_eligible': len(options) == 1, 'any_mapping_eligible': bool(options),
            'phase1_category': phase['category'], 'phase1_chemical_eligible': phase['prediction_eligibility'] == 'eligible' and phase['category'] == 'chemical',
            'carrier_bound': phase['category'] == 'protein_bound_chemical',
            'mapping_meaning': 'database_crossreferences_not_adjudicated_biological_equivalences'})
    return rows


def freeze():
    c.setup()
    check(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=c.REPO, text=True).strip() == c.START, 'Unexpected Prompt 13 starting commit')
    before = c.protected()  # byte hashing only; no frozen prediction payloads are opened
    write_new(c.PRIVATE / 'protected-before.json', before)
    with c.evaluation_only():
        import libsbml
        import sys
        sys.path.insert(0, str(c.AUDIT))
        from inventory import convert, annotations, structure
        inventory = load_json(c.AUDIT / 'model_inventory.json')
        for spec in inventory['source_files'].values():
            check(file_sha(spec['path']) == spec['sha256'], 'Original source/reference changed')
        s001 = c.CASE / 'prediction_inputs/S001_unannotated.sbml'
        check(file_sha(s001) == MODEL_SHA256, 'S001 changed')
        docs = {'S001': libsbml.readSBMLFromFile(str(s001)), 'S004': libsbml.readSBMLFromString(convert('s004.txt')),
                'S005': libsbml.readSBMLFromFile(inventory['source_files']['S005']['path'])}
        check(all(d.getModel() is not None and d.getNumErrors() == 0 for d in docs.values()), 'Reference/model parse errors')
        models = {k: v.getModel() for k, v in docs.items()}
        check(structure(models['S001']) == structure(models['S004']) == structure(models['S005']), 'Existing structural correspondence no longer holds')
        population = [s.getId() for s in models['S001'].getListOfSpecies()]
        check(len(population) == 101 and models['S001'].getNumReactions() == 94, 'S001 population')
        correspondence = csv_rows(c.AUDIT / 'species_id_mapping.csv')
        eligibility = {r['entity_id']: r for r in csv_rows(c.AUDIT / 'evaluation_eligibility.csv') if r['entity_type'] == 'species'}
        check(set(eligibility) == set(population), 'Established eligibility population mismatch')
        check(file_sha(c.MAPPING) == c.MAPPING_SHA, 'Mapping resource checksum mismatch')
        version = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', str(c.MAPPING.relative_to(c.REPO))], cwd=c.REPO, text=True).strip()
        check(version == '92d22ceffaf2e5293c1aa5f895e7c3801df803a8', 'Mapping snapshot version mismatch')
        from core.database_search import load_chebi2kegg_dict
        raw = load_chebi2kegg_dict()
        inverse, stats = inverse_mapping(raw)
        rows = construct(population, correspondence, eligibility,
            {s.getId(): annotations(s) for s in models['S004'].getListOfSpecies()},
            {s.getId(): annotations(s) for s in models['S005'].getListOfSpecies()}, inverse)
        published = {r['s001_id']: r for r in csv_rows(c.AUDIT / 'reference_annotations.csv') if r['entity_type'] == 'species'}
        for row in rows:
            check(row['published'] == (row['species_id'] in published), 'Published reference presence differs from inventory')
            if row['published']:
                old = published[row['species_id']]
                check(row['published_uri'] == old['original_uri'] and row['published_qualifier'] == old['qualifier']
                      and row['mapped_chebi_ids'] == sorted(json.loads(old['chebi_crossreference_candidates'])), 'Prior candidate-blind reference mapping differs')
        status = Counter(r['mapping_status'] for r in rows)
        eligible_status = Counter(r['mapping_status'] for r in rows if r['phase1_chemical_eligible'])
        namespaces = Counter(r['published_namespace'] for r in rows if r['published'])
        check(status == {'unique': 35, 'multiple': 15, 'unmapped_compound': 1, 'unsupported_namespace': 12, 'missing_reference': 38}, 'Unexpected reference population')
        check(eligible_status == {'unique': 32, 'multiple': 15, 'unmapped_compound': 1, 'unsupported_namespace': 12}, 'Unexpected eligible chemical subset')
        check(namespaces == {'kegg.compound': 51, 'kegg.drug': 11, 'kegg.glycan': 1}
              and sum(r['carrier_bound'] and r['published'] for r in rows) == 3, 'Unexpected namespace/carrier inventory')
        sources = {str(p.relative_to(c.REPO)): file_sha(p) for p in (s001, c.MAPPING, c.AUDIT/'species_id_mapping.csv',
            c.AUDIT/'evaluation_eligibility.csv', c.AUDIT/'reference_annotations.csv')}
        sources.update({k: spec['sha256'] for k, spec in inventory['source_files'].items()})
        payload = {'population': population, 'references': rows, 'sources': sources, 'mapping_snapshot_commit': version,
                   'mapping_resource_sha256': c.MAPPING_SHA, 'conditions': {'A': 'all unique mappings; no adjudication', 'B': 'all mapped identifiers; no option selection'},
                   'prediction_payloads_read': False, 'reference_code_sha256': file_sha(__file__)}
        artifact = c.evaluation_seal('species_reference_mapping', payload)
        write_new(OUT, artifact)
        proof = {'canonical_seal': artifact['sha256'], 'serialized_sha256': file_sha(OUT)}
        write_new(PROOF, proof)
        c.read_evaluation(OUT, 'species_reference_mapping', PROOF)
        write_new(c.EVIDENCE/'reference_populations.json', {'population': 101, 'published': 63, 'unpublished': 38,
            'namespaces': dict(namespaces), 'mapping_status': dict(status), 'chemical_eligible_status': dict(eligible_status),
            'carrier_bound_published': 3, 's004_s005_consistent': 101, 'resource_structure': {
                'container': type(raw).__name__, 'key_types': dict(Counter(type(k).__name__ for k in raw)),
                'value_types': dict(Counter(type(v).__name__ for v in raw.values())), **stats},
            'mapping_resource_sha256': c.MAPPING_SHA, 'mapping_snapshot_commit': version, 'freeze': proof,
            'prediction_payloads_read_during_reference_construction': False, 'independently_adjudicated_equivalences': False})
    c.preservation()
    print(json.dumps({'reference_freeze': proof, 'mapping_status': dict(status), 'eligible_status': dict(eligible_status)}))


if __name__ == '__main__':
    freeze()
