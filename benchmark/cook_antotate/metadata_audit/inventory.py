"""Local-only conversion, inventory and reference preparation; never inference.

Invoke using the original repository aaaim/Scripts/python.exe.
"""
from pathlib import Path
import antimony
import libsbml
import json
import hashlib
import re
import csv
import lzma
import pickle
import subprocess
import sys
import importlib.metadata
from collections import Counter

AUDIT = Path(__file__).resolve().parent
CASE = AUDIT.parent
WORKTREE = CASE.parents[1]
ROOT = WORKTREE.parents[2]
SOURCE = ROOT / 'benchmark/case_studies/cook_antotate'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def convert(suffix):
    antimony.clearPreviousLoads()
    antimony.freeAll()
    result = antimony.loadAntimonyFile(str(SOURCE / ('pcbi.1014227.' + suffix)))
    if result < 0:
        raise RuntimeError(antimony.getLastError())
    return antimony.getSBMLString(antimony.getMainModuleName())


def annotations(entity):
    rows = []
    for term in entity.getCVTerms():
        qualifier = (libsbml.BiolQualifierType_toString(term.getBiologicalQualifierType())
                     if term.getQualifierType() == libsbml.BIOLOGICAL_QUALIFIER else
                     'model:' + libsbml.ModelQualifierType_toString(term.getModelQualifierType()))
        for i in range(term.getNumResources()):
            rows.append({'qualifier': qualifier, 'uri': term.getResourceURI(i)})
    return rows


def refs(items):
    return [(r.getSpecies(), r.getStoichiometry(),
             libsbml.formulaToL3String(r.getStoichiometryMath().getMath()) if r.isSetStoichiometryMath() else '')
            for r in items]


def structure(model):
    return {
        'compartments': {x.getId(): [x.getSize(), x.getSpatialDimensions(), x.getConstant(), x.getUnits()]
                         for x in model.getListOfCompartments()},
        'species': {x.getId(): [x.getCompartment(), x.getBoundaryCondition(), x.getConstant(),
                               x.getHasOnlySubstanceUnits(), x.getInitialAmount() if x.isSetInitialAmount() else None,
                               x.getInitialConcentration() if x.isSetInitialConcentration() else None,
                               x.getSubstanceUnits()] for x in model.getListOfSpecies()},
        'reactions': {x.getId(): {'reactants': refs(x.getListOfReactants()), 'products': refs(x.getListOfProducts()),
                                 'modifiers': [m.getSpecies() for m in x.getListOfModifiers()],
                                 'reversible': x.getReversible(), 'compartment': x.getCompartment(),
                                 'kinetic_law': libsbml.formulaToL3String(x.getKineticLaw().getMath()) if x.isSetKineticLaw() else ''}
                      for x in model.getListOfReactions()},
        'parameters': {x.getId(): [x.getValue() if x.isSetValue() else None, x.getConstant(), x.getUnits()]
                       for x in model.getListOfParameters()},
        'initial_assignments': {x.getSymbol(): libsbml.formulaToL3String(x.getMath()) for x in model.getListOfInitialAssignments()},
        'rules': [(x.getElementName(), x.getVariable(), libsbml.formulaToL3String(x.getMath())) for x in model.getListOfRules()],
        'events': [x.toSBML() for x in model.getListOfEvents()],
        'functions': {x.getId(): libsbml.formulaToL3String(x.getMath()) for x in model.getListOfFunctionDefinitions()},
        'units': {x.getId(): x.toSBML() for x in model.getListOfUnitDefinitions()},
    }


def write_json(name, value):
    (AUDIT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(name, rows):
    with (AUDIT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict,list,tuple)) else v
                             for k,v in row.items()})


def elements(model):
    return [model, *model.getListOfAllElements()]


def species_class(sid):
    # Only S001 IDs and reaction roles inform this classification. Never reference labels.
    if re.fullmatch('[eh]EC[0-9]+', sid):
        return 'enzyme_or_complex', 'ambiguous', 'EC-coded catalytic pool; molecular identity, subunit composition and taxon unspecified'
    if sid in {'Dihydrolipoylprotein', 'LipoylP', 'GcvHSaminomethylN6dihydrolipoylLlysine'}:
        return 'protein_bound_chemical', 'ambiguous', 'Protein-bound chemical state; whole-protein identity versus modified group needs review'
    return 'chemical', 'eligible', 'Chemical-like S001 identifier and metabolic participant; class-level identity allowed, no reference used'


def main():
    assert Path(sys.executable).resolve() == (ROOT / 'aaaim/Scripts/python.exe').resolve()
    assert subprocess.check_output(['git','-C',str(WORKTREE),'branch','--show-current'],text=True).strip() == 'benchmark/cook-antotate-case-study'
    inputs = {s: SOURCE / ('pcbi.1014227.' + suffix) for s,suffix in
              [('S001','s001.txt'),('S004','s004.txt'),('S005','s005.sbml')]}
    before = {k: sha(p) for k,p in inputs.items()}
    assert before['S005'] == 'cd0452afe48678c67bf8a51777399bf9011406d061225ff36ceefcad947a76eb'
    # Produce the prediction artifact BEFORE opening either reference in this process.
    prediction_text = convert('s001.txt')
    doc = libsbml.readSBMLFromString(prediction_text)
    a = doc.getModel()
    assert a is not None and doc.getNumErrors() == 0
    assert not any(annotations(x) or x.isSetAnnotation() for x in elements(a))
    assert not any(x.getName() for x in [a,*a.getListOfSpecies(),*a.getListOfReactions()])
    assert not re.search(r'identifiers\.org|CHEBI[:/]|kegg[/:]|uniprot[/:]', prediction_text, re.I)
    derived_dir = CASE / 'prediction_inputs'
    derived_dir.mkdir(exist_ok=True)
    derived = derived_dir / 'S001_unannotated.sbml'
    if derived.exists() and derived.read_text(encoding='utf-8') != prediction_text:
        raise RuntimeError('Existing derived prediction differs; refusing overwrite')
    derived.write_text(prediction_text, encoding='utf-8')
    roundtrip = libsbml.readSBMLFromFile(str(derived))
    assert structure(a) == structure(roundtrip.getModel())
    source_text = inputs['S001'].read_text(encoding='utf-8')
    declared_species = set(re.findall(r'^species\s+([A-Za-z_][A-Za-z_0-9]*)\s*;',source_text,re.M))
    declared_reactions = set(re.findall(r'^([A-Za-z_][A-Za-z_0-9]*)\s*:\s*[^;]*->[^;]*;',source_text,re.M))
    reaction_sides = re.findall(r'^[A-Za-z_][A-Za-z_0-9]*\s*:\s*([^;]*->[^;]*);',source_text,re.M)
    implicit_species = {token for side in reaction_sides for token in re.findall(r'\b[A-Za-z_][A-Za-z_0-9]*\b',side)}
    assert declared_species | implicit_species == {s.getId() for s in a.getListOfSpecies()}
    assert declared_reactions == {r.getId() for r in a.getListOfReactions()}
    # Read reference models only after the independent artifact and integrity checks above.
    reference_text = convert('s004.txt')
    docs = {'S001':doc, 'S004':libsbml.readSBMLFromString(reference_text),
            'S005':libsbml.readSBMLFromFile(str(inputs['S005']))}
    models = {k:d.getModel() for k,d in docs.items()}
    b,c = models['S004'],models['S005']
    comparisons = {}
    for left,right in [('S001','S004'),('S004','S005'),('S001','S005')]:
        ls,rs = structure(models[left]),structure(models[right])
        comparisons[left+'_'+right] = {
            'structural_sections_equal': {k: ls[k] == rs[k] for k in ls},
            'species_names_changed': sum(s.getName()!=models[right].getSpecies(s.getId()).getName() for s in models[left].getListOfSpecies()),
            'reaction_names_changed': sum(s.getName()!=models[right].getReaction(s.getId()).getName() for s in models[left].getListOfReactions()),
            'reference_annotations_equal': all(annotations(x)==annotations(models[right].getElementBySId(x.getId()))
                for x in [*models[left].getListOfSpecies(),*models[left].getListOfReactions()])}
        assert all(comparisons[left+'_'+right]['structural_sections_equal'].values())
    write_json('structural_comparison.json', comparisons)
    species_rows = []
    reaction_rows = []
    for s in a.getListOfSpecies():
        sid = s.getId()
        category,status,reason = species_class(sid)
        incident = [r.getId() for r in a.getListOfReactions()
                    if sid in {x.getSpecies() for x in [*r.getListOfReactants(),*r.getListOfProducts(),*r.getListOfModifiers()]}]
        species_rows.append({'entity_id':sid,'name':s.getName(),'compartment':s.getCompartment(),
            'category':category,'eligibility':status,'reason':reason,'classification_source':'S001 only',
            'boundary_condition':s.getBoundaryCondition(),'constant':s.getConstant(),
            'incident_reactions':incident,'existing_annotations':annotations(s),
            'taxon':'unknown','biological_entity_group':sid,
            'review_flag':'generic chemical class' if sid in {'QH2','Ubiquinone'} else
                          ('ambiguous identity/type' if status=='ambiguous' else '')})
    for r in a.getListOfReactions():
        lhs,rhs = refs(r.getListOfReactants()),refs(r.getListOfProducts())
        is_sink = not rhs and len(lhs)==1 and species_class(lhs[0][0])[0]=='enzyme_or_complex'
        enzymes = sorted({sid for sid,_,_ in lhs+rhs if re.fullmatch('[eh]EC[0-9]+',sid)})
        reaction_rows.append({'entity_id':r.getId(),'name':r.getName(),
            'category':'enzyme_degradation_sink' if is_sink else 'biochemical_transformation',
            'eligibility':'ineligible_exact_kegg_identity' if is_sink else 'eligible',
            'reason':'Single catalytic pool disappears with kdeg rate; no biochemical degradation products specified'
                     if is_sink else 'Nonempty chemical substrate and product sides; explicit catalytic pool on both sides',
            'reactants':lhs,'products':rhs,'modifiers':[m.getSpecies() for m in r.getListOfModifiers()],
            'reversible_sbml':r.getReversible(),'kinetic_law':structure(a)['reactions'][r.getId()]['kinetic_law'],
            'compartments':sorted({a.getSpecies(sid).getCompartment() for sid,_,_ in lhs+rhs}),
            'enzyme_ids_available':enzymes,'explicit_dotted_ec':[],
            'phase3d_recognized_ec':'none: eEC/hEC undelimited IDs do not match EC_VARIABLE',
            'review_required':True,'existing_annotations':annotations(r)})
    write_csv('species_inventory.csv',species_rows)
    write_csv('reaction_inventory.csv',reaction_rows)
    for kind,items in [('species',a.getListOfSpecies()),('reaction',a.getListOfReactions())]:
        write_csv(kind+'_id_mapping.csv',[{'s001_id':x.getId(),'s004_id':x.getId(),'s005_id':x.getId(),
            'mapping':'one_to_one','same_structural_record':True,'same_reaction_context':True,
            'evidence':'Full structural comparison incl. stoichiometry, roles, compartment, kinetics, rules; not ID equality alone',
            'biological_identity_independently_validated':False} for x in items])
    mapping_file = WORKTREE / 'data/kegg/chebi_to_kegg_map.lzma'
    assert sha(mapping_file)=='5fad31bca2b45cdb6017836ac8c313d35f3d83e36db177a7b0b2b9ad2cb4528f'
    with lzma.open(mapping_file,'rb') as stream: chemapping = pickle.load(stream)
    inverse = {}
    for chebi,values in chemapping.items():
        for code in ([values] if isinstance(values,str) else values):
            inverse.setdefault(code,set()).add(chebi)
    reference_rows = []
    s004_lines = inputs['S004'].read_text(encoding='utf-8').splitlines()
    for entity in [b,*b.getListOfSpecies(),*b.getListOfReactions()]:
        for ref in annotations(entity):
            code = ref['uri'].rsplit('/',1)[-1]
            namespace = {'C':'kegg.compound','D':'kegg.drug','G':'kegg.glycan','R':'kegg.reaction'}.get(code[:1],'unknown')
            matches = sorted(inverse.get(code,set())) if namespace=='kegg.compound' else []
            lines = [i for i,line in enumerate(s004_lines,1) if line.strip().startswith(entity.getId()+' identity ') and ref['uri'] in line]
            assert len(lines)==1
            reference_rows.append({'entity_type':entity.getElementName(),'entity_id':entity.getId(),
                's001_id':entity.getId(),'original_uri':ref['uri'],'original_identifier':code,
                'namespace':namespace,'qualifier':ref['qualifier'],'primary_source':'S004',
                's004_line':lines[0],'s004_reference_name':entity.getName(),
                'secondary_source':'S005','s005_agrees':ref in annotations(c.getSpecies(entity.getId())),
                'direct_aaaim_target_compatible':False,
                'normalization':'URI namespace disambiguated by accession prefix; original preserved',
                'chebi_crossreference_candidates':matches,'candidate_count':len(matches),
                'mapping_status':'requires_crossreference_review' if matches else 'no_local_exact_compound_mapping',
                'accepted_reference_status':'published_unverified',
                'review_reason':'Chemical meaning and namespace must be reviewed; crossreference candidates are not accepted equivalence'})
    assert len(reference_rows)==63 and all(x['s005_agrees'] for x in reference_rows)
    write_csv('reference_annotations.csv',reference_rows)
    ref_by_id = {r['entity_id']:r for r in reference_rows}
    eligibility = []
    for kind,rows in [('species',species_rows),('reaction',reaction_rows)]:
        for row in rows:
            ref = ref_by_id.get(row['entity_id']) if kind=='species' else None
            eligibility.append({'entity_type':kind,'entity_id':row['entity_id'],'category':row['category'],
                'prediction_eligibility':row['eligibility'],'eligibility_source':'S001 only','reason':row['reason'],
                'published_reference_count':int(ref is not None),'direct_target_reference_count':0,
                'reference_namespace':ref['namespace'] if ref else '',
                'local_crossreference_candidates':ref['candidate_count'] if ref else 0,
                'reference_status':'published_unverified' if ref else 'unknown_not_negative',
                'manual_review_required':bool(ref) or row.get('review_required',False) or row['eligibility']=='ambiguous'})
    write_csv('evaluation_eligibility.csv',eligibility)
    registry = json.loads((WORKTREE/'benchmark/manifest/model_registry.json').read_text())
    registry_models = registry['models']
    keywords = ['cook','antotate','1014227']
    matches = [entry['model_id'] for entry in registry_models if any(k in json.dumps(entry).lower() for k in keywords)]
    digest_matches = [entry['model_id'] for entry in registry_models if any(v in json.dumps(entry) for v in [*before.values(),sha(derived)])]
    with (WORKTREE/'benchmark/phase3/splits.csv').open(encoding='utf-8-sig',newline='') as f:
        # Use assignment metadata only. Never open reaction inputs, target tables or rankings.
        splits = [{k:r[k] for k in ['model_id','cluster_id','split']} for r in csv.DictReader(f)]
    with (WORKTREE/'benchmark/data/model_clusters.csv').open(encoding='utf-8-sig',newline='') as f:
        clusters = list(csv.DictReader(f))
    overlap = {'registry_models':len(registry_models),'registry_keyword_hits':matches,
        'registry_exact_checksum_hits':digest_matches,'keywords':keywords,
        'assignment_model_counts':{split:len({r['model_id'] for r in splits if r['split']==split}) for split in ['train','validation','test']},
        'case_alias_in_assignments':any(any(k in r['model_id'].lower() for k in keywords) for r in splits),
        'case_alias_in_clusters':any(any(k in r['model_id'].lower() for k in keywords) for r in clusters),
        'cluster_membership':'unresolved: no verified accession or alias for unnamed S001 model',
        'independent_held_out_claim_supported':False,
        'limits':'Registry name/checksum absence does not exclude differently serialized aliases, related models or database-derived encoder training overlap',
        'inspected_manifest_paths':['benchmark/manifest/model_registry.json','benchmark/phase3/splits.csv',
           'benchmark/data/model_clusters.csv','benchmark/phase3/phase3b_full/dataset_manifest.json'],
        'held_out_entity_inputs_or_answers_opened':False}
    write_json('overlap_evidence.json',overlap)
    inventory = {
        'schema':'cook-antotate-inventory-v1','prediction_source':'S001 only',
        'model_id':a.getId(),'model_name':a.getName(),'description':'No explicit model name/description in S001',
        'organism':'unspecified; eEC/hEC prefixes are not a documented taxon assignment', 'taxonomy_ids':[],
        'versions':{k:{'species':m.getNumSpecies(),'reactions':m.getNumReactions(),'compartments':m.getNumCompartments(),
            'parameters':m.getNumParameters(),'rules':m.getNumRules(),'initial_assignments':m.getNumInitialAssignments(),
            'events':m.getNumEvents(),'species_with_names':sum(bool(s.getName()) for s in m.getListOfSpecies()),
            'reaction_names':sum(bool(r.getName()) for r in m.getListOfReactions()),
            'cv_resources_all_elements':sum(len(annotations(x)) for x in elements(m)),
            'parse_errors':docs[k].getNumErrors()} for k,m in models.items()},
        'species_categories':dict(Counter(r['category'] for r in species_rows)),
        'species_eligibility':dict(Counter(r['eligibility'] for r in species_rows)),
        'reaction_categories':dict(Counter(r['category'] for r in reaction_rows)),
        'reaction_eligibility':dict(Counter(r['eligibility'] for r in reaction_rows)),
        'reversible_sbml':sum(r.getReversible() for r in a.getListOfReactions()),
        'species_instance_count':a.getNumSpecies(),'distinct_species_ids':len({s.getId() for s in a.getListOfSpecies()}),
        'biological_identity_deduplication':'No cross-compartment duplicates; EC-code-like aliases not merged into molecular identities',
        'reference_namespaces':dict(Counter(r['namespace'] for r in reference_rows)),
        'reference_mapping_candidate_counts':dict(Counter('zero' if r['candidate_count']==0 else 'one' if r['candidate_count']==1 else 'multiple' for r in reference_rows)),
        'eligible_chemicals_with_compound_refs':sum(r['namespace']=='kegg.compound' and species_class(r['entity_id'])[1]=='eligible' for r in reference_rows),
        'eligible_chemicals_with_mapping_candidates':sum(r['candidate_count']>0 and species_class(r['entity_id'])[1]=='eligible' for r in reference_rows),
        'direct_chebi_reference_entities':0,'uniprot_reference_entities':0,'reaction_reference_entities':0,
        'conversion':{'tool':'antimony','version':importlib.metadata.version('antimony'),
            'api':'clearPreviousLoads(); freeAll(); loadAntimonyFile(S001); getSBMLString(getMainModuleName())',
            'command':'& .\\aaaim\\Scripts\\python.exe benchmark/integration_worktrees/cook_antotate/benchmark/cook_antotate/metadata_audit/inventory.py',
            'libsbml_version':libsbml.getLibSBMLDottedVersion(),'output_path':str(derived),'sha256':sha(derived),
            'bytes':derived.stat().st_size,'source_species_ids_preserved':True,'explicit_species_declarations':len(declared_species),
            'implicit_reaction_species':len(implicit_species-declared_species),'declared_reaction_ids_preserved':True,
            'roundtrip_structural_signature_equal':True,'cv_annotations':0,'reference_files_opened_before_output':False,
            'scope':'Compilation and structural verification, not simulation or numerical trajectory validation',
            'redistribution':'Derived model remains ignored locally; source redistribution rights unverified'},
        'source_files':{k:{'path':str(p),'bytes':p.stat().st_size,'sha256':before[k],
            'tracked':bool(subprocess.check_output(['git','-C',str(ROOT),'ls-files','--',str(p)],text=True).strip()),
            'role':{'S001':'sole prediction source','S004':'primary reference only','S005':'secondary reference only'}[k]} for k,p in inputs.items()},
        'roadmap_source_equal_phase0_copy':sha(SOURCE/'cook_antotate_roadmap.md')=='1234d81be19f640ab740d660ad3ae77c7fe8fedafa68d03bd5bde109eb2d63f7',
        'performance_metrics':'not calculated; no predictions exist'}
    assert before == {k:sha(p) for k,p in inputs.items()}
    write_json('model_inventory.json',inventory)
    packages = {}
    for name in ['torch','transformers','safetensors','peft','accelerate','bitsandbytes','sentencepiece',
                 'rdflib','compress-pickle','openai','pydantic','chromadb','numpy','pandas','python-libsbml','antimony']:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    hub = ROOT/'benchmark/phase3/metabolm_grounded_comparison/_hf_cache/hub'
    snapshots = {'qwen_base':hub/'models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554',
        'metabollm_adapter':hub/'models--MetaboLLM--MetaboLLM-Qwen3-4B/snapshots/13deefb4762ac259b35bd61a5701c7abd50b02b0',
        'continued_epoch1':ROOT/'benchmark/phase3/metabolm_grounded_sft/_checkpoints/epoch_1'}
    write_json('selection_asset_inventory.json',{'packages_in_required_aaaim_environment':packages,
        'local_assets':{k:{'path':str(p),'exists':p.is_dir(),
            'file_sizes':{x.name:x.stat().st_size for x in p.iterdir() if x.is_file()} if p.is_dir() else {}}
            for k,p in snapshots.items()},
        'historical_scripts_outside_case_base':{str(p.relative_to(ROOT)):sha(p) for p in
            [ROOT/'benchmark/scripts/phase3c_metabolm_comparison.py',ROOT/'benchmark/scripts/phase3c_metabolm_sft.py',
             ROOT/'benchmark/scripts/phase3c_metabolm_model2507280001.py']},
        'approved_species_selector':None,'approved_reaction_selector':None,
        'inference_executed':False,'downloads_initiated':False,
        'weight_integrity':'File existence/sizes only; full selector weight checksums not verified',
        'historical_results_scope':'Read reports and pinned configs only; no cache inference or re-scoring'})
    print(json.dumps({k:inventory[k] for k in ['species_categories','species_eligibility','reaction_categories','reference_namespaces','reference_mapping_candidate_counts','eligible_chemicals_with_mapping_candidates']},indent=2))


if __name__ == '__main__':
    main()
