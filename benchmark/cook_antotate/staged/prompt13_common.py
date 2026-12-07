"""Evaluation-only boundaries and byte preservation; no prediction payload reads."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

from audit_normalization import check, load_json
from runner import HERE, REPO, CASE, digest, file_sha, write_new

START = '14ee766635754740fe8fc7a555922848a138f8a3'
PRIVATE = HERE / '_prompt13_private'
EVIDENCE = HERE / 'prompt13_evidence'
FIGURES = HERE / 'prompt13_figures'
AUDIT = CASE / 'metadata_audit'
MAPPING = REPO / 'data/kegg/chebi_to_kegg_map.lzma'
MAPPING_SHA = '5fad31bca2b45cdb6017836ac8c313d35f3d83e36db177a7b0b2b9ad2cb4528f'


def setup():
    check(Path(sys.executable).resolve() == (REPO.parents[2] / 'aaaim/Scripts/python.exe').resolve(), 'Use existing primary aaaim')
    sys.path.insert(0, str(REPO))


def protected():
    """Hash prior files without deserializing any predictions or candidate IDs."""
    allowed = {CASE / '.gitignore', CASE / 'roadmap.md', HERE / '.gitattributes',
               HERE / 'species_evaluation_report.md', HERE / 'species_evaluation_results.json'}
    result = {}
    for p in CASE.rglob('*'):
        if (not p.is_file() or p in allowed or any(x in p.parts for x in ('__pycache__', '.pytest_cache'))
                or p.is_relative_to(PRIVATE) or p.is_relative_to(EVIDENCE) or p.is_relative_to(FIGURES)
                or p.parent == HERE and (p.name.startswith('prompt13') or p.name == 'test_prompt13.py')):
            continue
        result[str(p)] = file_sha(p)
    inventory = load_json(AUDIT / 'model_inventory.json')  # source metadata, not predictions
    for spec in inventory['source_files'].values():
        result[spec['path']] = file_sha(spec['path'])
    result[str(MAPPING)] = file_sha(MAPPING)
    return result


def preservation():
    check(protected() == load_json(PRIVATE / 'protected-before.json'), 'Earlier artifact/resource changed during evaluation')


@contextmanager
def evaluation_only():
    setup()
    from local_qwen import QwenSession, offline
    from core import llm_interface, annotation_workflow, identity_support, qualifier_workflow
    from core.reaction import retrieval, grounded, species_evidence
    import transformers
    import libsbml
    def forbidden(*args, **kwargs):
        raise PermissionError('Prompt 13 prohibits inference, retrieval, prediction changes and model export')
    with offline(), ExitStack() as stack:
        for module, names in (
            (QwenSession, ('prepare', 'load', 'generate', 'species', 'reaction')),
            (transformers.GenerationMixin, ('generate',)),
            (transformers.AutoModel, ('from_pretrained',)),
            (transformers.AutoModelForCausalLM, ('from_pretrained',)),
            (llm_interface, ('query_llm', 'query_llm_message')),
            (annotation_workflow, ('annotate_model', 'annotate_single_model', '_generate_recommendation_table', 'rank_species_annotations_with_llm')),
            (identity_support, ('assess_species_identity_support',)),
            (qualifier_workflow, ('predict_species_qualifiers',)),
            (retrieval, ('load_encoder', 'load_retriever')),
            (retrieval.ReactionRetriever, ('__init__', 'encode', 'retrieve')),
            (retrieval.BM25, ('rank',)),
            (grounded, ('execute_payload', 'annotate_grounded', 'build_queries')),
            (species_evidence, ('build_queries',)),
            (libsbml, ('writeSBMLToFile',))):
            for name in names:
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, forbidden))
        yield


def evaluation_seal(kind, payload):
    body = {'schema': 'cook-crossreference-evaluation-v1', 'kind': kind, 'evaluation_only': True, 'payload': payload}
    return body | {'sha256': digest(body)}


def read_evaluation(path, kind, proof_path):
    artifact, proof = load_json(path), load_json(proof_path)
    check(artifact['evaluation_only'] is True and artifact['kind'] == kind
          and digest({k: v for k, v in artifact.items() if k != 'sha256'}) == artifact['sha256'] == proof['canonical_seal']
          and file_sha(path) == proof['serialized_sha256'], 'Evaluation artifact seal/serialized checksum mismatch')
    return artifact
