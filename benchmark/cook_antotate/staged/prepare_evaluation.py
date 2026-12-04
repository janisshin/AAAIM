"""Build evaluation-only crossreferences from the pinned local mapping snapshot.

Does not read prediction models, generate candidates or accept equivalences.
"""
import argparse
import json
import lzma
import pickle
from pathlib import Path
import re
from runner import file_sha, write_new

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PINNED='5fad31bca2b45cdb6017836ac8c313d35f3d83e36db177a7b0b2b9ad2cb4528f'


def namespaced_mapping(raw):
    result={}
    for key,values in raw.items():
        key='CHEBI:'+str(key).removeprefix('CHEBI:')
        if not re.fullmatch(r'CHEBI:\d+',key):
            raise ValueError('Unexpected ChEBI mapping key')
        values=[values] if isinstance(values,str) else values
        result[key]=sorted({'kegg.compound:'+value for value in values if re.fullmatch(r'C\d{5}',value)})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapping',default=str(REPO/'data/kegg/chebi_to_kegg_map.lzma'))
    parser.add_argument('--outdir',required=True)
    args=parser.parse_args()
    out=Path(args.outdir).resolve()
    if not out.is_relative_to((HERE/'_runs').resolve()):
        raise SystemExit('Use an ignored staged/_runs/ evaluation directory')
    if file_sha(args.mapping)!=PINNED:
        raise SystemExit('Mapping snapshot checksum mismatch')
    with lzma.open(args.mapping,'rb') as stream:
        mapping=namespaced_mapping(pickle.load(stream))  # only digest-verified trusted repository bytes
    write_new(out/'crossreferences.json',mapping)
    write_new(out/'adjudication.pending.json',{'accepted_entities':[],'pair_decisions':{}})
    write_new(out/'mapping_provenance.json',{'evaluation_only':True,'source_sha256':PINNED,
        'accepted_equivalences':0,'original_identifiers_preserved':True,
        'note':'Crossreferences are evidence; do not feed these files into prediction stages'})


if __name__=='__main__':
    main()
