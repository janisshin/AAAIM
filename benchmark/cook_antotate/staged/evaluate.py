"""Evaluation-only namespace comparison. Never imported by prediction stages."""
import argparse
import csv
import json
from pathlib import Path
from runner import digest, file_sha, write_new


def compare(prediction, published, mapping, decision=None):
    """A published link/crossreference is evidence, not automatic equivalence."""
    if not published:
        return 'missing_published_reference'
    if not prediction:
        return 'no_prediction'
    if decision == 'nonmatching':
        return 'confirmed_nonmatching'
    if prediction == published:
        return 'direct_reference_match'
    namespace = published.rsplit(':',1)[0]
    values = sorted({value for value in mapping.get(prediction, []) if value.rsplit(':',1)[0]==namespace})
    if not values:
        return 'missing_crossreference'
    if published in values and decision == 'equivalent':
        return 'crossreference_supported_match'
    if len(values)>1:
        return 'ambiguous_crossreferences'
    return 'requires_biological_review'


def evaluate(frozen, published_rows, mapping, adjudication):
    if frozen.get('kind') != 'species_frozen' or digest({k:v for k,v in frozen.items() if k!='sha256'}) != frozen.get('sha256'):
        raise ValueError('Use an intact frozen species retrieval artifact')
    if set(adjudication) != {'accepted_entities','pair_decisions'}:
        raise ValueError('Explicit evaluation adjudication required, possibly empty')
    refs = {}
    for row in published_rows:
        refs.setdefault(row['entity_id'],[]).append(row['namespace']+':'+row['original_identifier'])
    comparisons, scored = [], {}
    accepted = set(adjudication['accepted_entities'])
    if accepted-set(refs):
        raise ValueError('Accepted positive lacks published reference')
    for row in frozen['payload']['rows']:
        sid,pred = row['id'],row.get('annotation','')
        options = refs.get(sid,[]) or ['']
        for original in options:
            decision = adjudication['pair_decisions'].get(sid+'|'+pred+'|'+original)
            status = compare(pred,original,mapping,decision)
            comparisons.append({'id':sid,'prediction_original':pred,'published_original':original,
                'status':status,'decision':decision,'candidate_rank':row.get('candidate_rank'),
                'identity_rank':row.get('retrieval_identity_rank',row.get('identity_rank'))})
            if sid in accepted and (status=='direct_reference_match' or status=='crossreference_supported_match'):
                rank = row.get('retrieval_identity_rank') or row.get('identity_rank') or row.get('candidate_rank')
                if rank:
                    scored[sid] = min(int(rank),scored.get(sid,10**9))
    depth = frozen['payload']['config']['top_k']
    metrics = {str(k):{'n':len(accepted),'recall':sum(scored.get(sid,10**9)<=k for sid in accepted)/len(accepted)
                        if accepted and depth>=k else None,
                       'status':'available' if accepted and depth>=k else 'no_accepted_positives_or_insufficient_depth'}
               for k in [1,3,5,10]}
    return {'comparisons':comparisons,'recall_at_k':metrics,'frozen_candidates_sha256':frozen['sha256'],
            'adjudication_sha256':digest(adjudication),'selection_and_end_to_end_metrics':'pending',
            'prediction_identifiers_modified':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen',required=True)
    parser.add_argument('--published',required=True)
    parser.add_argument('--crossreferences',required=True,help='Evaluation-only JSON prediction ID -> namespaced reference IDs')
    parser.add_argument('--adjudication',required=True)
    parser.add_argument('--out',required=True)
    args = parser.parse_args()
    if not Path(args.out).resolve().is_relative_to((Path(__file__).resolve().parent/'_runs').resolve()):
        raise SystemExit('Evaluation output must stay in ignored staged/_runs/')
    read = lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
    with Path(args.published).open(encoding='utf-8-sig',newline='') as stream:
        published = list(csv.DictReader(stream))
    result = evaluate(read(args.frozen),published,read(args.crossreferences),read(args.adjudication))
    result['sources'] = {key:{'path':getattr(args,key),'sha256':file_sha(getattr(args,key))}
                        for key in ['published','crossreferences','adjudication']}
    write_new(args.out,result)


if __name__=='__main__':
    main()
