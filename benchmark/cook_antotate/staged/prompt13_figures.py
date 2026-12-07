"""Publication figures from aggregate cross-reference metrics only; Agg, no models."""
import json
import os

import prompt13_common as c
from audit_normalization import load_json
from runner import digest, file_sha, write_new


COLORS = {'A_unique_all': '#326a94', 'B_any_all': '#278374'}
LABELS = {'A_unique_all': 'A · Unique mapping (n=35)', 'B_any_all': 'B · Any mapping (n=50)'}


def main():
    c.setup()
    os.environ['MPLCONFIGDIR'] = str(c.PRIVATE / 'matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    data = load_json(c.HERE/'species_evaluation_results.json')
    c.FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 12,
        'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'svg.fonttype': 'none', 'svg.hashsalt': 'cook-antotate-prompt13', 'savefig.facecolor': 'white'})
    source = {'metric_interpretation': data['metric_interpretation'], 'evaluation_results_sha256': file_sha(c.HERE/'species_evaluation_results.json'),
              'all_species_funnel': data['all_species_funnel'], 'conditions': data['conditions']}
    (c.FIGURES/'aggregate_source.json').write_text(json.dumps(source, indent=2) + '\n', encoding='utf-8')
    saved = {}
    def save(fig, name, caption):
        fig.savefig(c.FIGURES/(name+'.png'), dpi=320, bbox_inches='tight', metadata={'Software': 'AAAIM Prompt 13'})
        fig.savefig(c.FIGURES/(name+'.svg'), bbox_inches='tight', metadata={'Date': None, 'Creator': 'AAAIM Prompt 13'})
        plt.close(fig)
        saved[name] = {'caption': caption, **{ext+'_sha256': file_sha(c.FIGURES/(name+'.'+ext)) for ext in ('png', 'svg')}}
    # Figure 1: stage availability, never identifier correctness.
    fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
    labels = ['Input species', 'Normalized output', 'Retrieved candidates', 'Provisional identity',
              'Identity supported', 'Qualifier assessed', 'Activated annotation']
    values = [r['numerator'] for r in data['all_species_funnel']]
    ax.barh(np.arange(7), values, color=['#a9b3bc', '#8299ac', '#5c87a8', '#46769a', '#418d86', '#2e8178', '#226c64'], height=.67)
    ax.set_yticks(np.arange(7), labels); ax.invert_yaxis(); ax.set_xlim(0, 127)
    ax.set_xlabel('Species with stage output (full model n=101)')
    ax.set_title('Species annotation coverage funnel', loc='left', weight='bold')
    for i, value in enumerate(values):
        ax.text(value+1.5, i, f'{value}/101 ({100*value/101:.1f}%)', va='center', fontsize=9)
    ax.xaxis.grid(True, alpha=.15); ax.set_axisbelow(True)
    save(fig, 'figure1_coverage_funnel', 'Stage availability across all 101 species. Output semantics differ by stage; coverage is not accuracy.')
    # Figure 2: nested reference populations, exact species-level hits.
    fig, ax = plt.subplots(figsize=(7.7, 4.7), layout='constrained')
    ks = [1, 3, 5, 10]
    for j, name in enumerate(COLORS):
        scores = data['conditions'][name]['retrieval']['recall']
        y = [scores[str(k)]['percent'] for k in ks]
        ax.plot(ks, y, marker='o' if j == 0 else 's', color=COLORS[name], linewidth=2, label=LABELS[name])
        for k, value in zip(ks, y):
            metric = scores[str(k)]
            ax.annotate(f"{metric['numerator']}/{metric['denominator']}", (k, value), xytext=(0, -18 if j == 0 else 10),
                        textcoords='offset points', ha='center', color=COLORS[name], fontsize=9)
    ax.set(xticks=ks, ylim=(0, 108), xlabel='Frozen retrieval depth k', ylabel='Cross-reference retrieval Recall@k (%)')
    ax.set_title('Species retrieval cross-reference recall', loc='left', weight='bold')
    ax.legend(loc='lower right', frameon=False); ax.grid(alpha=.15)
    fig.supxlabel('A and B overlap; they are not independent samples.', fontsize=9)
    save(fig, 'figure2_retrieval_recall', 'Full mapped-population cross-reference Recall@1/3/5/10; missing candidate lists remain misses. A n=35, B n=50.')
    # Figure 3: paired species, including and excluding bypasses.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout='constrained', sharey=True)
    categories = ['Both\nagree', 'Ranking\nonly', 'Rank-one\nonly', 'Neither\nagrees']
    keys = ['both_agree', 'provisional_only_agrees', 'rank_one_only_agrees', 'neither_agrees']
    for ax, name in zip(axes, COLORS):
        p = data['conditions'][name]
        for j, (key, label, color) in enumerate([('paired_with_bypasses', 'Including bypasses', COLORS[name]),
                                                ('paired_llm_only', 'LLM-ranked only', '#a4a8ab')]):
            series = p[key]; y = [series[k] for k in keys]
            bars = ax.bar(np.arange(4)+(j-.5)*.36, y, .34, color=color, label=f"{label} (n={series['paired_species']})")
            ax.bar_label(bars, padding=3, fontsize=9)
        maximum = max(data['conditions'][cond][series][key] for cond in COLORS
                      for series in ('paired_with_bypasses', 'paired_llm_only') for key in keys)
        ax.set_xticks(np.arange(4), categories); ax.set_title(LABELS[name], loc='left'); ax.set_ylim(0, maximum*1.2+1)
        ax.legend(fontsize=8, frameon=False, loc='upper right'); ax.yaxis.grid(alpha=.15); ax.set_axisbelow(True)
    axes[0].set_ylabel('Paired species count')
    fig.suptitle('Selection-stage contribution under the cross-reference proxy', weight='bold')
    fig.supxlabel('Ranking-only = proxy improvement; rank-one-only = proxy regression. No biological accuracy claim.', fontsize=9)
    save(fig, 'figure3_selection_contribution', 'Paired outcomes on identical candidate-bearing reference species. The LLM-only subset excludes deterministic bypasses; conditions overlap.')
    # Figure 4: among outputs and across population use different denominators.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
    stages = [('ranking', 'Provisional'), ('identity_support', 'Supported'), ('final', 'Activated')]
    for ax, metric, title in zip(axes, ('agreement_among_outputs', 'full_population_recovery'),
                                 ('Agreement among evaluated outputs', 'Recovery across mapped population')):
        for j, name in enumerate(COLORS):
            p = data['conditions'][name]
            m = [(p[k]['after'] if k == 'identity_support' else p[k])[metric] for k, _ in stages]
            ax.plot(range(3), [r['percent'] for r in m], marker='o' if j == 0 else 's', color=COLORS[name], label=LABELS[name])
            for x, value in enumerate(m):
                ax.annotate(f"{value['numerator']}/{value['denominator']}", (x, value['percent']), xytext=(0, -18 if j == 0 else 10),
                            textcoords='offset points', ha='center', color=COLORS[name], fontsize=9)
        ax.set_xticks(range(3), [label for _, label in stages]); ax.set_ylim(0, 108); ax.set_title(title, loc='left', fontsize=11)
        ax.grid(alpha=.15); ax.legend(loc='lower right', fontsize=8, frameon=False)
    axes[0].set_ylabel('Cross-reference agreement (%)'); axes[1].set_ylabel('Cross-reference recovery (%)')
    fig.suptitle('Final annotation agreement and reference recovery', weight='bold')
    save(fig, 'figure4_final_agreement', 'Precision-like agreement among evaluated stage outputs is distinct from recall-like recovery across the full mapped population. Neither is adjudicated biological accuracy.')
    # Figure 5: mutually exclusive observable stages, not asserted causes.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout='constrained', sharex=True)
    order = ['no_supported_retrieval_route', 'primary_route_taxonomy_blocked', 'retrieval_returned_no_candidates',
             'mapped_identity_absent_from_top10', 'mapped_identity_retrieved_not_selected',
             'mapping_agreeing_identity_removed_by_support', 'qualifier_or_handoff_exclusion', 'other_or_unresolved']
    names = ['No supported\nretrieval route', 'Primary route\ntaxonomy blocked', 'No retrieval\ncandidates', 'Mapped identity absent\nfrom top ten',
             'Mapped identity retrieved\nbut not selected', 'Agreeing identity\nremoved by support', 'Qualifier /\nhandoff exclusion', 'Other / unresolved']
    present = [i for i, key in enumerate(order) if any(data['conditions'][name]['failure_attribution']['categories'].get(key, 0) for name in COLORS)]
    for ax, condition_name in zip(axes, COLORS):
        result = data['conditions'][condition_name]['failure_attribution']
        values = [result['categories'].get(order[i], 0) for i in present]
        bars = ax.barh(range(len(present)), values, color=COLORS[condition_name], height=.65)
        ax.set_yticks(range(len(present)), [names[i] for i in present], fontsize=9); ax.invert_yaxis()
        ax.bar_label(bars, padding=3, fontsize=9); ax.set_xlabel('Species count')
        ax.set_title(f"{LABELS[condition_name]}\nWithout final agreement: n={result['denominator']}", loc='left', fontsize=10)
        ax.set_xlim(0, max(1, max(values, default=0))+2); ax.xaxis.grid(alpha=.15); ax.set_axisbelow(True)
    fig.suptitle('Preliminary observable failure-stage attribution', weight='bold')
    fig.supxlabel('Cross-reference disagreements are not verified biological errors. Categories describe stages, not proven causes.', fontsize=9)
    save(fig, 'figure5_failure_attribution', 'Exclusive earliest observable stages among mapped species without an agreeing final annotation. Normalization diagnostics remain overlapping possible contributors.')
    (c.EVIDENCE/'figures.json').write_text(json.dumps({'source_data_sha256': file_sha(c.FIGURES/'aggregate_source.json'),
        'figure_code_sha256': file_sha(__file__), 'matplotlib': matplotlib.__version__, 'figures': saved}, indent=2)+'\n', encoding='utf-8')
    c.preservation()
    print(json.dumps({'figures': list(saved), 'formats': ['PNG 320 dpi', 'SVG editable text']}))


if __name__ == '__main__':
    main()
