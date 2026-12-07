"""Standalone aggregate-only plotting. Run with the repository aaAIM interpreter.

No requests, evidence, references, or inference dependencies are read.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
PALETTE=['#000000','#E69F00','#56B4E9','#009E73','#F0E442','#0072B2','#D55E00','#CC79A7']
COLORS=dict(zip(['R'+str(i) for i in range(1,9)],PALETTE))
COLORS.update(qwen_json='#0072B2',metabolm_json='#D55E00',metabolm_mcqa='#009E73')
LABELS={'R8':'R8 top-1','qwen_json':'Qwen JSON','metabolm_json':'MetaboLLM JSON','metabolm_mcqa':'MetaboLLM MCQA'}
POPS=['validation','heldout'];TITLES={'validation':'Validation · N=969 · 12 clusters','heldout':'Held-out · N=1,350 · 21 clusters'}
CONFIGS=['qwen_json','metabolm_json','metabolm_mcqa']
STATES=['valid_correct_selection','valid_incorrect_selection','valid_abstention','technical_failure']
STATECOLORS=['#009E73','#E69F00','#56B4E9','#CC79A7']
INVENTORY=[];CAPTIONS={};PLOT_DATA={}

def save(fig,stem,caption,rows):
    fig.savefig(OUT/(stem+'.pdf'),bbox_inches='tight',metadata={'Title':stem,'Creator':'AAAIM aggregate figure script'})
    fig.savefig(OUT/(stem+'.svg'),bbox_inches='tight',metadata={'Title':stem})
    fig.savefig(OUT/(stem+'.png'),bbox_inches='tight',dpi=300)
    plt.close(fig);CAPTIONS[stem]=caption;PLOT_DATA[stem]=rows
    INVENTORY.append({'figure':stem,'pdf':'figures/'+stem+'.pdf','svg':'figures/'+stem+'.svg','png':'figures/'+stem+'.png'})

def find(rows,**fields):return next(x for x in rows if all(x.get(k)==v for k,v in fields.items()))
def sm(pop,method,metric='exact_match_accuracy',analysis='strict'):
    return find(D['selection'],population=pop,method=method,metric=metric,analysis=analysis)
def ci_vertical(ax,x,r,color='black',scale=100):
    ax.vlines(x,r['ci_low']*scale,r['ci_high']*scale,color=color,lw=1.2,zorder=4)
    ax.hlines([r['ci_low']*scale,r['ci_high']*scale],x-.045,x+.045,color=color,lw=1.2,zorder=4)
def finish(ax,ylabel=None):
    ax.spines[['top','right']].set_visible(False)
    if ylabel:ax.set_ylabel(ylabel)
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)

def main():
    used=[];fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    markers=['o','s','^','D','v','P','X','*']
    for ax,pop in zip(axs,POPS):
        for i,m in enumerate(['R'+str(i) for i in range(1,9)]):
            rows=[find(D['retrieval'],population=pop,method=m,metric='recall_at_'+str(k)) for k in [1,3,5,10]];used+=rows
            ax.plot([1,3,5,10],[r['value']*100 for r in rows],color=COLORS[m],marker=markers[i],label=m+' '+D['names'][m],lw=1.5,ms=5)
        ax.set(title=TITLES[pop],xlabel='Candidate depth K',xticks=[1,3,5,10],ylim=(0,103));finish(ax,'Recall (%)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncols=4,fontsize=8)
    save(fig,'figure_01_retrieval','Exact-reference Recall@K for all eight frozen configurations. Validation and held-out populations remain separate; every eligible reaction remains in the denominator. Any semicolon-separated accepted reference counts as a hit. Curves are descriptive; pointwise cluster intervals appear in Table 3. R8 was fixed for selection before held-out analysis.',used)
    pairs=['R4 minus R3','R5 minus R1','R5 minus R4','R6 minus R1','R7 minus R4','R8 minus R5','R8 minus R6','R8 minus R7']
    fig,axs=plt.subplots(1,2,figsize=(12,5.5),sharey=True,layout='constrained');used=[]
    for ax,pop in zip(axs,POPS):
        for j,pair in enumerate(pairs):
            r=find(D['paired_effects'],population=pop,comparison=pair,metric='recall_at_10');used.append(r)
            ax.hlines(j,100*r['ci_low'],100*r['ci_high'],color='#0072B2',lw=2);ax.plot(100*r['delta'],j,'o',color='#0072B2')
            ax.text(1.03,j,f"{100*r['delta']:+.2f} [{100*r['ci_low']:+.2f}, {100*r['ci_high']:+.2f}]",transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=8)
        ax.axvline(0,color='gray',lw=.8);ax.set(title=TITLES[pop],yticks=range(8),yticklabels=pairs,xlabel='Difference in Recall@10 (percentage points)',xlim=(-30,85),xticks=[-20,0,20,40,60,80]);finish(ax)
    axs[0].set_ylim(7.6,-.6)
    save(fig,'figure_02_retrieval_ablations','Paired differences in Recall@10 with pointwise 95% cluster-bootstrap percentile intervals (10,000 replicates, seed 20260902). Positive favors the first method. Text gives point [lower, upper] in percentage points. R4−R3 is the matched encoder comparison; enrichment-era comparisons can include execution changes and are configuration comparisons. R8−R6/R7 uses the corresponding fixed component rankings. Intervals are not simultaneous and no hypothesis tests were performed.',used)
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained');used=[];methods=['R8']+CONFIGS
    for ax,pop in zip(axs,POPS):
        ceiling=find(D['retrieval'],population=pop,method='R8',metric='recall_at_10');used.append(ceiling)
        for j,m in enumerate(methods):
            r=sm(pop,m);used.append(r);ax.bar(j,r['value']*100,color=COLORS[m],width=.65);ci_vertical(ax,j,r)
            ax.text(j,r['value']*100+1.2,f"{int(r['numerator'])}/{r['denominator']}\n{r['value']*100:.2f}%",ha='center',fontsize=8)
        ax.axhline(ceiling['value']*100,color='black',ls='--',lw=1,label=f"R8 reference ceiling {ceiling['reference_present']}/{ceiling['denominator']}")
        ax.set(title=TITLES[pop],xticks=range(4),xticklabels=['R8 top-1','Qwen\nJSON','MetaboLLM\nJSON','MetaboLLM\nMCQA'],ylim=(0,112));finish(ax,'Strict end-to-end accuracy (%)');ax.legend(loc='upper left',fontsize=8)
    save(fig,'figure_03_strict_accuracy','Strict end-to-end accuracy on every reaction, with counts and 95% pointwise cluster-bootstrap intervals. The dashed line is the frozen R8 top-ten exact-reference ceiling, not a general ceiling on biological annotation. Invalid responses are failures, not abstentions. Retrieval top-1 has no LLM output-compliance classification.',used)
    fig,axs=plt.subplots(1,2,figsize=(11,5),layout='constrained');used=[]
    for ax,pop in zip(axs,POPS):
        for j,m in enumerate(CONFIGS):
            x=sm(pop,m,'coverage');y=sm(pop,m,'precision');used += [x,y]
            ax.hlines(y['value']*100,x['ci_low']*100,x['ci_high']*100,color=COLORS[m],alpha=.65);ax.vlines(x['value']*100,y['ci_low']*100,y['ci_high']*100,color=COLORS[m],alpha=.65)
            ax.scatter(x['value']*100,y['value']*100,color=COLORS[m],s=55,marker=['o','s','^'][j],label=LABELS[m])
            ax.annotate(f"{x['value']*100:.1f}% coverage\n{y['value']*100:.1f}% precision",(x['value']*100,y['value']*100),xytext=(-90,-35 if j==0 else 15) if j!=1 else (12,0),textcoords='offset points',fontsize=8)
        ax.set(title=TITLES[pop],xlim=(0,105),ylim=(0,105),xlabel='Valid non-abstaining answers / N (%)');finish(ax,'Correct / valid non-abstaining answers (%)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncols=3)
    save(fig,'figure_04_precision_coverage','Strict precision and coverage; both axes begin at zero. Horizontal and vertical segments show pointwise 95% cluster-bootstrap intervals. MetaboLLM JSON precision is conditional on very few contract-valid answers and must be read together with its low coverage. These are operational configurations, not isolated training-stage effects.',used)
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');used=[]
    for col,pop in enumerate(POPS):
        ax=axs[0,col]
        for j,m in enumerate(CONFIGS[:2]):
            for offset,analysis,hatch in [(-.18,'strict',None),(.18,'relaxed','///')]:
                r=sm(pop,m,analysis=analysis);used.append(r);ax.bar(j+offset,r['value']*100,width=.33,color=COLORS[m],hatch=hatch,edgecolor='black',linewidth=.4);ax.text(j+offset,r['value']*100+1,f"{int(r['numerator'])}/{r['denominator']}",ha='center',fontsize=8)
        ax.set(title=TITLES[pop],xticks=[0,1],xticklabels=['Qwen JSON','MetaboLLM JSON'],ylim=(0,108));finish(ax,'Accuracy (%)')
        ax.legend(handles=[Patch(facecolor='white',edgecolor='black',label='Strict primary'),Patch(facecolor='white',edgecolor='black',hatch='///',label='Relaxed supplementary')],fontsize=8)
        ax=axs[1,col]
        for j,m in enumerate(CONFIGS):
            bottom=0
            for stage,color in zip(['valid','generation','parsing','schema','semantic'],['#009E73','#000000','#E69F00','#CC79A7','#0072B2']):
                r=sm(pop,m,'technical_failure_rate') if stage=='valid' else find(D['failure_stages'],population=pop,method=m,analysis='strict',stage=stage)
                v=(1-r['value'])*100 if stage=='valid' else 100*r['count']/r['denominator'];used.append(r);ax.bar(j,v,bottom=bottom,color=color,label=stage if j==0 else None);bottom+=v
            f=sm(pop,m,'technical_failure_rate');ax.text(j,102,f"F={int(f['numerator'])}/{f['denominator']}",ha='center',fontsize=8)
        ax.set(xticks=range(3),xticklabels=['Qwen JSON','MetaboLLM JSON','MetaboLLM MCQA'],ylim=(0,110));finish(ax,'Mutually exclusive primary stages (% of N)')
        ax.legend(ncols=3,fontsize=7,loc='lower center')
    save(fig,'figure_05_output_reliability','Top: strict primary and frozen relaxed supplementary JSON accuracy. Relaxed processing reuses the same responses and is not production performance. Bottom: strict valid-response and primary failure-stage proportions over all reactions. Stages are exclusive; detailed schema/semantic diagnostics can overlap (Supplement S3). MCQA uses its letter contract; JSON schema compliance is not applicable to MCQA.',used)
    paired_matrices('figure_06_paired_outcomes','strict',CONFIGS)
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained');used=[]
    for row,pop in enumerate(POPS):
        for col,m in enumerate(CONFIGS):
            ax=axs[row,col];bottom=np.zeros(3)
            for state,color in zip(STATES,STATECOLORS):
                rr=[find(D['opportunity_outcomes'],population=pop,method=m,analysis='strict',opportunity=o,outcome=state) for o in ['rank1','ranks2to10','absent']];used+=rr
                vals=np.array([100*r['count']/r['denominator'] for r in rr]);ax.bar(range(3),vals,bottom=bottom,color=color,label=state.replace('valid_','').replace('_selection','').replace('technical_',''))
                for j,(r,v) in enumerate(zip(rr,vals)):
                    if r['count'] and v>=6:ax.text(j,bottom[j]+v/2,str(r['count']),ha='center',va='center',fontsize=8)
                bottom+=vals
            den=[find(D['opportunity_outcomes'],population=pop,method=m,analysis='strict',opportunity=o,outcome=STATES[0])['denominator'] for o in ['rank1','ranks2to10','absent']]
            ax.set(title=LABELS[m]+' · '+pop,xticks=range(3),xticklabels=[f'Rank 1\nn={den[0]}',f'Ranks 2–10\nn={den[1]}',f'Absent\nn={den[2]}'],ylim=(0,103));finish(ax,'Outcomes within opportunity bin (%)')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=4)
    save(fig,'figure_07_opportunity_outcomes','Strict selector outcomes within three mutually exclusive R8 opportunity bins. Each bar denominator is printed below it; interior labels give counts for segments at least 6% wide, with all counts in Table S3. Reference-absent cases cannot be exact-reference successes under candidate-constrained selection, but missing reference is not proof all candidates are biologically invalid. Failure can occur within any bin and is not added again to reference absence.',used)
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained');used=[]
    for j,pop in enumerate(POPS):
        ax=axs[0,j]
        for m in CONFIGS:
            r=find(D['runtime'],population=pop,method=m);a=sm(pop,m);used += [r,a];ax.scatter(r['generation_seconds']/3600,a['value']*100,s=65,color=COLORS[m],label=LABELS[m]);ax.annotate(f"{LABELS[m]}\n{r['output_tokens']:,} output tokens",(r['generation_seconds']/3600,a['value']*100),xytext=(12,-32) if m=='metabolm_mcqa' else (-110,12 if m=='metabolm_json' else -32),textcoords='offset points',fontsize=8)
        ax.set(xscale='log',xlim=(.35,22),ylim=(0,105),title=TITLES[pop],xlabel='Sum of measured generation durations (hours, log scale)');finish(ax,'Strict accuracy (%)')
        ax=axs[1,j]
        for i,m in enumerate(CONFIGS):
            r=find(D['runtime'],population=pop,method=m)
            ax.bar(i-.18,r['annotations_per_hour'],width=.34,color=COLORS[m],label='Processed/hour' if i==0 else None);ax.bar(i+.18,r['strict_correct_per_hour'],width=.34,color=COLORS[m],hatch='///',edgecolor='black',linewidth=.4,label='Strict correct/hour' if i==0 else None)
        ax.set(xticks=range(3),xticklabels=['Qwen JSON','MetaboLLM JSON','MetaboLLM MCQA'],ylim=(0,None));finish(ax,'Annotations per elapsed run hour');ax.legend(fontsize=8)
    save(fig,'figure_08_efficiency','Measured runtime versus strict accuracy and elapsed-run throughput. Top uses summed per-request generation duration; bottom uses first-to-last-event elapsed time and includes every request, including failures. Model loading is excluded from both scopes. JSON allowance is 2,048 tokens versus 16 for MCQA, with different prompts and response lengths; speed is a complete-configuration comparison. Token labels are actual output totals. No GPT measurements are available.',used)
    supplements()
    OUT.joinpath('captions.md').write_text('\n\n'.join('## '+k+'\n\n'+v for k,v in CAPTIONS.items())+'\n',encoding='utf-8')
    OUT.joinpath('inventory.json').write_text(json.dumps(INVENTORY,indent=2)+'\n')
    OUT.joinpath('plotted_data.json').write_text(json.dumps({'aggregate_sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),'figures':PLOT_DATA},indent=2,allow_nan=False)+'\n')
    print(f'Exported {len(INVENTORY)} figures in PDF, SVG and 300 dpi PNG.')

def paired_matrices(stem,analysis,configs):
    fig,axs=plt.subplots(2,len(configs),figsize=(4.6*len(configs),6.5),layout='constrained',squeeze=False);used=[]
    for row,pop in enumerate(POPS):
        for col,m in enumerate(configs):
            r=find(D['paired_outcomes'],population=pop,method=m,analysis=analysis);used.append(r)
            counts=np.array([[r['preserved'],r['overturned_incorrect'],r['lost_abstention'],r['lost_failure']],[r['corrected'],r['incorrect_retained'],r['incorrect_to_abstention'],r['incorrect_to_failure']]])
            den=np.array([r['baseline_correct'],r['baseline_incorrect']]);rates=counts/den[:,None]
            ax=axs[row,col];ax.imshow(rates,cmap='Blues',vmin=0,vmax=1,aspect='auto')
            for i in range(2):
                for j in range(4):ax.text(j,i,f'{counts[i,j]}/{den[i]}\n{rates[i,j]*100:.1f}%',ha='center',va='center',fontsize=8,color='white' if rates[i,j]>.55 else 'black')
            ax.set(title=LABELS[m]+' · '+pop,xticks=range(4),xticklabels=['Correct','Incorrect','Abstain','Failure'],yticks=range(2),yticklabels=['Top-1\ncorrect','Top-1\nincorrect']);ax.tick_params(axis='both',length=0)
    save(fig,stem,'Paired '+analysis+' selector outcomes against frozen R8 top-1. Cells show count / retrieval-row denominator and row percentage; color is row-normalized from 0% to 100%. Corrected retrieval errors are the bottom-left cell. Net gain subtracts all losses from previously correct retrieval, including abstention and failure. Relaxed panels, when shown, are supplementary.',used)

def supplements():
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained');used=[]
    for row,pop in enumerate(POPS):
        for col,group in enumerate(['cluster_id','model_id']):
            ax=axs[row,col];bottom=np.zeros(3)
            rr=[find(D['heterogeneity_summary'],population=pop,method=m,group_type=group) for m in CONFIGS];used+=rr
            for field,color,label in [('improving_groups','#009E73','Improving'),('unchanged_groups','#C8C8C8','Unchanged'),('worsening_groups','#D55E00','Worsening')]:
                vals=np.array([x[field] for x in rr]);ax.bar(range(3),vals,bottom=bottom,color=color,label=label)
                for j,v in enumerate(vals):
                    if v:ax.text(j,bottom[j]+v/2,str(v),ha='center',va='center',fontsize=9)
                bottom+=vals
            ax.set(title=pop+' · '+group.replace('_id','')+f" groups (n={rr[0]['groups']})",xticks=range(3),xticklabels=['Qwen JSON','MetaboLLM JSON','MetaboLLM MCQA'],ylim=(0,rr[0]['groups']*1.08));finish(ax,'Number of groups')
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=3)
    save(fig,'supplement_S1_heterogeneity','Aggregate counts of original clusters and models with higher, equal or lower strict accuracy than frozen R8 top-1. Counts come directly from the unchanged descriptive summaries in Table S2. Individual group points, identifiers, sizes and correctness records are withheld from publication. Reaction-weighted estimates, macro summaries, concentration statistics and scientific interpretations are unchanged. These descriptive group counts are not independent tests.',used)
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained');used=[]
    for ax,pop in zip(axs,POPS):
        for j,m in enumerate(CONFIGS):
            for off,metric,hatch in [(-.18,'reference_present_abstention',None),(.18,'reference_absent_abstention','///')]:
                r=sm(pop,m,metric);used.append(r);ax.bar(j+off,100*r['value'],width=.34,color=COLORS[m],hatch=hatch,edgecolor='black',linewidth=.4);ci_vertical(ax,j+off,r);ax.text(j+off,100*r['ci_high']+1,f"{int(r['numerator'])}/{r['denominator']}",ha='center',fontsize=8)
        ax.set(title=TITLES[pop],xticks=range(3),xticklabels=['Qwen JSON','MetaboLLM JSON','MetaboLLM MCQA'],ylim=(0,105));finish(ax,'Valid abstention / reference subgroup (%)')
        ax.legend(handles=[Patch(facecolor='white',edgecolor='black',label='Reference present'),Patch(facecolor='white',edgecolor='black',hatch='///',label='Reference absent')],fontsize=8)
    save(fig,'supplement_S2_abstention','Strict valid abstention rates, with explicit subgroup numerators/denominators and cluster-bootstrap intervals. Reference absence is an exact-label property, not a judgment of biological invalidity. Malformed responses are failures. Zero-denominator bootstrap replicates are excluded from conditional percentile estimation and counted in Table 6.',used)
    diag=D['failure_diagnostics'];labels=sorted(set(x['stage']+': '+x['field']+' / '+x['reason'] for x in diag));fig,axs=plt.subplots(1,2,figsize=(14,max(5,.35*len(labels))),sharey=True,layout='constrained');used=[]
    for ax,pop in zip(axs,POPS):
        for j,m in enumerate(CONFIGS[:2]):
            rr=[x for x in diag if x['population']==pop and x['method']==m];used+=rr; vals=[sum(x['occurrences'] for x in rr if x['stage']+': '+x['field']+' / '+x['reason']==label) for label in labels]
            ax.barh(np.arange(len(labels))+(j-.5)*.35,vals,height=.32,color=COLORS[m],label=LABELS[m])
        ax.set(title=pop,yticks=range(len(labels)),yticklabels=labels,xlim=(0,None),xlabel='Diagnostic occurrences (can overlap within response)');ax.legend(fontsize=8);finish(ax)
    save(fig,'supplement_S3_failure_diagnostics','Post-inference diagnostics of frozen strict failures. Schema loc/type categories come from the unchanged production schema applied to saved responses; semantic categories come from saved validator results. Multiple errors can occur in one response, so totals are not exclusive failure counts. No new scoring or recovery rule is applied.',used)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');used=[]
    for ax,pop in zip(axs,POPS):
        for j,metric in enumerate(['exact_single_letter','optional_period_compliant','punctuation_normalized']):
            r=find(D['mcqa_compliance'],population=pop,measure=metric);used.append(r);ax.bar(j,100*r['value'],color=['#0072B2','#009E73','#E69F00'][j]);ax.text(j,100*r['value']+2,f"{r['numerator']}/{r['denominator']}",ha='center',fontsize=9)
        ax.set(title=TITLES[pop],xticks=range(3),xticklabels=['Exact letter','Approved letter\n(optional period)','Period normalized'],ylim=(0,112));finish(ax,'Responses / N (%)')
    save(fig,'supplement_S4_mcqa_compliance','MetaboLLM MCQA parser compliance under its frozen A–K contract. An optional period is explicitly allowed; period normalization is a subset of approved responses, not a separate exclusive class. Exact-letter counts are therefore much lower than approved-format counts. JSON-specific schema compliance is not applicable.',used)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True,layout='constrained');used=[]
    metrics=['recall_at_1','recall_at_3','recall_at_5','recall_at_10','mrr_at_10']
    for ax,pop in zip(axs,POPS):
        for j,metric in enumerate(metrics):
            r=find(D['paired_effects'],population=pop,comparison='R8 minus R6',metric=metric);used.append(r);ax.hlines(j,100*r['ci_low'],100*r['ci_high'],color='#0072B2',lw=2);ax.plot(100*r['delta'],j,'o',color='#0072B2');ax.text(4.8,j,f"{100*r['delta']:+.2f}",ha='right',va='center',fontsize=8)
        ax.axvline(0,color='black',lw=.7);ax.set(title=TITLES[pop],yticks=range(5),yticklabels=['Recall@1','Recall@3','Recall@5','Recall@10','MRR@10'],xlim=(-15,5),xlabel='R8 minus R6 (percentage points)');finish(ax)
    save(fig,'supplement_S5_fusion_all_metrics','R8 minus enriched BM25 (R6) for all frozen metrics with paired cluster intervals. R6 has higher held-out point estimates on all five metrics; some paired intervals include zero. This does not authorize changing the frozen R8 selection input or selecting a new pipeline retrospectively.',used)
    paired_matrices('supplement_S6_relaxed_paired','relaxed',CONFIGS[:2])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'aggregate_metrics.json');parser.add_argument('--output',type=Path,default=ROOT/'figures');args=parser.parse_args()
    INPUT=args.input;OUT=args.output;OUT.mkdir(parents=True,exist_ok=True);D=json.loads(INPUT.read_text(encoding='utf-8'))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
    main()
