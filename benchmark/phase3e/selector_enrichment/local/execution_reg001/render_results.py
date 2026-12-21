"""Render reference-review, runtime and recommendation documents after scoring."""
from collections import Counter
from datetime import datetime

import pandas as pd

from execute_local import OUT, PINS
from prepare import ARMS, jsonl, read, retrieval, save


def markdown(name, content):
    (OUT / name).write_text(content.strip() + "\n", encoding="utf-8", newline="\n")


def clock_hours(start, end):
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds() / 3600


def render():
    frame = pd.read_csv(OUT / "reaction_outcomes.csv", keep_default_na=False)
    comparison = pd.read_csv(OUT / "paired_comparisons.csv")
    scores = pd.read_csv(OUT / "model_configuration_metrics.csv")
    raw = list(jsonl(OUT / "raw_inference_records.jsonl.gz"))
    seal = read(OUT / "inference_freeze.json")
    display = []
    for key in PINS:
        for arm in ARMS:
            data = scores[(scores.model == key) & (scores.arm == arm)]
            pos = data[data.population == "reference_positive"].iloc[0]
            neg = data[data.population == "reviewed_no_match"].iloc[0]
            row = data[data.population == "all"].iloc[0]
            display.append(f"| {key} | {arm} | {pos.correct_selection}/15 | {neg.appropriate_abstention}/7 | "
                           f"{row.correct_outcomes}/22 | {row.incorrect_selection} | {row.schema_compliance:.0%} | "
                           f"{row.fully_compliant:.0%} |")
    contrasts = []
    for row in comparison.itertuples():
        title = f"{row.model_before}/{row.arm_before} → {row.model_after}/{row.arm_after}"
        contrasts.append(f"- {title}. {row.recovered} recovered and {row.lost} lost correct outcomes. "
                         f"{row.new_correct_selection} new correct selections, {row.new_incorrect_selection} new incorrect "
                         f"selections, and {row.new_valid_abstention} new valid abstentions. "
                         f"Valid no-match abstentions changed by {row.no_match_abstention_delta:+d}, fully compliant "
                         f"responses by {row.compliance_delta:+d}, input tokens by {row.input_delta:+d}, and "
                         f"generated tokens by {row.output_delta:+d}.")
    focus = []
    for rid, observation in (
         ("v3", "ICIT ↔ AKG. The associated modifier identifier EC1p1p1p42_1 supports EC 1.1.1.42. "
          "The catalog alternatives R00267 and R00709 use NADP and NAD, respectively."),
         ("v4", "ICIT ↔ AKG. The associated modifier identifier EC1p1p1p42_2 supplies the same target-side EC. "
          "The encoded equation omits the cofactor."),
         ("v6", "SUCCSAL ↔ SUCC. R00713 and R00714 share EC 1.2.1.16 and differ in cofactor use. "
          "A valid abstention can be defensible from the encoded equation even if it misses the reviewed reference."),
         ("v13", "GLX + NADH ↔ GLY + NAD. EC 1.4.1.10 is local modifier evidence. The simplified equation "
          "omits ammonia, so reference agreement alone cannot establish that the selection follows from SBML.")):
        focus.extend([f"## {rid}", "", observation, "",
            "| Model | Arm | Outcome | Compliant selected ID | Diagnostic intended ID |",
            "| --- | --- | --- | --- | --- |"])
        for r in frame[frame.reaction_id == rid].sort_values(["model_key", "arm"]).itertuples():
            focus.append(f"| {r.model_key} | {r.arm} | {r.outcome} | {r.selected or '—'} | {r.intended_id or '—'} |")
        focus.append("")
    violations = Counter(issue for issues in frame.contract_issues for issue in str(issues).split("|") if issue)
    diagnostics = frame[(frame.raw_intent != "unclear") & (~frame.fully_compliant.astype(bool))]
    retained = int((diagnostics.intended_reference_match == True).sum())
    markdown("biological_error_analysis.md", "# Biological error analysis\n\n" + "\n".join(focus) +
             "\n## No-match and compliance\n\n" +
             "\n".join(f"- {key}/{arm}. {len(group[group.outcome == 'appropriate_abstention'])}/7 valid abstentions, "
                        f"{len(group[group.outcome == 'incorrect_selection'])} incorrect compliant selections, "
                        f"{len(group[~group.fully_compliant.astype(bool)])} noncompliant or failed outputs."
                        for (key, arm), group in frame[~frame.reference_positive.astype(bool)].groupby(["model_key", "arm"])) +
             "\n\nThe seven rows are structurally eligible. Target-side EC can inform a choice but cannot supply an omitted "
             "cofactor or authorize guessing. Individual selector explanations and candidate ranks are in the outcome CSVs. "
             "These within-reaction contrasts provide descriptive evidence from a single greedy pass.\n\n" +
             f"Contract diagnostics across both models: {dict(violations)}. Among {len(diagnostics)} noncompliant or failed "
             f"outputs with interpretable intent, {retained} contained an intended reference-matching ID. These outputs "
             "remain unsuccessful in the primary analysis.")
    lines = []
    total = 0.
    for key in PINS:
        data = [r for r in raw if r["model_key"] == key]
        sessions = seal["models"][key]["sessions"]
        hours = sum(clock_hours(a, b) for a, b, _ in sessions if b)
        total += hours
        timed = pd.Series([r["seconds"] for r in data if r["seconds"] is not None])
        lines.append(f"| {key} | {hours:.3f} h | {sum(item[2] for item in sessions):.1f} s | "
                     f"{timed.median():.1f} s | {sum(r['input_tokens'] for r in data):,} | "
                     f"{sum(r['output_tokens'] or 0 for r in data):,} | "
                     f"{max(r.get('peak_allocated_mib',0) for r in data):.0f} / "
                     f"{max(r.get('peak_reserved_mib',0) for r in data):.0f} MiB |")
    markdown("runtime_memory_report.md", f"""# Runtime and GPU memory

| Model | Session wall time | Load | Median request latency | Input tokens | Output tokens | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(lines)}

Summed model-session wall time was {total:.3f} hours. It includes model loading, generation, synchronization, validation, and immediate ledger persistence. It excludes preflight hashing and tokenization, process transitions and reporting. Request records include initial and peak CUDA allocated/reserved memory. Both models used fresh processes and the frozen RTX 3070 NF4/BF16 greedy profiles. No paid requests were sent.
""")
    markdown("README.md", f"""# Phase 3E.3 corrected local execution

| Model | Selector | Correct positive selections | Valid no-match abstentions | Correct outcomes | Wrong selections | Schema compliance | Full compliance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(display)}

Results use 220 terminal primary records with one greedy pass for each of 22 reactions, five arms, and two models. The 15 reviewed reference-positive and seven no-match rows remain eligible under REG-001. Pipeline and selector denominators are both 22 per arm and model. No deterministic SSX skips occurred.

Schema compliance means strict model JSON and fields. Full compliance adds evidence membership and abstention checks. The primary accuracy denominators include schema, evidence, generation-limit and operational failures. Paid requests and smoke outputs are excluded.

The raw inference gzip is joined to reviewed May references only after inference_freeze.json pins the complete raw ledger. Exact corrected request and candidate identities appear in each raw record and in the execution plan manifest. Paired detail in reaction_regressions.csv includes every aligned reaction. The six PDF/PNG figures use model_configuration_metrics.csv, paired_comparisons.csv and reaction_outcomes.csv.

## Paired comparisons

{chr(10).join(contrasts)}
""")
    all_scores = scores[scores.population == "all"].set_index(["model", "arm"])
    descriptions = []
    for key in PINS:
        for a, b in zip(ARMS, ARMS[1:]):
            early, late = all_scores.loc[(key, a)], all_scores.loc[(key, b)]
            descriptions.append(f"- {key} {a} → {b} changed correct selections by "
                                f"{int(late.correct_selection - early.correct_selection):+d}, appropriate no-match "
                                f"abstentions by {int(late.appropriate_abstention - early.appropriate_abstention):+d}, "
                                f"incorrect selections by {int(late.incorrect_selection - early.incorrect_selection):+d}, "
                                f"and fully compliant responses by {22 * (late.fully_compliant - early.fully_compliant):+.0f}.")
    matched = []
    for arm in ARMS:
        plain, adapted = (all_scores.loc[(k, arm)] for k in PINS)
        matched.append(f"- {arm}. Qwen {plain.correct_outcomes:.0f}/22, MetaboLLM "
                       f"{adapted.correct_outcomes:.0f}/22 correct overall. Full compliance "
                       f"{plain.fully_compliant:.0%} and {adapted.fully_compliant:.0%}, respectively.")
    ec_checks = []
    for key in PINS:
        for rid in ("v3", "v4"):
            sub = frame[(frame.model_key == key) & (frame.reaction_id == rid)].set_index("arm")
            ec_checks.append(f"- {key} {rid}: S1 {sub.loc['S1','outcome']}, S2 {sub.loc['S2','outcome']}, "
                             f"S3 {sub.loc['S3','outcome']}.")
    markdown("method_recommendation.md", f"""# Method recommendation for review

No arm is ready for adoption. Every arm had zero valid abstentions on the seven no-match reactions.
For a separately reviewed broader development comparison, prioritize Qwen S0 versus S3. S3 is the
earliest Qwen arm with 14/15 correct positive selections and full compliance. S4 tied its outcomes
and consumed more tokens. Retain MetaboLLM S4 as a secondary research comparator if the follow-up
has a reason to measure its stronger instruction sensitivity. Defer paid GPT. A paid comparison
could later test whether another model handles the no-match cases under the same frozen evidence.

For Qwen, accession removal recovered v12, canonical names recovered v13, and EC enrichment recovered v9.
The earlier v13 and v9 outputs already named their respective references with wrong candidate ranks, so
those two gains reflect compliance rather than newly correct intended IDs. The baseline v12 reply
set abstain=false with null selection fields and a nonempty abstention reason.
MetaboLLM's S4 gain was dominated by schema compliance. It also produced four wrong compliant selections on
the no-match cases. The clarified instruction improved its format and did not yield a valid abstention.

## Identifier removal, canonical names, EC and abstention instructions

{chr(10).join(descriptions)}

## v3 and v4

{chr(10).join(ec_checks)}

Canonical-name and local EC benefits must be interpreted from those paired transitions. The overall
counts also reflect whether a plausible selection was emitted in a compliant record. See the priority
cases and response-compliance table for the unchanged primary statuses and separate diagnostic intent.
Qwen selected R00267 on v3 and v4 in every arm. MetaboLLM already intended R00267 before EC enrichment.
S3 did not resolve a v3/v4 error for either model. MetaboLLM's v4 became compliant only in S4. Neither
model demonstrated a valid SBML-only abstention on v6. A reference agreement there cannot establish
cofactor discrimination.

## Matched models

{chr(10).join(matched)}

The models share a base checkpoint and differ in adapter and output limits. The Qwen experimental
transport uses prompted JSON instead of its historical constrained decoding. MetaboLLM used the locally
pinned established adapter digest. Therefore matched differences cannot be attributed to adapter training
alone. Each result is one greedy pass on a 22-reaction reviewed development case and does not establish
repeat stability, statistical significance, or generalization.
""")
    markdown("proposed_goals_update.md", f"""# Proposed goals.md update

- Record the REG-001 SSX integration on the isolated Phase 3E worktree. All 22 May–Sershen reactions
  remain eligible, with 15 positives, seven no-matches and zero deterministic skips.
- Record completion of the corrected 220-request local comparison. Preserve all historical and superseded
  plans, the T1 evidence freeze and the Phase 3E.2 comparator. Keep the held-out benchmark sealed.
- Record Qwen S3 and S4 at 14/15 positive selections with full compliance and MetaboLLM S4 at 13/15 with
  17/22 fully compliant responses. Every arm had zero valid no-match abstentions. Prioritize a reviewed
  Qwen S0 versus S3 comparison, with MetaboLLM S4 optional as a research comparator.
- Propose a separately reviewed matched follow-up on the established 163-reaction validation pilot.
  Defer optional paid GPT until review identifies a remaining question. Keep spending authorization separate.
""")
    save(OUT / "artifact_checksums.json", {
        p.relative_to(OUT).as_posix(): retrieval.sha256(p) for p in sorted(OUT.rglob("*"))
        if p.is_file() and p.name not in ("artifact_checksums.json", "gpu.lock") and "__pycache__" not in p.parts})


if __name__ == "__main__":
    render()

