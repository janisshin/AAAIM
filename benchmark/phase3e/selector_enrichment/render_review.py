"""Render offline review documents and checksum manifests."""
from importlib.metadata import version
import json

from prepare import HERE, TREE, jsonl, read, retrieval, save
from replay import git


def write(name, content):
    (HERE / name).write_text(content.strip() + "\n", encoding="utf-8", newline="\n")


def render():
    manifest = read(HERE / "request_plan_manifest.json")
    plan = list(jsonl(HERE / "request_plan.jsonl.gz"))
    may = manifest["may"]
    pilot = manifest["pilot_planning_only"]
    calibration = read(HERE / "resource_manifest.json")["historical_calibration"]
    dollars = lambda total: "$" + f"{total / 1e6:,.2f}"
    table = []
    for name, cost in (("May–Sershen, frozen", may), ("Validation pilot, planning only", pilot)):
        table.append(f"| {name} | {cost['units']} | {dollars(cost['expected_micro_usd'])} | "
                     f"{dollars(cost['expected_with_30m_write_micro_usd'])} | {dollars(cost['pessimistic_micro_usd'])} | "
                     f"{dollars(cost['suggested_cap_usd'] * 1e6)} |")
    write("budget_proposal.md", f"""
# Proposed spending

| Cohort | Requests | Expected uncached | Expected all 30-minute writes | Pessimistic all 12-hour writes | Proposed cap |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(table)}

The OpenAI Standard Terra rates are $1.00 per million uncached input tokens, $0.05 cached input,
$1.25 on 30-minute cache writes, $2.50 on 12-hour writes, and $5.00 per million output tokens.
The published long-context threshold is 272K input tokens. Maximum May reserved input is
{max(row['reserved_input_tokens'] for row in plan):,} tokens per request.
The plan assumes the public OpenAI endpoint and Standard processing without project-specific surcharges.
Confirm current rates and project routing again before dispatch. No credit balance was assumed.
[OpenAI model and pricing](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

Expected input tokens use the largest observed input-token-to-complete-wire-byte ratio from the
22 local historical Responses traces ({calibration['calibrated_max_tokens_per_wire_byte']:.3f}) as a proxy.
This yields {may['estimated_input_tokens']:,} May input tokens across 330 calls and
{calibration['mean_output_tokens']} expected output tokens per call, the historical rounded-up mean.
The historical maximum was {calibration['observed_max_output']} output tokens.
The reservation uses full UTF-8 wire bytes plus 1,024 tokens for provider framing, prices every reserved input token
at the 12-hour write rate, and charges the complete 2,048-token output ceiling, including reasoning tokens.
It is a conservative engineering estimate. Provider token counts and routing are unverified until dispatch.

Each request can incur one attempt. A failure with missing usage consumes its entire local reservation.
There are zero retries under this plan. A hypothetical second attempt on every call would raise pessimistic
exposure to {dollars(2 * may['pessimistic_micro_usd'])} for May and {dollars(2 * pilot['pessimistic_micro_usd'])}
for the follow-up. These are scenario estimates only. The ledger holds a pessimistic reservation for every
attempted or unresolved unit and halts on a known charge over reservation.

Exact request-plan SHA-256

    {manifest['plan_sha256']}

The plan contains {manifest['distinct_payloads']} different bodies and 330 distinct execution identities.
All repeats require fresh generation. Current authorized spend is $0.
""")
    lines = ["# Complete TARGET and EVIDENCE examples", "",
             "These examples are copies of the frozen wire body. No reference labels are embedded.", ""]
    for rid, arm in (("v3", "S0"), ("v3", "S4"), ("v6", "S4")):
        row = next(r for r in plan if r["reaction_id"] == rid and r["arm"] == arm and r["repeat"] == 1)
        lines += [f"## {rid} / {arm} / repeat 1", "", "~~~json",
                  json.dumps(row["body"], ensure_ascii=False, indent=2), "~~~", ""]
    write("target_serialization_examples.md", "\n".join(lines))
    save(HERE / "provenance.json", {"roadmap_main": "540c8399b14214897c34743a4be4fb60b3a6220c",
         "phase3e2_publication_commit": git(TREE, "HEAD"), "provider_attempts": 0, "paid_spend_usd": 0,
         "held_out_accessed": False, "references_in_plan": False,
         "openai_sdk": version("openai"), "python_packages": {"numpy": version("numpy"), "pydantic": version("pydantic")},
         "sha256": {p.name: retrieval.sha256(p) for p in sorted(HERE.iterdir())
                    if p.is_file() and p.name != "provenance.json"}})


if __name__ == "__main__":
    render()

