"""Build a local, offline, candidate-blind reviewer from reference-only inputs."""
from collections import Counter
import csv
import gzip
import json
import lzma
from pathlib import Path
import pickle
import sys

from runner import CASE, HERE, REPO, digest, file_sha, write_new

QUEUE = HERE / "_runs/prompt9-species-primary/evaluation-only/mapping-review.private.csv"
OUT = HERE / "_runs/prompt10a-reference-only"
PINNED = {
    QUEUE: "2aee6a4ad687fb47b996ceb30312c724dd4c8a65eef7360df7e5961c151284c7",
    REPO / "data/chebi/chebi2label.lzma": "e02021b71a0a4b58aedc22c1432a412e1d0f2e44deb82a791b7115d4eed9c4d0",
    REPO / "data/chebi/chebi2names.lzma": "f88596dacfe1fe93c9b5d938bc20eb95c410f21e392423ed9978d7630b89db06",
    REPO / "data/chebi/chebi_shortened_formula.lzma": "0f6bd5fa707fc1cc1ef41772b80aa16e6710b58d376dea7f052ebb496d760c7a",
    REPO / "data/chebi/chebi_structure_map.json.gz": "299472c6ba02d3bbc55ef12882144be09507fee10a84acc0e356ba013e50dc75",
}

# Deliberately never import prediction, retrieval, model adapter or ranking code.
PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Cook–Antotate · candidate-blind reference review</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'">
<style>
body{font:16px system-ui;max-width:950px;margin:2rem auto;padding:0 1rem}
section{padding:1rem 0;border-top:1px solid #999}label{display:block;margin:.4rem 0}
pre,summary{white-space:pre-wrap;overflow-wrap:anywhere}textarea{width:100%;min-height:4rem}
select,button,input{font:inherit;margin:.25rem}pre{font:13px monospace}
</style>
<h1>Candidate-blind reference review</h1>
<p>Decide equivalence from these reference records, not from AAAIM predictions.
Options start unreviewed, including unique cross-references. Record a rationale
for every decision. Export before closing; the page does not store progress.</p>
<label>Reviewer <input id="reviewer" required></label>
<button id="export" type="button">Export decisions JSON</button>
<main id="cases"></main>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
const data=JSON.parse(document.getElementById("payload").textContent);
const make=(tag,text)=>{const e=document.createElement(tag);e.textContent=text;return e};
const details=(title,value)=>{const d=make("details",""); d.append(make("summary",title),
  make("pre",JSON.stringify(value,null,2)));return d};
const select=(items,label)=>{const e=make("select","");e.setAttribute("aria-label",label);
  for(const s of items){const o=make("option",s);o.value=s;e.append(o)}return e};
const form=data.rows.map(r=>{
  const s=make("section",""), ref=r.published_namespace+":"+r.published_identifier;
  s.append(make("h2",r.s001_id+" · "+ref),make("p",r.mapping_status+" · "+r.proposed_question));
  s.append(details("Published evidence and model context",r.published_context));
  const state=select(["pending","reviewed","defer","unsupported"],"Entry decision");
  s.append(state);
  const options=r.options.map(o=>{
    const choice=select(["pending","accept","reject","defer"],"Equivalence "+o.identifier);
    const field=make("label",o.identifier+" · "+(o.label || "label unavailable")+" ");
    field.append(choice);s.append(field,details("Names, structure and formula evidence",o));
    return {identifier:o.identifier,choice};
  });
  const notes=make("textarea","");notes.setAttribute("aria-label","Decision rationale");
  notes.placeholder="Decision rationale";s.append(notes);
  document.getElementById("cases").append(s);return {r,state,options,notes};
});
document.getElementById("export").onclick=()=>{
  const reviewer=document.getElementById("reviewer").value.trim();
  if(!reviewer){alert("Enter a reviewer name.");return}
  const decisions=[];
  for(const f of form){
    const entry=f.state.value, rationale=f.notes.value.trim();
    const pairs=f.options.map(x=>({identifier:x.identifier,decision:x.choice.value}));
    if((entry!=="pending" || pairs.some(x=>x.decision!=="pending")) && !rationale){
      f.notes.focus();alert("Record the rationale for this decision.");return;
    }
    if((entry!=="reviewed" && pairs.some(x=>["accept","reject"].includes(x.decision))) ||
       (entry==="reviewed" && !pairs.some(x=>["accept","reject"].includes(x.decision)))){
      f.state.focus();alert("Mark an entry reviewed only when recording an acceptance or rejection.");return;
    }
    decisions.push({s001_id:f.r.s001_id,published_namespace:f.r.published_namespace,
      published_identifier:f.r.published_identifier,entry_state:entry,options:pairs,rationale});
  }
  const json=JSON.stringify({schema:"cook-blind-equivalence-review-v1",reviewer,
    exported_utc:new Date().toISOString(),provenance:data.provenance,decisions},null,2);
  const url=URL.createObjectURL(new Blob([json],{type:"application/json"}));
  const a=make("a","");a.href=url;a.download="cook-reference-review-decisions.json";a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
</script>
"""


def build():
    import libsbml

    def check(condition, message):
        if not condition:
            raise ValueError(message)
    for path, want in PINNED.items():
        check(file_sha(path) == want, "Reference review source drift: " + path.name)
    with QUEUE.open(encoding="utf-8-sig", newline="") as src:
        queue = list(csv.DictReader(src))
    inputs = json.loads((CASE / "manifest_phase1.json").read_text(encoding="utf-8-sig"))["reference_inputs"]
    s004, s005 = (Path(inputs[k]["path"]) for k in ("S004", "S005"))
    check(file_sha(s004) == inputs["S004"]["sha256"] and file_sha(s005) == inputs["S005"]["sha256"],
          "Reference S004 or S005 checksum drift")
    doc = libsbml.readSBMLFromFile(str(s005))
    model = doc.getModel()
    check(model is not None, "S005 parsing failed")
    roles = {}
    for reaction in model.getListOfReactions():
        for role, refs in (("reactant", reaction.getListOfReactants()), ("product", reaction.getListOfProducts()),
                           ("modifier", reaction.getListOfModifiers())):
            for ref in refs:
                roles.setdefault(ref.getSpecies(), []).append(
                    {"reaction_id": reaction.getId(), "reaction_name": reaction.getName() or None, "role": role})
    chebi = REPO / "data/chebi"
    def unpickle(name):
        with lzma.open(chebi / name, "rb") as src:
            return pickle.load(src)  # pinned, trusted repository files
    labels = unpickle("chebi2label.lzma")
    names = unpickle("chebi2names.lzma")
    formulas = unpickle("chebi_shortened_formula.lzma")
    with gzip.open(chebi / "chebi_structure_map.json.gz", "rt", encoding="utf-8") as src:
        structures = json.load(src)
    rows = []
    for r in queue:
        sid = r["s001_id"]
        record = model.getSpecies(sid)
        check(record is not None and r["decision"] == "pending" and r["accepted_identifiers"] == "[]",
              "Unexpected reference record or pre-adjudicated queue")
        fbc = record.getPlugin("fbc")
        context = {"S004_primary_name": r["primary_reference_name"] or None, "S004_published_URI": r["published_uri"],
                   "S004_qualifier": r["published_qualifier"], "S005_reference_consistent": r["secondary_agrees"],
                   "S005_species_name": record.getName() or None, "S005_compartment": record.getCompartment(),
                   "S005_notes_xml": record.getNotesString() or None, "S005_reaction_roles": roles.get(sid, []),
                   "S005_full_formula": fbc.getChemicalFormula() if fbc and fbc.isSetChemicalFormula() else None,
                   "S005_charge": fbc.getCharge() if fbc and fbc.isSetCharge() else None,
                   "phase1_eligibility": r["phase1_eligibility"], "phase1_category": r["phase1_category"],
                   "crossreference_source": r["crossreference_source"], "crossreference_sha256": r["crossreference_sha256"],
                   "definition": None, "review_reason": r["review_reason"]}
        options = []
        for identifier in json.loads(r["chebi_candidates"]):
            number = identifier.removeprefix("CHEBI:")
            options.append({"identifier": identifier, "label": labels.get(number), "synonyms": names.get(number),
                            "hydrogen_independent_formula": formulas.get(number), "structure": structures.get(identifier),
                            "definition": None})
        question = ("Is the published state carrier-bound? Reject free moieties or whole-carrier substitutions unless "
                    "the evidence establishes the same modeled granularity." if r["phase1_eligibility"] != "eligible" else
                    "Does each option match the modeled chemical at its stated charge, stereochemistry and granularity?"
                    if options else "Can equivalence be reviewed with available evidence, or should this reference be deferred or marked unsupported?")
        rows.append({"s001_id": sid, "published_namespace": r["published_namespace"],
                     "published_identifier": r["published_identifier"], "mapping_status": r["mapping_status"],
                     "published_context": context, "options": options, "proposed_question": question})
    check(len(rows) == 63, "Reference coverage changed")
    check(all(file_sha(p) == want for p, want in PINNED.items()), "Review inputs changed")
    return {"rows": rows, "provenance": {"inputs_sha256": {p.name: sha for p, sha in PINNED.items()}
            | {k: inputs[k]["sha256"] for k in ("S004", "S005")},
            "review_rows_sha256": digest(rows), "reviewer_source_sha256": file_sha(Path(__file__)),
            "policy": "No prediction artifacts accessed; equivalence is unadjudicated by default."}}


def main():
    if sys.argv[1:] not in ([], ["--write-private"]):
        raise SystemExit("Use --write-private to create the offline review")
    data = build()
    if sys.argv[1:]:
        OUT.mkdir(exist_ok=False)
        write_new(OUT / "review-evidence.private.json", data)
        # Escape all '<' so a source string cannot close the JSON script tag.
        embedded = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
        with (OUT / "reviewer.private.html").open("x", encoding="utf-8", newline="\n") as dest:
            dest.write(PAGE.replace("__PAYLOAD__", embedded))
    options = [o for r in data["rows"] for o in r["options"]]
    print(json.dumps({"reference_entries": len(data["rows"]),
                      "statuses": dict(sorted(Counter(r["mapping_status"] for r in data["rows"]).items())),
                      "carrier_or_granularity_review": sum(r["published_context"]["phase1_eligibility"] != "eligible"
                                                          for r in data["rows"]),
                      "option_instances": len(options), "options_with_label": sum(bool(o["label"]) for o in options),
                      "options_with_synonyms": sum(bool(o["synonyms"]) for o in options),
                      "options_with_formula_snapshot": sum(bool(o["hydrogen_independent_formula"]) for o in options),
                      "options_with_structure": sum(bool(o["structure"] and any(o["structure"].values())) for o in options),
                      "accepted_equivalences": 0, "rows_sha256": data["provenance"]["review_rows_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
