"use strict";
const {dataset, initial, flags} = JSON.parse(document.getElementById("review-data").textContent);
const $ = id => document.getElementById(id);
const statuses = ["pending", "accept", "reject", "correct", "uncertain"];
const statusNames = ["Pending", "Accepted", "Rejected", "Corrected", "Uncertain"];
const label = status => statusNames[statuses.indexOf(status)];
const strata = {biochemical_transformation: "Biochemical transformation", enzyme_degradation_sink: "Enzyme degradation sink"};
const outcomes = {accepted_supported_chemical_is: "Activated chemical identity", taxonomy_blocked: "Primary route blocked by missing taxonomy",
  chemical_retrieval_miss: "Chemical retrieval returned no candidates", identity_unresolved: "Provisional identity unresolved",
  unknown_classification: "Unknown classification"};
const rows = dataset.reactions;
const clone = value => JSON.parse(JSON.stringify(value));
let state = clone(initial);
let current = 0;
let editDirty = false;
let exportDirty = false;
const value = x => x === "" || x == null ? "Unavailable" : String(x);
function node(tag, text) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  return el;
}
function button(text, action) {
  const el = node("button", text);
  el.type = "button";
  el.addEventListener("click", action);
  return el;
}
function option(select, key, text) {
  const el = node("option", text);
  el.value = key;
  select.append(el);
}
function detail(title, content) {
  const el = node("details");
  el.append(node("summary", title), content);
  return el;
}
function table(headers, records) {
  const wrap = node("div");
  wrap.className = "scroll";
  const el = node("table");
  const top = el.createTHead().insertRow();
  headers.forEach(h => { const th = node("th", h); th.scope = "col"; top.append(th); });
  const body = el.createTBody();
  records.forEach(record => {
    const tr = body.insertRow();
    record.forEach(v => {
      const cell = tr.insertCell();
      if (v instanceof HTMLElement) cell.append(v);
      else cell.textContent = value(v);
    });
  });
  wrap.append(el);
  return wrap;
}
function tally(items) {
  return Object.fromEntries(statuses.map(s => [s, items.filter(r => r.status === s).length]));
}
function requireValid(condition, message) {
  if (!condition) throw new Error(message);
}
function sameFields(a, b) {
  return a && typeof a === "object" && Object.keys(a).sort().join("|") === Object.keys(b).sort().join("|");
}
function validateRow(row, expected) {
  requireValid(sameFields(row, expected) && row.id === expected.id &&
    row.original_prediction === expected.original_prediction, "Reaction order, population or original prediction differs.");
  requireValid(statuses.includes(row.status) && ["replacement", "justification", "no_match_scope", "timestamp"]
    .every(k => typeof row[k] === "string"), "Invalid decision fields.");
  requireValid(row.status === "pending" || row.justification.trim(), "Enter a justification for this decision.");
  requireValid(row.status === "correct" ? /^R[0-9]{5}$/.test(row.replacement) &&
    row.replacement !== row.original_prediction : row.replacement === "", "A correction requires a different KEGG accession such as R12345.");
  requireValid(Array.isArray(row.flags) && row.flags.every(f => flags.includes(f)) &&
    new Set(row.flags).size === row.flags.length, "Invalid review flags.");
}
function validateImport(candidate) {
  requireValid(sameFields(candidate, initial), "Incompatible review schema.");
  for (const key of ["schema", "case_study", "source_sha256", "retrieval_seal", "selection_seal", "dataset_sha256"]) {
    requireValid(candidate[key] === initial[key], "Review belongs to a different dataset or schema.");
  }
  requireValid(["progress", "completed"].includes(candidate.kind) && Array.isArray(candidate.rows) &&
    candidate.rows.length === rows.length, "Invalid export kind or reaction population.");
  candidate.rows.forEach((r, i) => validateRow(r, initial.rows[i]));
  const counts = tally(candidate.rows);
  requireValid(sameFields(candidate.counts, counts) && statuses.every(k => candidate.counts[k] === counts[k]), "Inconsistent completion counts.");
  requireValid(candidate.kind !== "completed" || !counts.pending, "Completed export contains pending reactions.");
  return clone(candidate);
}
function feedback(message = "") { $("message").textContent = message; }
function refreshSave() {
  const counts = tally(state.rows);
  $("progress").textContent = (rows.length - counts.pending) + "/" + rows.length + " reviewed · " +
    statuses.map(s => label(s) + " " + counts[s]).join(" · ");
  $("bar").max = rows.length;
  $("bar").value = rows.length - counts.pending;
  $("dirty").textContent = editDirty ? "Unapplied edits. Apply or discard them before navigating or exporting." :
    exportDirty ? "Changes since last export. Export progress before closing." : "No unexported changes.";
  $("complete").disabled = Boolean(counts.pending || editDirty);
  $("save").disabled = editDirty;
}
function matching() {
  const search = $("search").value.trim().toLowerCase();
  return rows.map((r, i) => ({r, i})).filter(({r, i}) => r.id.toLowerCase().includes(search) &&
    (!$("filter-status").value || state.rows[i].status === $("filter-status").value) &&
    (!$("filter-stratum").value || r.stratum === $("filter-stratum").value));
}
function refreshOverview() {
  const matches = matching();
  $("overview-heading").textContent = "Review overview · " + matches.length + "/" + rows.length + " reactions";
  $("overview").replaceChildren(table(["Ordinal", "Reaction", "Stratum", "Proposal", "Review status"],
    matches.map(({r, i}) => [r.ordinal, button(r.id, () => navigate(i)), strata[r.stratum], state.rows[i].original_prediction, label(state.rows[i].status)])));
  $("prev").disabled = !matches.some(x => x.i < current);
  $("next").disabled = !matches.some(x => x.i > current);
}
function navigate(i) {
  if (editDirty) { feedback("Apply or discard edits before switching reactions."); return; }
  if (i < 0 || i >= rows.length) { feedback("Reaction not found."); return; }
  current = i;
  feedback();
  render();
  $("case-title").focus({preventScroll: true});
}
function card(title) {
  const el = node("section");
  el.className = "card";
  el.append(node("h3", title));
  return el;
}
function candidateDetails(c) {
  const membership = c.bm25_rank != null && c.trained_biencoder_rank != null ? "Both components" :
    c.bm25_rank != null ? "BM25 only" : "Dense only";
  return table(["Frozen KEGG field", "Value"], [
    ["Accession", c.kegg_id], ["Name", c.name], ["Definition", c.definition], ["Equation", c.equation],
    ["Enzyme / EC", c.enzyme], ["Reaction class", c.rclass], ["BRITE", c.brite],
    ["Evidence ID", c.evidence_id], ["RRF rank", c.fused_rank], ["BM25 rank", c.bm25_rank],
    ["Dense rank", c.trained_biencoder_rank], ["Component membership", membership]]);
}
function field(parent, title, input, id) {
  const label = node("label", title);
  label.className = "form-label";
  input.id = id;
  label.append(input);
  parent.append(label);
  return input;
}
function render() {
  const r = rows[current], decision = state.rows[current], source = r.source;
  const title = node("h2", r.ordinal + "/" + rows.length + " · " + r.id);
  title.id = "case-title";
  title.tabIndex = -1;
  const comparison = node("div");
  comparison.className = "compare";
  const original = card("Original modeled reaction · S001");
  original.append(node("pre", value(source.equation)), table(["Field", "S001 value"],
    [["Reaction name", source.name], ["Reversible", source.reversible ? "Yes" : "No"], ["Reaction compartment", source.compartment]]));
  original.append(table(["Role", "Original ID", "Original name", "Stoichiometry", "Compartment"],
    source.participants.map(p => [p.role, p.species_id, p.name, p.stoichiometry, p.compartment])));
  original.append(detail("Original notes and annotations", node("pre",
    "Notes\n" + value(source.notes) + "\n\nAnnotations\n" + value(source.annotation))));
  const proposed = card("AAAIM proposal · frozen KEGG evidence");
  const selected = r.candidates[r.selection.selected_evidence_rank - 1];
  proposed.append(node("strong", selected.kegg_id + " · RRF rank " + selected.fused_rank),
    node("pre", value(selected.equation)), node("p", "Supporting evidence: " + r.selection.supporting_evidence_ids.join(", ")),
    detail("Selected KEGG record", candidateDetails(selected)));
  comparison.append(original, proposed);
  const automated = card("Frozen automated species evidence");
  automated.append(detail("Participant normalization and handoff", table(["Role / original ID", "Normalized names / type",
    "Activated identity / label / qualifier", "Used in retrieval / outcome"], source.participants.map(p => {
      const a = p.automated;
      return [p.role + " · " + p.species_id, value(a.normalized_names.join(", ")) + " · " + value(a.predicted_type),
        [a.identifier, a.label, a.qualifier].map(value).join(" · "),
        (p.used_as_identity_evidence ? "Yes" : "No") + " · " + value(outcomes[a.outcome])];
    }))));
  const form = card("Review decision");
  const status = field(form, "Outcome", node("select"), "outcome");
  statuses.forEach(s => option(status, s, label(s)));
  status.value = decision.status;
  const replacement = field(form, "Replacement accession (corrections only)", node("input"), "replacement");
  replacement.value = decision.replacement;
  const correctionSource = node("div");
  form.append(correctionSource);
  const justification = field(form, "Reviewer justification", node("textarea"), "justification");
  justification.value = decision.justification;
  const noMatch = field(form, "Optional no-match conclusion, evidence and review scope", node("textarea"), "no-match");
  noMatch.value = decision.no_match_scope;
  const flagGrid = node("div"); flagGrid.className = "flags";
  const inputs = flags.map(flag => {
    const line = node("label"), input = node("input");
    input.type = "checkbox"; input.checked = decision.flags.includes(flag);
    line.append(input, document.createTextNode(" " + flag)); flagGrid.append(line);
    return input;
  });
  form.append(detail("Optional review flags", flagGrid));
  function correctionHint() {
    replacement.disabled = status.value !== "correct";
    const accession = replacement.value.trim().toUpperCase();
    correctionSource.textContent = status.value !== "correct" || !accession ? "" :
      r.candidates.some(c => c.kegg_id === accession) ? "Replacement is in the frozen top ten." :
        "Reviewer-supplied accession outside the frozen top ten. Syntax check only.";
  }
  correctionHint();
  function changed() { editDirty = true; correctionHint(); refreshSave(); }
  form.addEventListener("input", changed);
  form.append(button("Apply decision", () => {
    const updated = {...decision, status: status.value, replacement: status.value === "correct" ? replacement.value.trim().toUpperCase() : "",
      justification: justification.value, no_match_scope: noMatch.value, flags: flags.filter((_, i) => inputs[i].checked),
      timestamp: new Date().toISOString()};
    try {
      validateRow(updated, initial.rows[current]);
      state.rows[current] = updated; state.counts = tally(state.rows);
      editDirty = false; exportDirty = true;
      render(); feedback("Decision applied in this session. Export to keep it.");
    } catch (error) { feedback(error.message); }
  }), document.createTextNode(" "), button("Discard unapplied edits", () => {
    editDirty = false; render(); feedback("Unapplied edits discarded.");
  }));
  const list = node("div");
  r.candidates.forEach(c => {
    const inner = node("div");
    inner.append(candidateDetails(c));
    const isSelected = c.kegg_id === selected.kegg_id;
    if (!isSelected) inner.append(button("Use as correction", () => {
      status.value = "correct"; replacement.value = c.kegg_id; changed(); replacement.focus();
    }));
    const item = detail(c.fused_rank + " · " + c.kegg_id + (isSelected ? " · Selected by Qwen" : ""), inner);
    item.className = "candidate"; list.append(item);
  });
  const alternatives = card("Frozen candidate inspection");
  alternatives.append(detail("Inspect all ten candidates in RRF order", list));
  const rationale = node("div");
  rationale.append(node("p", "Model-reported confidence; not a calibrated probability of biological correctness."),
    node("p", value(r.selection.confidence)), node("pre", value(r.selection.reasoning_summary)));
  alternatives.append(detail("Qwen rationale and confidence", rationale));
  $("case").replaceChildren(title, node("p", strata[r.stratum] + " · " + label(decision.status)), comparison, automated, alternatives, form);
  refreshOverview(); refreshSave();
}
function exportReview(kind) {
  try {
    requireValid(!editDirty, "Apply or discard edits first.");
    const result = validateImport({...state, kind, counts: tally(state.rows)});
    const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2) + "\n"], {type: "application/json"}));
    const a = node("a"); a.href = url; a.download = "cook-antotate-" + kind + ".json";
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    exportDirty = false; refreshSave(); feedback("Download requested. Keep the JSON file to resume or submit your review.");
  } catch (error) { feedback(error.message); }
}
option($("filter-status"), "", "All statuses");
statuses.forEach(s => option($("filter-status"), s, label(s)));
rows.forEach(r => option($("ids"), r.id, String(r.ordinal)));
["filter-status", "filter-stratum", "search"].forEach(id => $(id).addEventListener("input", refreshOverview));
$("prev").onclick = () => navigate(matching().filter(x => x.i < current).at(-1)?.i ?? -1);
$("next").onclick = () => navigate(matching().find(x => x.i > current)?.i ?? -1);
$("go").onclick = () => {
  const key = $("jump").value.trim();
  navigate(rows.findIndex(r => r.id.toLowerCase() === key.toLowerCase() || String(r.ordinal) === key));
};
$("jump").addEventListener("keydown", e => { if (e.key === "Enter") $("go").click(); });
$("save").onclick = () => exportReview("progress");
$("complete").onclick = () => exportReview("completed");
$("import").addEventListener("change", async event => {
  const file = event.target.files[0]; event.target.value = "";
  if (!file) return;
  try {
    const restored = validateImport(JSON.parse((await file.text()).replace(/^\uFEFF/, "")));
    if ((editDirty || exportDirty) && !confirm("Replace the current unexported progress with this file?")) return;
    state = restored; editDirty = false; exportDirty = false; render(); feedback("Review progress restored.");
  } catch (error) { feedback("Import rejected. " + error.message); }
});
window.addEventListener("beforeunload", event => {
  if (editDirty || exportDirty) { event.preventDefault(); event.returnValue = ""; }
});
render();
