"""Optional offline Edge headless smoke checks using a throwaway local profile."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompt14a import PRIVATE, make_html
from prompt14a_validate import initial_state
from test_prompt14a import fixture

COMMON = """
const assert = (ok, note) => { if (!ok) throw new Error(note); };
assert(![...document.querySelectorAll("details")].some(d => d.open), "Details must start collapsed");
assert(initial.rows.every(r => r.status === "pending"), "Initial decisions must be pending");
assert($("complete").disabled && !$("save").disabled, "Initial export controls");
for (const [index, row] of rows.entries()) {
  $("jump").value = String(index + 1); $("go").click();
  assert($("case-title").textContent.endsWith(row.id), "Jump failed");
}
$("prev").click(); assert(current === rows.length - 2, "Previous failed");
$("next").click(); assert(current === rows.length - 1, "Next failed");
$("search").value = rows[0].id; $("search").dispatchEvent(new Event("input"));
assert(matching().some(x => x.i === 0), "ID search failed");
$("search").value = ""; $("filter-stratum").value = "enzyme_degradation_sink";
assert(matching().length === (rows.length === 94 ? 37 : 0), "Stratum filter failed");
$("filter-stratum").value = "";
const list = [...document.querySelectorAll("summary")].find(el => el.textContent.startsWith("Inspect all ten"));
list.click();
assert(list.parentElement.open && document.querySelectorAll(".candidate").length === 10, "Candidate expansion failed");
"""

SYNTHETIC = """
assert($("case").textContent.includes("Unavailable"), "Missing-field presentation");
document.querySelector(".candidate pre")?.click();
assert(!document.querySelector(".candidate script"), "Markup was interpreted");
for (const [index, outcome] of ["accept","reject","correct","uncertain"].entries()) {
  navigate(index);
  $("outcome").value = outcome;
  $("outcome").dispatchEvent(new Event("input", {bubbles:true}));
  $("justification").value = "Synthetic justification";
  if (outcome === "correct") $("replacement").value = "R00002";
  document.querySelector(".flags input").click();
  [...document.querySelectorAll("button")].find(b => b.textContent === "Apply decision").click();
  assert(state.rows[index].status === outcome, "Could not apply " + outcome);
}
assert(!$("complete").disabled && tally(state.rows).pending === 0, "Completion gate failed");
let downloaded;
URL.createObjectURL = blob => { downloaded = blob; return "blob:synthetic"; };
HTMLAnchorElement.prototype.click = function() {};
$("complete").click();
const exported = JSON.parse(await downloaded.text());
assert(exported.kind === "completed" && exported.counts.correct === 1, "Completed export failed");
const bad = clone(exported); bad.rows[1].id = bad.rows[0].id;
let rejected = false;
try { validateImport(bad); } catch { rejected = true; }
assert(rejected, "Duplicate/missing ID accepted");
const transfer = new DataTransfer();
transfer.items.add(new File([JSON.stringify(exported)], "synthetic.json", {type:"application/json"}));
$("import").files = transfer.files;
$("import").dispatchEvent(new Event("change"));
for (let tries = 0; tries < 40 && !$("message").textContent.includes("restored"); tries++)
  await new Promise(resolve => setTimeout(resolve, 25));
assert($("message").textContent.includes("restored"), "File import failed");
assert(dataset.reactions.every(r => r.selection.predicted_kegg_id === "R00001"), "Prediction was changed");
"""


def main():
    edge = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe"
    with TemporaryDirectory(dir=PRIVATE, prefix="edge-smoke-") as folder:
        temp = Path(folder)
        data = fixture()
        for name, page, js in (
            ("actual-read-only", (PRIVATE / "reviewer/index.html").read_text(encoding="utf-8"), COMMON),
            ("synthetic", make_html(data, initial_state(data)), COMMON + SYNTHETIC),
        ):
            test = temp / (name + ".html")
            test.write_text(page.replace("</body>", "<script>(async()=>{try{" + js +
                "}catch(e){document.body.dataset.smoke='FAILED:'+e.message;return;}"
                "document.body.dataset.smoke='PASSED';})();</script></body>"), encoding="utf-8")
            result = subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--disable-background-networking",
                "--no-first-run", "--disable-extensions", "--disable-sync", "--no-default-browser-check",
                "--user-data-dir=" + str(temp / "profile"), "--virtual-time-budget=5000", "--dump-dom", test.as_uri()],
                capture_output=True, timeout=50, creationflags=subprocess.CREATE_NO_WINDOW)
            if result.returncode or b'<body data-smoke="PASSED">' not in result.stdout:
                import re
                reason = re.search(rb'<body data-smoke="([^"]+)"', result.stdout)
                raise RuntimeError(f"Edge smoke {name} failed: " + (reason[1].decode() if reason else result.stderr.decode(errors="replace")[-1000:]))
            print(json.dumps({"browser": "Edge headless file URL", "fixture": name, "passed": True}))


if __name__ == "__main__":
    main()
