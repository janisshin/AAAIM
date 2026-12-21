# Production PR summary for review

Proposed base `janisshin/AAAIM:main` at
`540c8399b14214897c34743a4be4fb60b3a6220c`. Proposed head
`feature/phase3e-final-integration` at
`2ca3097f2871e03b8c29a9c33b3c0fab522061b1`.

**Ready for production PR review.** The verified fork head is unchanged.
It incorporates upstream REG-001 and keeps the public SSX option and default.
The implementation makes identifier-free T1 retrieval the grounded default
while retaining internal ChEBI resolution, the existing Phase 3B epoch-1
checkpoint, catalog and ranking settings. It enriches TARGET with admitted
canonical names and eligible reaction-local EC claims and clarifies the
existing JSON abstention contract. Candidate fields, response schema,
validation and public provider behavior stay in place.

The original offline verification matched every saved T1 rank across 969
validation and 22 May reactions. All 22 May evidence lists and S4 instructions
matched the freeze. The implementation regression suite reported 156 passes
and one optional matrix-rebuild skip. The case-study bridge reported 131
passes and one optional skip. The publication review reran the public mock
and API regression suites without the two optional encoder and matrix tests,
with 138 passes and two deselections. The public regression coverage includes
selection, abstention, invalid provider responses, SSX and annotation writing.

The local bridge is **case-study-specific**. It binds exact archived requests
to the Cook Qwen grammar and the historical MetaboLLM letter parser. The
public JSON transport does not expose either local mechanism as a built-in
backend. Public local backend support would require a separate API design
decision if desired. It is outside this PR and is not required to publish or
recheck the case-study results.

The published package documents biological errors on reviewed no-match
reactions even when responses conform to their formats. The v6 equation
omits the discriminating cofactor. The observed exact agreement does not
demonstrate that either local model determined the cofactor from SBML.

The proposed production PR does not include the completed case-study result
package or change the production branch reviewed here. No PR has been opened.
