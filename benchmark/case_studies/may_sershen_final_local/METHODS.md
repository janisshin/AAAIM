# May–Sershen case-study methods

## Model and reviewed inputs

The case uses May and Sershen, *IEEE Transactions on Biomedical
Engineering* (2016), DOI [10.1109/TBME.2016.2605701](https://doi.org/10.1109/TBME.2016.2605701).
The submitted SBML and the reaction-assessment SBML are provided byte for byte.
In the assessment, the original EC-labelled enzyme-variable attachments are
structural SBML modifiers so that they do not count as chemical reactants.
Both model versions have 22 two-sided reactions under REG-001.

The reaction input was the reviewed species table, not a new species annotation
run. In particular, the reviewed NAD recommendation is NAD+ (ChEBI:15846).
The input retained confirmed isocitrate and malate entries and omitted disputed
phosphate and unassigned Biomass and Degrade annotations. Participant symbols
remain in equations. The model files and table were kept unchanged.

## Retrieval and evidence

The implementation is `janisshin/AAAIM` commit
`2ca3097f2871e03b8c29a9c33b3c0fab522061b1`, branch
`feature/phase3e-final-integration`. Production BM25 P1 and dense Q2
serialization omit literal ChEBI accessions. Internal ChEBI resolution
supplies admitted canonical names or mapped KEGG compounds. BM25 receives the
admitted mapped identifiers and eligible local EC. Compact Q2 carries admitted
canonical names, direct KEGG compound IDs and the original chemical context.
The frozen Phase 3B epoch-1 encoder and catalog-matched document matrix were
used offline. Each component contributed its Top-100 to reciprocal rank fusion
with `k=60`. KEGG-ID ordering resolves ties. The Top-10 candidate records and
all visible fields matched the existing T1 freeze.

The shared selector TARGET contains the equation, direction, stoichiometry,
participant IDs and names, admissible direct KEGG IDs, admissible canonical
names and eligible local EC claims with source and structural association.
It excludes literal ChEBI and newly mapped KEGG identifiers. Local EC
claims are labelled as historically unverified. A species' modifier status
does not establish catalysis. The selector input contains no reviewed
reaction references or manuscript-derived labels.

## Local inference and validation

Each model received one greedy request per reaction, in v1–v22 order. Qwen ran
first. The historical MetaboLLM memory gate stopped two launches before any
MCQA request began. The successful launch reused the completed Qwen ledger
and started MetaboLLM once host-memory headroom was available. There were no
generation retries.
The models shared the biological
TARGET and ordered evidence. The bridge delegated generation and response
validation to the historical local implementations. It blocked network
transport, durably recorded each attempt before generation, captured the raw
response before validation, and did not dispatch repeated attempts.

- Qwen3-4B-Instruct-2507 at
  `cdbee75f17c01a7cc42f958dc650907174af0554` used Cook Prompt 12B's LLGuidance
  1.9.1 positional JSON grammar. The S4 system instructions are the production
  instructions with explicit null-selection and empty-support requirements for
  abstention. The grammar binds the supplied rank, KEGG ID, and selected
  supporting record. Independent original and positional schema checks and
  the production application validator run after generation. The cap is
  2,048 generated tokens within an 8,192-token context.
- MetaboLLM used the same base and unmerged adapter
  `MetaboLLM/MetaboLLM-Qwen3-4B@13deefb4762ac259b35bd61a5701c7abd50b02b0`.
  Historical validation configuration
  `3606e4e517e6c18e4ba19c97b7e5127efa6c8595ccb71e12d64aaae3524a2197`
  uses the original MCQA system prompt, A–J mapped to candidate rank, and K for
  abstention. The letters use unconstrained decoding. The parser accepts one
  uppercase letter with an optional terminal period after trimming whitespace.
  There is no JSON contract. The cap is 16 generated tokens within a
  16,384-token context.

Both runners use the pinned tokenizer, chat template, NF4 double quantization,
BF16 compute, SDPA, a dynamic KV cache and 512-token prefill chunks on the RTX
3070. The resource and runtime manifests record the differences in padding,
adapter, generation settings, context and backend. The historical local plan
was prepared without execution authority. The separate final case-study
instruction authorized these exact 44 requests.

## Scoring

The raw ledger and request digests were sealed before joining the reference
projection. All 22 reactions remain in the denominators. Retrieval Recall@K
counts the 15 positive reactions whose accepted ID is in the first K results.
Correct outcomes are valid exact selections on positives plus valid
abstentions on reviewed no-match reactions. Precision divides correct
selections by all valid selections. Coverage divides valid selections by 22.
Response compliance counts valid selections and valid abstentions out of 22.
An incorrect valid selection, a valid abstention on a positive, a response
contract violation and an operational failure are separate outcomes.
Incomplete generations are operational outcomes and receive no abstention
credit. When present, Qwen confidence and explanations are model outputs.
MCQA produces neither confidence nor an explanation.

The prediction SBML files add KEGG reaction identities from valid selections
only, including valid selections judged incorrect by the reference review.
Reference annotations are confined to the evaluation tables. This preserves
the outputs as predictions and avoids implying that format compliance
constitutes biological validation.
