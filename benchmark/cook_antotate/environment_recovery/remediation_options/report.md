# Prompt 10B-R2: supported libSBML remediation options

Investigation date: December 4, 2026, America/Los_Angeles. Starting checkpoint:
`e3bea6e`. **Investigation complete; no remediation or inference authorized.**

The least disruptive supported next action is a Microsoft Security Intelligence
submission **for Smart App Control** reviewing the existing extension, subject
to separate approval for uploading it. The portal explicitly lists that product.
This preserves the native bytes and current protections if Microsoft can resolve
the trust issue, but a successful allow decision or response time is not promised.
An unsigned-file block is not evidence of a malware false positive by itself.
[Microsoft submission portal](https://www.microsoft.com/en-us/wdsi/filesubmission).

No compatible signed build was identified in the investigated distribution
channels. Direct inspection found **eight unsigned native extensions**: PyPI
5.21.1, 5.21.2 and 5.22.0, plus all five currently listed conda-forge Windows
Python 3.12 builds across those versions. Upgrading is therefore not an established
signing remedy. WSL2 with the existing RTX 3070 is a supported-platform contingency,
with substantial new validation and small approved portability changes required.

## Scope and method

Only documentation, package metadata, archive contents and signatures were
examined. Eight distribution archives were retrieved into ignored `_artifacts/`
for inspection; no package was installed, imported, linked into `sys.path`, or
loaded as executable code. Archive/native digests and PE certificate-directory
fields were checked, followed by `Get-AuthenticodeSignature`. Standard-library
Python work used the primary repository's existing `aaaim/Scripts/python.exe`.
Conda archives were read with existing Windows `tar.exe`/libarchive, without
installing Conda or extraction libraries. Initial long diagnostic paths were
shortened after a Windows path-length error; no system setting was changed.

The sandbox initially denied network and WSL status access; approved
out-of-sandbox read-only commands succeeded. No UAC/administrator session was
requested in R2. No policy command that changes state was used. No submission,
maintainer contact, trust exception, native import retry, model load, inference,
WSL distribution installation/launch or configuration change occurred. Binary
archives stay local and ignored; metadata, hashes, scripts and findings are published.

## 1. Distribution availability and compatibility

The baseline is CPython **3.12.10, AMD64/x86-64**, python-libsbml **5.21.1**.
The correct wheel tag is `cp312-cp312-win_amd64`, not Windows ARM64, Win32,
CPython 3.13, or a source archive. All three inspected PyPI wheels declare
this tag, contain an AMD64 PE32+ extension, and have no `Requires-Dist`
entries. This establishes declared ABI/platform fit, not successful loading.
No new native compatibility test was run.

| Release / channel | Exact compatible artifact | Inspection result |
| --- | --- | --- |
| PyPI 5.21.1 | `python_libsbml-5.21.1-cp312-cp312-win_amd64.whl` | SHA-256 verified against PyPI; native **NotSigned**, no embedded certificate; native bytes exactly match installed extension |
| PyPI 5.21.2 | `python_libsbml-5.21.2-cp312-cp312-win_amd64.whl` | SHA-256 verified; native **NotSigned**, no embedded certificate; different bytes/version |
| PyPI 5.22.0 | `python_libsbml-5.22.0-cp312-cp312-win_amd64.whl` | Released December 2, 2026; latest from the live PyPI API and project release API; native **NotSigned**, no embedded certificate |
| conda-forge 5.21.1 | `win-64/python-libsbml-5.21.1-py312h6fb6c2c_{0,1,2}.conda` | All three package digests verified; all three native files **NotSigned**, no embedded certificate |
| conda-forge 5.21.2 | `win-64/python-libsbml-5.21.2-py312h6fb6c2c_0.conda` | Package digest verified; native **NotSigned**, no embedded certificate |
| conda-forge 5.22.0 | `win-64/python-libsbml-5.22.0-py312heaa08da_0.conda` | Package digest verified; native **NotSigned**, no embedded certificate |

Evidence: [PyPI audit](pypi_artifact_audit.json), [conda audit](conda_artifact_audit.json),
[Windows signature results](authenticode_audit.json), [channel metadata](channel_survey.json).
Public metadata: [PyPI 5.21.1](https://pypi.org/pypi/python-libsbml/5.21.1/json),
[5.21.2](https://pypi.org/pypi/python-libsbml/5.21.2/json),
[5.22.0](https://pypi.org/pypi/python-libsbml/5.22.0/json),
[conda-forge API](https://api.anaconda.org/package/conda-forge/python-libsbml).

The 5.21.1 PyPI wheel digest is
`84101a40c11a45c996c274a042454600b205d663d48c5a58ee327565e20c890e`.
Its native extension digest is
`15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a`,
matching both the installed file and Code Integrity record 3008. This improves
the earlier installed-RECORD-only provenance evidence: the installed extension
is byte-identical to the artifact currently served by the official project PyPI
release. It does not establish an independent security audit or the historical
digest at the time earlier experiments succeeded.

The channels were checked as follows:

- **SBML documentation:** endorses pip/PyPI and conda-forge for the Python
  interface. Conda-forge is a separate community build channel, not the same
  wheel repackaged. Its Python feedstock is maintained by a libSBML maintainer.
  [Official installation page](https://sbml.org/software/libsbml/libsbml-docs/installation/),
  [Python feedstock recipe](https://github.com/conda-forge/python-libsbml-feedstock/blob/main/recipe/meta.yaml).
- **Maintainer GitHub releases:** Python 5.21.1/5.21.2/5.22.0 publish source
  tarballs rather than a separately advertised signed Windows Python binary.
  Current core release 5.22.0 has no attached binary assets. The reviewed wheel
  workflows show builds/uploads without an explicit native signing step;
  that observation alone would not prove absence of signing. Direct artifact
  inspection above provides the stronger evidence. [Release survey](github_release_survey.json),
  [Python release](https://github.com/sbmlteam/python-libsbml/releases/tag/v5.22.0),
  [core release](https://github.com/sbmlteam/libsbml/releases/tag/v5.22.0),
  [wheel workflow](https://github.com/sbmlteam/python-libsbml/blob/v5.22.0/.github/workflows/wheels.yml).
- **SourceForge:** historical libSBML installer/binary channel. The indexed
  project listing exposes releases through 5.19.0; direct listing requests in
  this investigation returned HTTP 403. No current, signed CPython 3.12 artifact
  was established there. Older installers and tutorial screenshots cannot prove
  compatibility or signing for this environment. This access limitation prevents
  an exhaustive claim about every hosted artifact. [Project listing](https://sourceforge.net/projects/sbml/files/libsbml/).
- **Source builds:** supported by maintainer documentation, but compiling the
  same version does not automatically create a trusted signature or cloud
  reputation. No build was attempted. Signing/rebuilding creates a new artifact
  with new provenance and is not unchanged recovery. [Maintainer build guidance](https://github.com/sbmlteam/python-libsbml/blob/v5.22.0/README.md).

Conda's Windows packages specify Python `>=3.12,<3.13.0a0`, `python_abi 3.12`,
zlib/libzlib, UCRT and VC runtime dependencies. They fit the Python major/minor
and CPU architecture, but cannot be assumed to be drop-in replacements inside
the current pip venv. Copying only a `.pyd` omits dependency/loader guarantees.
No Conda migration or DLL substitution is recommended on the evidence available.

The repository's general `requirements.txt` still pins libSBML **5.20.5**;
the case-study requirements and approved runtime pin **5.21.1**. This pre-existing
distinction is recorded, not resolved by changing either file. No installed
distribution declared a reverse `libsbml` requirement in metadata, but AAAIM's
explicit case-study pin and API behavior remain binding. Newer versions would
require approval even if a dependency solver could accept them. Version 5.22.0
changes ID/name handling and other parser/serialization behavior, making source
context parity especially important. [5.22.0 release notes](https://github.com/sbmlteam/libsbml/releases/tag/v5.22.0).

### What the trust evidence means

| Evidence | What it establishes | What it does not establish |
| --- | --- | --- |
| HTTPS and official project links/maintainers | Retrieval channel and publisher association | A native signature or a Smart App Control allow verdict |
| PyPI/conda SHA-256 and local RECORD | Byte integrity relative to the named repository artifact/installed manifest | Trustworthy execution under Windows policy; repository hashes are not independent malware analysis |
| PyPI Trusted Publishing/attestations, if present | Build/publishing provenance | Authenticode signing of a bundled `.pyd`; absence of provenance also does not itself prove the `.pyd` unsigned |
| GitHub verified commit/tag | Signature on source history | Signature on a built native extension or installer payload |
| Native Authenticode/certificate evidence | Signing identity/status of the executable file, potentially including catalog evidence on this host | Guaranteed approval by every active Windows policy |

The eight files report `NotSigned`; all have empty PE certificate tables.
No separately distributed catalog/signing path was identified. The generic
PowerShell status-message text mentions scripts/execution policy even for these
`.pyd` inputs; it is signature-query output, not an attempted execution.
Microsoft documents trusted-provider code signing as a Smart App Control path;
a package checksum cannot substitute for it. [Signing guidance](https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/code-signing-for-smart-app-control).

## 2. Supported review of the unchanged artifact

The [Microsoft Security Intelligence portal](https://www.microsoft.com/en-us/wdsi/filesubmission)
explicitly lists **Smart App Control**, independently of Defender Antivirus and
SmartScreen. It accepts home, enterprise and software-developer submissions;
the existing 20,258,304-byte extension is below its stated 50 MB limit. This is
an applicable supported route to request investigation, not proof that Microsoft
will assign reputation or permit an unsigned file. No fabricated malware
detection name should be supplied: the observed condition is a Code Integrity
trust/signing block, and no malware verdict is known. Dynamic form requirements
may require clarification through support if they assume a detection name.

The proposed submission would include only this public extension, its official
wheel URL/digest, native flat hash, platform/package version, policy GUID/name,
and relevant event records. It must exclude S001/S004/S005, scientific prompts,
candidate lists, predictions, database data, credentials and personal identifiers.
A ready-to-review [submission draft](submission_draft.md) is included; nothing
has been submitted. Approval must specifically authorize the external upload
and account/contact details. No local administrator privilege is needed for a
web submission; further privileged diagnostic collection would need its own scope.

Microsoft's FAQ provides a Feedback Hub category, **Security and Privacy →
Smart App Control**, for product feedback. That is an additional supported
feedback/escalation route, not an individual-file exception API. The same FAQ
states there is no individual-app bypass. Neither an antivirus exclusion,
Mark-of-the-Web removal, running as administrator, nor a custom supplemental
allow policy is established here as a supported narrow remedy for this
Windows-managed Smart App Control base. [Official FAQ](https://support.microsoft.com/en-us/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions).

If review results in a changed cloud trust decision, the existing binary and
local protections could remain unchanged. That is the only investigated
candidate that could preserve both without a new native artifact. Its success
is uncertain; a clean analysis result must not be treated as a guaranteed
Smart App Control authorization. Record the review ID/result/time and later
observed loader behavior. Do not weaken policy to force the result.

## 3. RTX 3070 research-environment contingency

**WSL2 is feasible at the documented platform level, not validated on this host.**
NVIDIA lists RTX 3070 as compute capability 8.6. Microsoft supports CUDA-enabled
ML under WSL2; NVIDIA supports GeForce GPUs in WDDM mode and maps the Windows
driver into Linux. A Linux display driver must not be installed inside WSL.
These requirements support using the same physical GPU without changing the
Windows Smart App Control policies. The Linux environment introduces its own
software/trust boundary; retaining host protection does not make its security
model identical. [GPU capability](https://developer.nvidia.com/cuda/gpus),
[Microsoft CUDA/WSL support](https://learn.microsoft.com/en-us/windows/ai/directml/gpu-cuda-in-wsl),
[NVIDIA WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

Read-only host status reports WSL default version **2**, with **no installed
distributions**. This does not prove all virtualization, kernel and GPU features
are ready. Registry build is `26300.9974`, display version `26H2`; its legacy
ProductName string says Windows 10 Home and is not used alone to infer OS
capabilities. Driver `610.88` and RTX 3070 are from the existing case-study
runtime record, not a fresh GPU probe. No Linux command or GPU workload ran.
[Host status evidence](host_readiness.json).

Pinned Linux artifact candidates were established through index metadata:

| Component | Linux x86-64 candidate | Implication |
| --- | --- | --- |
| libSBML 5.21.1 | `python_libsbml-5.21.1-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl` | Same library version is available; Linux bytes/loader/dependencies differ |
| PyTorch 2.7.1+cu128 | `torch-2.7.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl` | Same nominal Torch/CUDA release exists for Linux |
| bitsandbytes 0.48.1 | `bitsandbytes-0.48.1-py3-none-manylinux_2_24_x86_64.whl` | Native Linux CUDA kernels require validation |
| LLGuidance 1.9.1 | `llguidance-1.9.1-cp39-abi3-manylinux_2_31_x86_64.whl` | Same decoder version exists; new Linux wheel hash `dfac6021d9c4c5ef16b3a1d336c05ca5e8208ff30dec29d1c63ebcafbee3a346` |
| Antimony 3.1.3 | `antimony-3.1.3-py3-none-manylinux_2_28_x86_64.whl` | Native conversion behavior must be checked |

These are availability checks, not a resolved or installed Linux environment.
Choose an approved glibc distribution satisfying all wheel tags (at least
glibc 2.31 for the identified decoder). Exact Python 3.12.10 availability must
be planned; a distro's default Python patch version cannot be silently accepted.
All remaining pinned packages/transitive native dependencies also require a
Linux lock and dependency-resolution check. [Index evidence](channel_survey.json),
[official Torch 2.7.1 distributions](https://pytorch.org/get-started/previous-versions/),
[LLGuidance metadata](https://pypi.org/pypi/llguidance/1.9.1/json).

Versioned bitsandbytes documentation supports Python >=3.9, Torch >=2.3,
NF4 on compute capability >=6.0, and Linux CUDA 12.8 builds targeting sm86.
The existing 3070 therefore meets its documented hardware class. WSL has
limited pinned-memory/managed-memory support and incomplete NVML telemetry;
its overhead and Windows desktop GPU use do not increase the card's VRAM.
The existing >=6,144 MiB free-before-load gate, no offload, batch one, NF4 double
quantization, BF16 compute/cache and 512-token chunked prefill must be assessed
afresh. No 8,192-token memory-fit claim is made. [bitsandbytes 0.48.1 guide](https://huggingface.co/docs/bitsandbytes/v0.48.1/installation),
[NVIDIA limitations](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#known-limitations-for-linux-cuda-applications).

| Component | Can remain unchanged | New validation / approvals required |
| --- | --- | --- |
| Qwen checkpoint/tokenizer | Same revision `cdbee75f17c01a7cc42f958dc650907174af0554`, shard/vocabulary/template bytes and hashes | Verify full file/link layout after access/copy; offline resolution and exact token IDs; no redownload or adapter substitution |
| Frozen normalization/retrieval/ranking | Preserve all three serialized files and canonical seals, 101 species/56 provisional identities and their provenance | Verify bytes/seals; keep historical journals and embedded Windows paths unchanged; create separate new runtime lineage |
| Scientific prompts/schemas | Preserve source templates, roles/order, candidate membership and budgets | Reconstruct fresh from S001; compare complete messages/rendered UTF-8, schemas, token arrays, batch order and hashes; no reference-derived corrections |
| Database snapshots | Preserve raw source files and version/hash manifests; frozen candidates need no reretrieval | Validate Linux paths, encodings, SQLite/Chroma/native index readers, encoder/tokenizer versions, query/ranking parity; no silent reindex/update |
| Quantization configuration | NF4, double quantization, BF16, CUDA:0, greedy settings, SDPA, batch/context/output budgets | New kernels may produce different packed weights, arithmetic and memory behavior even with identical settings |
| Exact-ID decoding logic | Retain schema/masking logic, ID membership, independent validator and refusal/repair semantics | New LLGuidance binary/wheel digest, native filename and token/mask parity; adversarial schema/ID/EOS tests |
| Python/native packages | Aim to retain approved versions | Linux wheels and ELF dependencies replace Windows binaries; full import/dependency/regression checks, including libSBML/Antimony |
| GPU/PyTorch/CUDA | Same physical RTX 3070; target same Torch/CUDA versions | Driver mapping, BF16, CUDA libraries, SDPA dispatch, memory peaks, no CPU fallback/offload, fresh operational telemetry |

**Existing implementation cannot run unchanged on Linux.** `local_qwen.py`
checks `sys.platform` against `win32`; decoder verification requires the
Windows wheel hash and `llguidance/_lib.pyd`. `runner.py` and
`prompt10b_identity.py` require the primary `aaaim/Scripts/python.exe` path.
Checkpoint lookup also assumes the current worktree hierarchy. Runtime hashes
are bound into approval contracts and the algorithm manifest. A Linux runtime
manifest, interpreter/path handling and platform-specific native verification
would need explicitly reviewed changes. Preserve these safeguards in equivalent
Linux form; do not remove them just to make a run pass. The repository's
AGENTS.md interpreter requirement also needs an explicit Linux-environment
exception. No such code, manifest or instruction change was made.

Native Linux on the same machine is a further CUDA-supported contingency,
retaining the 3070 but requiring Linux drivers, boot/storage planning and the
same software-portability validation. It is more disruptive than WSL2.
An ordinary desktop VM is not assumed to expose the 3070 to CUDA; no supported
GPU-passthrough arrangement was established. CPU-only or a remote different
GPU would change the approved experimental condition and is not proposed as
equivalent recovery. [NVIDIA Linux support](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html).

## 4. Option comparison and recommendation

Effort below is a planning estimate, not a service commitment or measured result.

| Option | Availability / effort | Security and dependencies | Reproducibility and checks | Administrator / additional approval |
| --- | --- | --- | --- | --- |
| Microsoft Smart App Control artifact review | Supported submission route now; low local preparation effort, unknown review time/outcome | No local package/policy change; external upload of public native file requires consent | Best chance to retain exact bytes; cloud trust is time-dependent. All recovery checks below still required | No admin for submission; **explicit upload approval** and later validation/resume approval required |
| Maintainer-provided trusted signed 5.21.1 build | No available signed artifact identified; maintainer inquiry is supported; delivery effort unknown | Preserve host protection; change libSBML native/wheel digest, signing identity and possibly build/runtime dependencies | New environment fingerprint; verify authenticated origin/signature chain, parser/context parity and full regression | Venv file replacement normally user-level; runtime/toolchain changes may need admin. **Contact and replacement approvals required** |
| Upgrade to PyPI 5.21.2 or 5.22.0 | Available wheels; low installation effort but no demonstrated trust benefit | Inspected binaries unsigned; changes explicit pin and parser behavior | New native hash/version; full parsing, serialization, prompt and regression checks. Not recommended as signing fix | Normally no admin in user venv; **dependency-change approval required** |
| Switch to conda-forge | Compatible Python/architecture builds exist; moderate/high migration effort | All five inspected builds unsigned; introduces Conda dependency/loader management | Different builds even at 5.21.1; broad native ABI/dependency and parity checks. No established benefit for this block | User-level Conda possible; system runtimes may need admin. **New-environment approval required** |
| WSL2 on existing RTX 3070 | Supported CUDA platform; host has no distro. Moderate/high effort, provisionally 1–3 working days for setup/port/validation, excluding blockers | Retains Windows policies; new Linux userland, packages, GPU bridge and security boundary | Preserve scientific assets/config, revalidate all native runtime/prompt/decoder/numerical behavior; no bitwise-equivalence promise | Admin may be needed for features/kernel/driver/reboot; Linux package administration also needed. **Environment, interpreter exception, portability code, validation and inference approvals required** |
| Native Linux on same hardware | Supported CUDA platform; high effort, boot/storage work and full migration | Separate OS/drivers; retain Windows policies when booting Windows | Same validation burden as WSL plus OS/driver differences | OS installation/admin work; **separate migration approval required** |

Recommendation: seek approval for the **unchanged-artifact Smart App Control
review first**, with the prepared evidence. In parallel, only if separately
authorized, ask the libSBML maintainer whether a trusted signed 5.21.1 build
can be supplied. There is no confirmed ready-to-install signed solution in
the inspected channels. Do not upgrade or switch package managers merely in
the hope of different cloud reputation. If review cannot resolve the block and
no signed compatible build becomes available, request a separately scoped
WSL2 preparation/portability plan before any installation.

## 5. Required gates before any eventual formal execution

1. **Preserve lineage.** Retain the original Windows runtime/checkpoint/source
   manifests, frozen parents, prompts and journals; do not overwrite them with
   a Linux or newer-libSBML condition. Record exact wheels/native digests,
   signatures, OS/kernel/driver/CUDA and any trust-review result. Obtain approval
   for every proposed runtime/code difference before installing or modifying it.
2. **Native recovery and dependencies.** Under a separately approved validation
   scope, verify real libSBML/Antimony imports, versions, resolved paths and full
   dependency compatibility. Parse S001 afresh: 101 species, 94 reactions,
   stable IDs/names/order, compartments, assignments/rules, stoichiometry and
   annotations. Compare model-derived context and serialization; stop on drift.
3. **Frozen and source parity.** Recheck all three canonical seals and byte
   hashes, source SBML/Antimony, checkpoint/template, database/encoder snapshots
   and algorithm manifests. Never rerun retrieval or normalization to make a
   changed runtime match; preserve original retrieval ranks and selection origins.
4. **Prompt/decoder parity and regression.** Run the complete applicable staged
   suite, including Prompt 10B tests; exercise exact-ID masks, schema rejection,
   EOS/completion, invalid IDs, semantic repair and abstention handling. Fresh
   production preflight must rebuild S001 context rather than reuse archived
   prompts. Require full message/schema/token parity, 10 deterministic cases,
   46 modeled units, nine five-unit batches plus one singleton, and maximum
   combined budget 7,323 within 8,192 with 4,096 output reserve. Do not treat
   the historical tokenizer-only sizing as a fresh preflight.
5. **Numerical/operational validation, only when approved.** Same checkpoints,
   seeds and greedy decoding do not guarantee cross-platform bitwise results.
   Predefine comparison criteria before any model-based probes; capture
   quantization/kernel/SDPA choices, output-token differences, VRAM, latency,
   OOM/stop behavior and exact-ID compliance. Do not tune against evaluation
   references or relax checks after observing differences. [PyTorch 2.7 reproducibility](https://docs.pytorch.org/docs/2.7/notes/randomness.html).
6. **Separate execution approval.** This investigation authorizes neither those
   future inference probes nor formal Prompt 10B execution. A changed runtime
   needs a new explicit contract; do not reuse Windows approval fingerprints.
   Keep the one-semantic-repair/zero-backend-retry limits and original logical
   budgets unless explicitly amended. Stop before qualifiers/reaction inference.

The primary scientific condition remains S001-derived information and AAAIM
predictions only. Preserve reference isolation; no manually reviewed identities,
ground-truth substitution or automatic top-ranked-candidate handoff is introduced.

## Verification and remaining uncertainty

The metadata-only frozen-input/runtime check passed again: all three parent
files and canonical seals match, population remains 101/56 (45 Qwen-origin and
11 single-candidate bypass), S001 hashes are unchanged, and installed pinned
package versions still match. Direct artifact inspection did not execute any
extension. No production preflight, regression suite or model inference was
run under this investigation-only authorization.

[Consistency verification](verification.json) passed for all eight native
digests/signature records, installed/PyPI equality and protected tracked paths
relative to `e3bea6e`. The submission draft is 1,643 characters. Evidence JSON
bytes are preserved by local Git attributes; distribution archives are ignored.

Unresolved: whether Microsoft will resolve the existing trust block; whether
maintainers can supply a signed compatible build; every possible historical
or inaccessible channel artifact; native/GPU/dependency behavior under Linux;
and exact numerical parity after any platform/build change. The signed-build
conclusion is scoped to the identified and inspected current artifacts, not a
proof that no private or future build can exist. **Remediation remains unimplemented;
inference remains stopped pending explicit approval.**
