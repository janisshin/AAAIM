# Administrator read-only policy identification

Follow-up: [Prompt 10B-R2](remediation_options/report.md) directly inspected
eight distribution artifacts, confirmed their unsigned status and documented
the supported Microsoft Smart App Control review route and WSL2 contingency.
No remediation or inference followed this diagnostic.

December 4, 2026, America/Los_Angeles. Inventory captured at
2026-12-05T04:56:59.1708148Z (December 4, 8:56 PM PST).

**Confirmed blocker: Smart App Control's `VerifiedAndReputableDesktop` base
policy, `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`.** Administrator-token
verification was true; `CiTool.exe -lp -json` returned exit code 0 and
OperationResult 0. No inference, import retry, package/environment change,
policy mutation, exception, refresh, removal, replacement or disabling occurred.
Writes were limited to repository diagnostic evidence/documentation.

## Execution and evidence

An out-of-sandbox query still returned `0x80070005`; that context alone did
not supply Windows administrator rights. An explicit UAC `RunAs` invocation
was then used under the user's approval. The first `-File` launch produced no
inventory and exited; its reason was not captured. The successful launch ran
the same reviewed diagnostic commands as an encoded PowerShell command,
with an explicit evidence-directory path. No execution-policy setting was
changed and no `ExecutionPolicy Bypass` argument was used. The diagnostic
itself verifies its administrator token before querying CiTool.

Evidence files:

- `inspect_policies.ps1`: read-only inventory command and token verification.
- `policy_inventory.json`: complete CiTool inventory, versions, base IDs and options.
- `collect_policy_events.ps1`: bounded, read-only event collection.
- `code_integrity_policy_events.json`: 47 selected records, including 40
  libSBML block/signature records and seven recent policy activations.
  Event-data fields, UTC times, record IDs and correlation IDs are preserved;
  machine name and user SID from the event System section are omitted.

## Policies currently active

All 15 enumerated policies have `IsSystemPolicy` and `IsSignedPolicy` true.
Fourteen have `IsOnDisk` true; the active Microsoft Windows Driver Policy
reports `IsOnDisk` false. Disk presence is separate from activation.
Seven have `IsEnforced` and `IsAuthorized` true:

| Friendly name | Policy GUID | VersionString | Mode / relationship |
| --- | --- | --- | --- |
| VerifiedAndReputableDesktop | `0283ac0f-fff1-49ae-ada1-8a933130cad6` | 0.0.0.0 | Blocking UMCI base; Smart App Control |
| VerifiedAndReputableDesktopFlightSupplemental | `1678656c-05ef-481f-bc5b-ebd8c991502d` | 0.0.0.0 | Supplemental to the preceding base |
| Microsoft Windows Cross Certificates for Code Integrity Exceptions Audit Policy | `784c4414-79f4-4c32-a6a5-f0fb42a51d0d` | 10.29611.0.0 | Active **audit** mode |
| Microsoft Windows Cross Certificates for Code Integrity Exceptions Policy | `8f9cb695-5d48-48d6-a329-7202b44607e3` | 10.29611.0.0 | Active, no audit option |
| Microsoft Windows Driver Policy | `d2bda982-ccf6-4344-ac5b-0b44427b6816` | 10.0.29545.0 | Active, no audit option |
| Microsoft Windows Virtualization Based Security Policy | `a072029f-588b-4b5e-b7f9-05aad67df687` | 10.0.29663.0 | Active, no audit option |
| Microsoft Windows Endpoint Security Policy | `60fd87f8-4593-44a0-91b0-2e0da022f248` | 10.0.29526.0 | Active UMCI, no audit option |

CiTool's `IsEnforced` reports activation. It does not override an explicit
`Enabled:Audit Mode` option. No libSBML blocking record in the collected
subset attributes the failure to the other six active policies. Their presence
does not prove they would all permit the extension if the current block were resolved.

The remaining eight policies have both `IsEnforced` and `IsAuthorized` false:

| Friendly name | Policy GUID |
| --- | --- |
| VerifiedAndReputableDesktopEvaluation | `1283ac0f-fff1-49ae-ada1-8a933130cad6` |
| VerifiedAndReputableDesktopEvaluationFlightSupplemental | `2678656c-05ef-481f-bc5b-ebd8c991502d` |
| VerifiedAndReputableDesktopTestSupplemental | `0939ed82-bfd5-4d32-b58e-d31d3c49715a` |
| VerifiedAndReputableDesktopEvaluationTestSupplemental | `1939ed82-bfd5-4d32-b58e-d31d3c49715a` |
| WindowsE_Lockdown_Policy | `82443e1e-8a39-4b4a-96a8-f40ddc00b9f3` |
| WindowsE_Lockdown_Test_Policy_Supplemental | `cdd5cb55-db68-4d71-aa38-3df2b6473a52` |
| WindowsE_Lockdown_Flight_Policy_Supplemental | `5dac656c-21ad-4a02-ab49-649917162e70` |
| Windows10S_Lockdown_Policy_Supplementable | `5951a96a-e0b5-4d3d-8fb8-3e5b61030784` |

## Direct attribution to libSBML

Provider/channel: `Microsoft-Windows-CodeIntegrity/Operational`.

| Record | Event | UTC timestamp | Evidence |
| --- | --- | --- | --- |
| 2953 | 3099 | December 4, 2026, approximately 22:19:01Z | Successful activation of blocking base; status 0x0; friendly policy ID `27555.1000.240208` |
| 2959 | 3099 | December 4, 2026, approximately 22:19:01Z | Flight supplemental activation, status 0x0 |
| 3001 / 3003 | 3033 / 3077 | December 5, 2026, approximately 03:41:31Z | Exact native extension; 3077 names blocking base policy |
| 3006 | 3033 | December 5, 2026, approximately 03:50:56Z | Native extension failed signing-level requirements |
| 3007 | 3089 | 2026-12-05T03:50:56.5160550Z | Correlated signature evidence: TotalSignatureCount 0, publisher/issuer Unknown |
| 3008 | 3077 | 2026-12-05T03:50:56.5740345Z | Enforcement block, exact filename, policy GUID/name/hash |

Record 3008 identifies:

- File: primary `aaaim/Lib/site-packages/libsbml/_libsbml.cp312-win_amd64.pyd`.
- Process: recorded base `Python312/python.exe`, consistent with this venv.
- `PolicyName`: VerifiedAndReputableDesktop.
- `PolicyGUID`: `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`.
- `PolicyID` event field (friendly/version-like identifier): `27555.1000.240208`.
  This differs from the inventory's GUID-shaped PolicyID field; neither is replaced.
- PolicyHash: `2668895A5B233A80432D00D67251D7B7F52686A3FB13780F4B242C5A1F937A01`.
- Requested/validated signing levels: 2 / 1; status `0xc0e90002`.
- SHA256 Flat Hash: `15F32998EC7285320B06D031BE7586F969A78A22B2D5EDE1161401E3837DD62A`,
  identical to the prior installed-native SHA-256 and installed RECORD.
- SHA256 Hash (Authenticode): `315D96EC2D7164595F137917164E65C7F87AEEE3BB6DC4CCF4C746EA5790AAFD`.
  This hash uses different semantics from the flat file hash.
- Correlation ActivityID: `{76b3660f-843d-000c-7c07-d0763d84dd01}`,
  shared with signature record 3007 and signing-level record 3006.

The inventory, activation, enforcement and correlated unsigned-file evidence
establish this policy as a direct cause of the observed import failure.
The reason reputation/trust changed relative to earlier successful stages is
not established. Activation at the recorded time is not proof that this policy
was newly installed or newly enabled then. No fresh native import was attempted.
No cloud verdict, malware finding or independent package-source authentication
was obtained. This is a bounded diagnostic, not an audit of every native dependency.

## Remediation options for a later approval

| Option | Recommendation and limits | Reproducibility implications |
| --- | --- | --- |
| Maintainer/vendor review and a trusted, signed compatible libSBML build | Preferred investigation. Ask the software maintainer/security owner about a verified, policy-compatible artifact; availability is **not established**. No contact, download or install was performed. | A signed/rebuilt binary has a new digest even at the same package version. Pin source/wheel/native digests, compiler/build provenance, signatures and dependencies; require explicit environment-change approval and complete validation. Do not claim byte equivalence. |
| Security-owner/Microsoft review of the exact blocked artifact and reputation | Can investigate a legitimate-file trust issue while retaining the current binary. No submission or external file upload was made; no outcome or timing is guaranteed. | Retaining the same bytes minimizes runtime drift, but cloud reputation and OS trust state are external, time-varying dependencies. Record policy/version/hash, OS state and time, then validate fresh imports and production context after approval. |
| Separately approved research host or VM with an appropriate managed execution policy | Contingency if a compatible trusted build cannot be obtained. Not authorized or created. Requires a separate environment/runtime decision, especially for GPU/NF4 execution. | New OS/hardware/drivers/security context can affect native loading and numerical execution. Pin and compare the full runtime, checkpoint, frozen inputs and prompt/schema hashes; fresh regression and preflight are mandatory. Existing environment cannot be silently substituted. |
| Same-version reinstall | Not supported as a fix by current evidence: installed bytes match RECORD and remain unsigned. | Identical bytes may remain blocked; different wheel/build bytes introduce drift. Version equality alone is inadequate. |
| Policy removal/disabling, replacement, broad trust exceptions, or local signing | Not recommended as this recovery's next step. These are Windows-managed policies; no individual-app bypass is offered by Smart App Control's documented user interface. No such action is authorized. | Changes security context; signing also changes native bytes and provenance. Would require a separate security-owner decision and experimental review; do not treat it as unchanged recovery. |

The next decision is which remediation investigation, if any, the user approves.
**Inference remains stopped and all remediation awaits further approval.**
Frozen scientific artifacts are retained. After any approved recovery, verify
native loading, S001 parsing, complete runtime/frozen-input fingerprints, full
staged regression and fresh production preflight before requesting permission
to resume; this diagnostic approval does not authorize execution.

Read-only metadata verification with the required primary `aaaim` interpreter
passed: package versions still match the runtime manifest, all three frozen
parent byte hashes and canonical seals match, and S001 hashes are unchanged.
Evidence consistency checks passed for inventory counts/flags, activation and
block policy hashes, ActivityID correlation, native flat hash and record counts.
`git diff --check` passed. No native loading, model loading, production preflight
or regression suite was run under this diagnostic-only approval.

## Primary documentation consulted

- [Microsoft CiTool commands](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/citool-commands): inventory fields and activation semantics.
- [Microsoft inbox App Control policies](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/inbox-appcontrol-policies): exact Smart App Control GUID/name, Windows-managed ownership and supported management boundaries.
- [Microsoft troubleshooting guide](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/appcontrol-debugging-and-troubleshooting): 3077 policy attribution, flat/Authenticode hashes and ActivityID signature correlation.
- [Smart App Control overview](https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/overview): reputation/signature requirements in enforcement mode.
- [Microsoft Smart App Control FAQ](https://support.microsoft.com/en-gb/windows/security/threat-malware-protection/smart-app-control-frequently-asked-questions): individual-app exception limitation and recommendation to contact the developer about signing.
