# Proposed Microsoft Smart App Control submission — NOT SENT

Approval must authorize uploading the public extension to Microsoft and identify
the submitting account/contact. Do not attach scientific files or credentials.
Portal: https://www.microsoft.com/en-us/wdsi/filesubmission
Product: **Smart App Control**, not Defender Antivirus or SmartScreen.

Proposed additional information (under 1,900 characters):

> Please investigate a Smart App Control trust/signing block affecting the official python-libsbml 5.21.1 CPython 3.12 Windows x86-64 extension. No malware detection name is known; this request concerns a Code Integrity enforcement block, not an asserted antivirus false positive.
>
> File: _libsbml.cp312-win_amd64.pyd; size 20,258,304 bytes. SHA-256 flat hash: 15f32998ec7285320b06d031be7586f969a78a22b2d5ede1161401e3837dd62a.
>
> Official distribution: https://pypi.org/project/python-libsbml/5.21.1/ ; wheel python_libsbml-5.21.1-cp312-cp312-win_amd64.whl, SHA-256 84101a40c11a45c996c274a042454600b205d663d48c5a58ee327565e20c890e. The installed extension matches the extension from this hash-verified wheel byte for byte. Authenticode status is NotSigned; PE certificate table empty.
>
> Python 3.12.10 AMD64; Windows build 26300.9974, display version 26H2. Import fails with WinError 4551 (0x800711c7), including in ordinary PowerShell. CodeIntegrity/Operational event 3077 record 3008 at 2026-12-05T03:50:56.5740345Z identifies VerifiedAndReputableDesktop, policy GUID {0283ac0f-fff1-49ae-ada1-8a933130cad6}; status 0xc0e90002. Correlated event 3089 record 3007 reports zero signatures. The active policy is Windows-managed. No policy changes, exceptions or protection disabling were attempted.
>
> This blocks SBML parsing in a research annotation pipeline; inference is paused. Can this exact public artifact be reviewed for an incorrect trust-based block while retaining its bytes and Smart App Control protections? If unsigned-file trust cannot be resolved through this process, please advise the supported path. We are not requesting a policy bypass.

Use only the exact native file whose digest is shown. If the current portal
requires a detection name or category unsuitable for a trust-only block, request
support clarification rather than inventing a detection. Feedback Hub's
Security and Privacy / Smart App Control category is a documented additional
feedback route, not an allowlist. A favorable malware-analysis result does not
by itself establish that Smart App Control will authorize loading.
