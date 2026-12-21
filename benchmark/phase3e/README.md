# Phase 3E integration archive

This archive descends from the complete feature at
`b56ce477dc0af8855962a00bd80ddc0a7f8f4d41`. The [file audit](file_disposition.md)
accounts for the full change set. [Checksums](archive_checksums.json) map
original paths and Git blob hashes to their archival locations.

- [Reports](reports) preserve the plan, decision records, verification
  methodology, and roadmap. Original internal links and commands refer to
  their historical checkout layout.
- [Manifests](manifests) and [verification records](verification) hold the
  frozen inputs, resources, eligibility, and parity results.
- [Requests](requests) preserves the two original compressed plans for the
  historical 44-request study. Its manifest is `may_local_manifest.json`.
  The final 42-request experiment has a separate `reg002_may_local_manifest.json`
  and preflight. Its raw journals, exact revised requests and scientific results
  remain in the [final case-study publication](https://github.com/janisshin/AAAIM/tree/afbddd125567ae853b1993e44fd4ab42c5817940/benchmark/case_studies/may_sershen_final_local).
- [Scripts](scripts) retains the three offline research tools. The replay
  helper's repository locator was adjusted for the relocation. The original
  44-request replay belongs to the historical integration commit `2ca3097`.
  The REG-002 preflight requires the previous publication at `ddcdf51`.
  Use the cited revision and archived resources to reproduce a historical
  check. These scripts are outside the production runtime and CI.

The original report bytes and scientific files are preserved. The archive's
Git attributes disable newline normalization so the recorded hashes remain
stable on checkout. The source file attributes are also recorded in
`reports/source.gitattributes`.
