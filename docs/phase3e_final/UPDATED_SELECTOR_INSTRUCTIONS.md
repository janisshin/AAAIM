# Updated grounded selector instructions

At `8a93abc721f1a7c189af397a84f51a16f9268cc2`, the existing production instruction is
extended with exactly one space and the following text.

> Abstain if the target represents an artificial sink, demand, exchange, or bookkeeping reaction rather than a specific biochemical transformation. This includes reactions that represent unspecified consumption or production of a species using artificial placeholder participants.

The existing prefix still requires use of supplied TARGET and EVIDENCE only,
selection of offered candidates with consistent rank and support, and
abstention when evidence is insufficient. The production JSON instruction
still specifies the existing null/empty selection fields for abstention.
The JSON schema and semantic response validator are unchanged.

Qwen uses the revised production instruction with the same positional JSON
grammar and original schema. MetaboLLM appends the same biological text to
its historical MCQA instruction, with unchanged A–J mapping and K abstention.
It uses the existing MCQA parser, without adding a JSON contract. Offline
grammar and letter-mapping probes used the retained candidate sets.

The full request digest and provider cache key bind the complete request,
including instructions. The new suffix changed both for every retained May
reaction in the local SDK capture. Both local prompt token sequences and
request digests changed for all 21 retained reactions per model. The
historical journals and request freezes remain bound to the old identities.
No historical response was used to validate biological behavior under the
revised instructions.
