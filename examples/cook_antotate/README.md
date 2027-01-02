# Cook–Antotate

This kinetic model describes metabolite dynamics in a crude *Escherichia coli*
cell lysate used to demonstrate a model curation and dissemination workflow.
[Cook et al., PLOS Computational Biology (2026)](https://doi.org/10.1371/journal.pcbi.1014227)

`S001_unannotated.sbml` is the existing SBML export of the published unannotated
Antimony supplement S001. The authors are Margaret Cook, Stella Anastasakis,
Adel Heydarabadipour, Janis Shin, Diego Alba Burbano, James M. Carothers, and
Herbert M. Sauro. The supplement is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Published S001 supplement](https://doi.org/10.1371/journal.pcbi.1014227.s001)

Antimony 3.1.3 previously converted S001 from Antimony to SBML. This example
reuses that existing export byte-for-byte. The [conversion record](https://github.com/janisshin/AAAIM/blob/08ce265162c70920047863dfc9b5858be8904510/benchmark/cook_antotate/metadata_audit/phase1_report.md)
records its source and structural checks.

- File size is 646,808 bytes.
- SHA-256 is `9d2369c316b64721f40579e0a3bf068a63d64376fc0653bb99e1778c6c25b5ff`.

## Run the example

Install AAAIM's dependencies as described in the [root README](../../README.md#installation).
Set `OPENAI_API_KEY` in your shell or in the repository's `.env` file for the
default OpenAI model, `gpt-4o-mini`. For OpenRouter, set `OPENROUTER_API_KEY` and
pass `--llm-model openrouter/free` or another supported `openrouter/...` model.

From the repository root, run:

```bash
python examples/cook_antotate/annotate.py
```

You can pass an alternative SBML path as the first argument. Relative paths you
supply are resolved from your working directory. The bundled input and output
directory are resolved from the script's location.

The script requests ChEBI recommendations for up to five species using the
chemical workflow. Recommendations are written to
`results/recommendations_species.csv`. Each successful run replaces that CSV.
The input SBML is read as supplied. See the [grounded reaction example](../grounded_reactions.py)
and its [setup instructions](../../README.md#reaction-annotation) for reaction annotation.
