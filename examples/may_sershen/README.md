# May–Sershen

This kinetic model describes how oxygen availability affects the metabolism of
*Mycobacterium tuberculosis* during latency. [May and Sershen, IEEE Transactions on Biomedical Engineering (2016)](https://doi.org/10.1109/TBME.2016.2605701)

`MaySershenTBME2016.xml` is the original, unannotated model received for the AAAIM
case study. It is copied byte-for-byte from [the pinned AAAIM results revision](https://github.com/janisshin/AAAIM/blob/ddcdf510e2a15601f1cf681d1bd0a601bc556e15/benchmark/case_studies/may_sershen_final_local/MaySershenTBME2016.xml).
The case-study revision identifies the received file. The author-side SBML
revision is unknown.

- File size is 2,112,214 bytes.
- SHA-256 is `af6d605c2c4e03a67b3257fdb35a466e1439414ec6b0478233a7bb5826e3b242`.
- The AAAIM maintainer confirmed permission to redistribute this exact XML.
  No third-party license is asserted for the model.

## Run the example

Install AAAIM's dependencies as described in the [root README](../../README.md#installation).
Set `OPENAI_API_KEY` in your shell or in the repository's `.env` file for the
default OpenAI model, `gpt-4o-mini`. For OpenRouter, set `OPENROUTER_API_KEY` and
pass `--llm-model openrouter/free` or another supported `openrouter/...` model.

From the repository root, run:

```bash
python examples/may_sershen/annotate.py
```

You can pass an alternative SBML path as the first argument. Relative paths you
supply are resolved from your working directory. The bundled input and output
directory are resolved from the script's location.

The script requests ChEBI recommendations for up to five species using the
chemical workflow. Recommendations are written to
`results/recommendations_species.csv`. Each successful run replaces that CSV.
The input SBML is read as supplied. See the [grounded reaction example](../grounded_reactions.py)
and its [setup instructions](../../README.md#reaction-annotation) for reaction annotation.
