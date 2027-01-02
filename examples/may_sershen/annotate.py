"""Generate a small set of ChEBI recommendations for this example."""

import argparse
import os
from pathlib import Path
import sys


def main() -> None:
    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path,
                        default=example_dir / "MaySershenTBME2016.xml",
                        help="Optional path to an alternative SBML model")
    parser.add_argument("--llm-model", default="gpt-4o-mini",
                        help="OpenAI gpt model or OpenRouter model (openrouter/...)")
    args = parser.parse_args()

    model = args.model.expanduser().resolve()
    if not model.is_file():
        parser.error(f"SBML file not found: {model}")

    if args.llm_model.startswith("gpt"):
        api_key = "OPENAI_API_KEY"
    elif args.llm_model.startswith("openrouter/") and args.llm_model != "openrouter/":
        api_key = "OPENROUTER_API_KEY"
    else:
        parser.error("--llm-model must name an OpenAI gpt model or start with openrouter/")

    from dotenv import load_dotenv

    load_dotenv(repo_root / ".env")
    if not os.getenv(api_key, "").strip():
        parser.error(f"Set {api_key} in your environment or the repository's .env file")

    results_dir = example_dir / "results"
    output = results_dir / "recommendations_species.csv"
    if output.exists() and output.samefile(model):
        parser.error(f"The input model is also the output file: {output}")

    sys.path.insert(0, str(repo_root))
    from core import annotate_model

    results_dir.mkdir(exist_ok=True)
    annotate_model(
        model_file=str(model),
        annotate="species",
        entity_type="chemical",
        database="chebi",
        max_entities=5,
        llm_model=args.llm_model,
        save_to=str(results_dir / "recommendations"),
    )


if __name__ == "__main__":
    main()
