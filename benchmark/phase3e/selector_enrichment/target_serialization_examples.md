# Complete TARGET and EVIDENCE examples

These examples are copies of the frozen wire body. No reference labels are embedded.

## v3 / S0 / repeat 1

~~~json
{
  "input": "TARGET\n{\"query\": \"Equation: ICIT <=> AKG\\nParticipants: ICIT [species=ICIT; ChEBI=CHEBI:30887]; AKG [species=AKG; ChEBI=CHEBI:16810]\"}\nEVIDENCE\n[{\"bm25_rank\": 1, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.1  With NAD+ or NADP+ as acceptor\\n1.1.1.42\\nR00267  Isocitrate + NADP+ <=> 2-Oxoglutarate + CO2 + NADPH + H+\\nOverall reaction [br08210.html]\\nCarbon fixation\\nR00267\", \"definition\": \"Isocitrate + NADP+ <=> 2-Oxoglutarate + CO2 + NADPH + H+\", \"enzyme\": \"1.1.1.42\", \"equation\": \"C00311 + C00006 <=> C00026 + C00011 + C00005 + C00080\", \"evidence_id\": \"E01\", \"fused_rank\": 1, \"fused_score\": 0.031544957774, \"kegg_id\": \"R00267\", \"name\": \"isocitrate:NADP+ oxidoreductase (decarboxylating)\", \"rclass\": \"RC00001  C00005_C00006\\nRC00114  C00026_C00311\\nRC02801  C00011_C00311\", \"trained_biencoder_rank\": 6}, {\"bm25_rank\": 6, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.42\\nR02199  L-Isoleucine + 2-Oxoglutarate <=> (S)-3-Methyl-2-oxopentanoic acid + L-Glutamate\", \"definition\": \"L-Isoleucine + 2-Oxoglutarate <=> (S)-3-Methyl-2-oxopentanoic acid + L-Glutamate\", \"enzyme\": \"2.6.1.42\", \"equation\": \"C00407 + C00026 <=> C00671 + C00025\", \"evidence_id\": \"E02\", \"fused_rank\": 2, \"fused_score\": 0.031544957774, \"kegg_id\": \"R02199\", \"name\": \"L-isoleucine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026\\nRC00036  C00407_C00671\", \"trained_biencoder_rank\": 1}, {\"bm25_rank\": 7, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.6\\nR01214  L-Valine + 2-Oxoglutarate <=> 3-Methyl-2-oxobutanoic acid + L-Glutamate\\n2.6.1.42\\nR01214  L-Valine + 2-Oxoglutarate <=> 3-Methyl-2-oxobutanoic acid + L-Glutamate\", \"definition\": \"L-Valine + 2-Oxoglutarate <=> 3-Methyl-2-oxobutanoic acid + L-Glutamate\", \"enzyme\": \"2.6.1.6         2.6.1.42\", \"equation\": \"C00183 + C00026 <=> C00141 + C00025\", \"evidence_id\": \"E03\", \"fused_rank\": 3, \"fused_score\": 0.031054405392, \"kegg_id\": \"R01214\", \"name\": \"L-valine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026\\nRC00036  C00141_C00183\", \"trained_biencoder_rank\": 2}, {\"bm25_rank\": 5, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.42\\nR10991  (S)-2-Aminobutanoate + 2-Oxoglutarate <=> 2-Oxobutanoate + L-Glutamate\", \"definition\": \"(S)-2-Aminobutanoate + 2-Oxoglutarate <=> 2-Oxobutanoate + L-Glutamate\", \"enzyme\": \"2.6.1.42\", \"equation\": \"C02356 + C00026 <=> C00109 + C00025\", \"evidence_id\": \"E04\", \"fused_rank\": 4, \"fused_score\": 0.030090497738, \"kegg_id\": \"R10991\", \"name\": \"2-aminobutanoate:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026  C00109_C02356\", \"trained_biencoder_rank\": 8}, {\"bm25_rank\": 4, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.1  With NAD+ or NADP+ as acceptor\\n1.1.1.41\\nR00709  Isocitrate + NAD+ <=> 2-Oxoglutarate + CO2 + NADH + H+\\n1.1.1.286\\nR00709  Isocitrate + NAD+ <=> 2-Oxoglutarate + CO2 + NADH + H+\", \"definition\": \"Isocitrate + NAD+ <=> 2-Oxoglutarate + CO2 + NADH + H+\", \"enzyme\": \"1.1.1.41        1.1.1.286\", \"equation\": \"C00311 + C00003 <=> C00026 + C00011 + C00004 + C00080\", \"evidence_id\": \"E05\", \"fused_rank\": 5, \"fused_score\": 0.029323630137, \"kegg_id\": \"R00709\", \"name\": \"isocitrate:NAD+ oxidoreductase (decarboxylating)\", \"rclass\": \"RC00001  C00003_C00004\\nRC00114  C00026_C00311\\nRC02801  C00011_C00311\", \"trained_biencoder_rank\": 13}, {\"bm25_rank\": 13, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.99  With unknown physiological acceptors\\n1.1.99.2\\nR00298  (S)-2-Hydroxyglutarate + Acceptor <=> 2-Oxoglutarate + Reduced acceptor\\nIUBMB reaction hierarchy [BR:br08202]\\n1. Oxidoreductase reactions\\n1.1.99.2\\nR00298  Acceptor <=> Reduced acceptor\", \"definition\": \"(S)-2-Hydroxyglutarate + Acceptor <=> 2-Oxoglutarate + Reduced acceptor\", \"enzyme\": \"1.1.99.2\", \"equation\": \"C03196 + C00028 <=> C00026 + C00030\", \"evidence_id\": \"E06\", \"fused_rank\": 6, \"fused_score\": 0.024809741248, \"kegg_id\": \"R00298\", \"name\": \"(S)-2-hydroxyglutarate:acceptor 2-oxidoreductase\", \"rclass\": \"RC00031  C00026_C03196\", \"trained_biencoder_rank\": 30}, {\"bm25_rank\": 8, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.6\\nR01090  L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\\n2.6.1.42\\nR01090  L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\\n2.6.1.67\\nR01090  L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\", \"definition\": \"L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\", \"enzyme\": \"2.6.1.6         2.6.1.42        2.6.1.67\", \"equation\": \"C00123 + C00026 <=> C00233 + C00025\", \"evidence_id\": \"E07\", \"fused_rank\": 7, \"fused_score\": 0.023965141612, \"kegg_id\": \"R01090\", \"name\": \"L-leucine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026  C00123_C00233\", \"trained_biencoder_rank\": 48}, {\"bm25_rank\": 3, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.1  With NAD+ or NADP+ as acceptor\\n1.1.1.42\\nR00268  Oxalosuccinate <=> 2-Oxoglutarate + CO2\", \"definition\": \"Oxalosuccinate <=> 2-Oxoglutarate + CO2\", \"enzyme\": \"1.1.1.42\", \"equation\": \"C05379 <=> C00026 + C00011\", \"evidence_id\": \"E08\", \"fused_rank\": 8, \"fused_score\": 0.023747031621, \"kegg_id\": \"R00268\", \"name\": \"oxalosuccinate carboxy-lyase (2-oxoglutarate-forming)\", \"rclass\": \"RC00626  C00026_C05379\", \"trained_biencoder_rank\": 67}, {\"bm25_rank\": 41, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.1\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\n2.6.1.5\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\n2.6.1.9\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\n2.6.1.57\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\nIUBMB reaction hierarchy [BR:br08202]\\n2. Transferase reactions\\n2.6.1.57\\nR03120  Aromatic amino acid <=> Aromatic oxo acid\\nR00694  L-Phenylalanine <=> Phenylpyruvate\", \"definition\": \"L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\", \"enzyme\": \"2.6.1.1         2.6.1.5         2.6.1.9         2.6.1.57\", \"equation\": \"C00079 + C00026 <=> C00166 + C00025\", \"evidence_id\": \"E09\", \"fused_rank\": 9, \"fused_score\": 0.022888003086, \"kegg_id\": \"R00694\", \"name\": \"L-phenylalanine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026  C00079_C00166\", \"trained_biencoder_rank\": 17}, {\"bm25_rank\": 24, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.-  Acting on the CH-OH group of donors\\n1.1.-.-\\nR13036  (R)-2-Hydroxyglutarate <=> 2-Oxoglutarate\", \"definition\": \"(R)-2-Hydroxyglutarate <=> 2-Oxoglutarate\", \"enzyme\": \"1.1.-.-\", \"equation\": \"C01087 <=> C00026\", \"evidence_id\": \"E10\", \"fused_rank\": 10, \"fused_score\": 0.021904761905, \"kegg_id\": \"R13036\", \"name\": \"\", \"rclass\": \"RC00031  C00026_C01087\", \"trained_biencoder_rank\": 40}]",
  "instructions": "You annotate one biochemical reaction using only the supplied TARGET and EVIDENCE records. Do not use recalled knowledge, external tools, web search, or identifiers absent from EVIDENCE. If you answer, predicted_kegg_id must be the kegg_id at selected_evidence_rank, and supporting_evidence_ids must name one or more supplied evidence_id values including that selected record. If the evidence is insufficient, abstain. Return only the required structured response.",
  "max_output_tokens": 2048,
  "model": "gpt-6.1-terra",
  "reasoning": {
    "effort": "low"
  },
  "store": false,
  "text": {
    "format": {
      "type": "json_schema",
      "strict": true,
      "name": "GroundedAnnotation",
      "schema": {
        "additionalProperties": false,
        "description": "Strict provider schema; semantic evidence rules are checked afterward.",
        "properties": {
          "abstain": {
            "title": "Abstain",
            "type": "boolean"
          },
          "predicted_kegg_id": {
            "anyOf": [
              {
                "pattern": "^R[0-9]{5}$",
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "title": "Predicted Kegg Id"
          },
          "selected_evidence_rank": {
            "anyOf": [
              {
                "maximum": 10,
                "minimum": 1,
                "type": "integer"
              },
              {
                "type": "null"
              }
            ],
            "title": "Selected Evidence Rank"
          },
          "supporting_evidence_ids": {
            "items": {
              "type": "string"
            },
            "maxItems": 10,
            "title": "Supporting Evidence Ids",
            "type": "array"
          },
          "confidence": {
            "maximum": 1,
            "minimum": 0,
            "title": "Confidence",
            "type": "number"
          },
          "reasoning_summary": {
            "title": "Reasoning Summary",
            "type": "string"
          },
          "abstention_reason": {
            "anyOf": [
              {
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "title": "Abstention Reason"
          }
        },
        "required": [
          "abstain",
          "predicted_kegg_id",
          "selected_evidence_rank",
          "supporting_evidence_ids",
          "confidence",
          "reasoning_summary",
          "abstention_reason"
        ],
        "title": "GroundedAnnotation",
        "type": "object"
      }
    }
  },
  "tools": [],
  "service_tier": "default"
}
~~~

## v3 / S4 / repeat 1

~~~json
{
  "input": "TARGET\n{\"query\": \"Equation: ICIT <=> AKG\\nParticipants: ICIT [species=ICIT]; AKG [species=AKG]\\nCanonical names from supplied species annotations\\n[{\\\"name\\\":\\\"2-oxoglutarate(2-)\\\",\\\"species\\\":\\\"AKG\\\"},{\\\"name\\\":\\\"isocitric acid\\\",\\\"species\\\":\\\"ICIT\\\"}]\\nReaction-associated EC support (historical origin unverified)\\n[{\\\"association\\\":\\\"modifier\\\",\\\"ec\\\":\\\"1.1.1.42\\\",\\\"source\\\":\\\"SBML associated species identifier\\\",\\\"species\\\":\\\"EC1p1p1p42_1\\\"}]\"}\nEVIDENCE\n[{\"bm25_rank\": 1, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.1  With NAD+ or NADP+ as acceptor\\n1.1.1.42\\nR00267  Isocitrate + NADP+ <=> 2-Oxoglutarate + CO2 + NADPH + H+\\nOverall reaction [br08210.html]\\nCarbon fixation\\nR00267\", \"definition\": \"Isocitrate + NADP+ <=> 2-Oxoglutarate + CO2 + NADPH + H+\", \"enzyme\": \"1.1.1.42\", \"equation\": \"C00311 + C00006 <=> C00026 + C00011 + C00005 + C00080\", \"evidence_id\": \"E01\", \"fused_rank\": 1, \"fused_score\": 0.031544957774, \"kegg_id\": \"R00267\", \"name\": \"isocitrate:NADP+ oxidoreductase (decarboxylating)\", \"rclass\": \"RC00001  C00005_C00006\\nRC00114  C00026_C00311\\nRC02801  C00011_C00311\", \"trained_biencoder_rank\": 6}, {\"bm25_rank\": 6, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.42\\nR02199  L-Isoleucine + 2-Oxoglutarate <=> (S)-3-Methyl-2-oxopentanoic acid + L-Glutamate\", \"definition\": \"L-Isoleucine + 2-Oxoglutarate <=> (S)-3-Methyl-2-oxopentanoic acid + L-Glutamate\", \"enzyme\": \"2.6.1.42\", \"equation\": \"C00407 + C00026 <=> C00671 + C00025\", \"evidence_id\": \"E02\", \"fused_rank\": 2, \"fused_score\": 0.031544957774, \"kegg_id\": \"R02199\", \"name\": \"L-isoleucine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026\\nRC00036  C00407_C00671\", \"trained_biencoder_rank\": 1}, {\"bm25_rank\": 7, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.6\\nR01214  L-Valine + 2-Oxoglutarate <=> 3-Methyl-2-oxobutanoic acid + L-Glutamate\\n2.6.1.42\\nR01214  L-Valine + 2-Oxoglutarate <=> 3-Methyl-2-oxobutanoic acid + L-Glutamate\", \"definition\": \"L-Valine + 2-Oxoglutarate <=> 3-Methyl-2-oxobutanoic acid + L-Glutamate\", \"enzyme\": \"2.6.1.6         2.6.1.42\", \"equation\": \"C00183 + C00026 <=> C00141 + C00025\", \"evidence_id\": \"E03\", \"fused_rank\": 3, \"fused_score\": 0.031054405392, \"kegg_id\": \"R01214\", \"name\": \"L-valine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026\\nRC00036  C00141_C00183\", \"trained_biencoder_rank\": 2}, {\"bm25_rank\": 5, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.42\\nR10991  (S)-2-Aminobutanoate + 2-Oxoglutarate <=> 2-Oxobutanoate + L-Glutamate\", \"definition\": \"(S)-2-Aminobutanoate + 2-Oxoglutarate <=> 2-Oxobutanoate + L-Glutamate\", \"enzyme\": \"2.6.1.42\", \"equation\": \"C02356 + C00026 <=> C00109 + C00025\", \"evidence_id\": \"E04\", \"fused_rank\": 4, \"fused_score\": 0.030090497738, \"kegg_id\": \"R10991\", \"name\": \"2-aminobutanoate:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026  C00109_C02356\", \"trained_biencoder_rank\": 8}, {\"bm25_rank\": 4, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.1  With NAD+ or NADP+ as acceptor\\n1.1.1.41\\nR00709  Isocitrate + NAD+ <=> 2-Oxoglutarate + CO2 + NADH + H+\\n1.1.1.286\\nR00709  Isocitrate + NAD+ <=> 2-Oxoglutarate + CO2 + NADH + H+\", \"definition\": \"Isocitrate + NAD+ <=> 2-Oxoglutarate + CO2 + NADH + H+\", \"enzyme\": \"1.1.1.41        1.1.1.286\", \"equation\": \"C00311 + C00003 <=> C00026 + C00011 + C00004 + C00080\", \"evidence_id\": \"E05\", \"fused_rank\": 5, \"fused_score\": 0.029323630137, \"kegg_id\": \"R00709\", \"name\": \"isocitrate:NAD+ oxidoreductase (decarboxylating)\", \"rclass\": \"RC00001  C00003_C00004\\nRC00114  C00026_C00311\\nRC02801  C00011_C00311\", \"trained_biencoder_rank\": 13}, {\"bm25_rank\": 13, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.99  With unknown physiological acceptors\\n1.1.99.2\\nR00298  (S)-2-Hydroxyglutarate + Acceptor <=> 2-Oxoglutarate + Reduced acceptor\\nIUBMB reaction hierarchy [BR:br08202]\\n1. Oxidoreductase reactions\\n1.1.99.2\\nR00298  Acceptor <=> Reduced acceptor\", \"definition\": \"(S)-2-Hydroxyglutarate + Acceptor <=> 2-Oxoglutarate + Reduced acceptor\", \"enzyme\": \"1.1.99.2\", \"equation\": \"C03196 + C00028 <=> C00026 + C00030\", \"evidence_id\": \"E06\", \"fused_rank\": 6, \"fused_score\": 0.024809741248, \"kegg_id\": \"R00298\", \"name\": \"(S)-2-hydroxyglutarate:acceptor 2-oxidoreductase\", \"rclass\": \"RC00031  C00026_C03196\", \"trained_biencoder_rank\": 30}, {\"bm25_rank\": 8, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.6\\nR01090  L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\\n2.6.1.42\\nR01090  L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\\n2.6.1.67\\nR01090  L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\", \"definition\": \"L-Leucine + 2-Oxoglutarate <=> 4-Methyl-2-oxopentanoate + L-Glutamate\", \"enzyme\": \"2.6.1.6         2.6.1.42        2.6.1.67\", \"equation\": \"C00123 + C00026 <=> C00233 + C00025\", \"evidence_id\": \"E07\", \"fused_rank\": 7, \"fused_score\": 0.023965141612, \"kegg_id\": \"R01090\", \"name\": \"L-leucine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026  C00123_C00233\", \"trained_biencoder_rank\": 48}, {\"bm25_rank\": 3, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.1  With NAD+ or NADP+ as acceptor\\n1.1.1.42\\nR00268  Oxalosuccinate <=> 2-Oxoglutarate + CO2\", \"definition\": \"Oxalosuccinate <=> 2-Oxoglutarate + CO2\", \"enzyme\": \"1.1.1.42\", \"equation\": \"C05379 <=> C00026 + C00011\", \"evidence_id\": \"E08\", \"fused_rank\": 8, \"fused_score\": 0.023747031621, \"kegg_id\": \"R00268\", \"name\": \"oxalosuccinate carboxy-lyase (2-oxoglutarate-forming)\", \"rclass\": \"RC00626  C00026_C05379\", \"trained_biencoder_rank\": 67}, {\"bm25_rank\": 41, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.6  Transferring nitrogenous groups\\n2.6.1  Transaminases\\n2.6.1.1\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\n2.6.1.5\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\n2.6.1.9\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\n2.6.1.57\\nR00694  L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\\nIUBMB reaction hierarchy [BR:br08202]\\n2. Transferase reactions\\n2.6.1.57\\nR03120  Aromatic amino acid <=> Aromatic oxo acid\\nR00694  L-Phenylalanine <=> Phenylpyruvate\", \"definition\": \"L-Phenylalanine + 2-Oxoglutarate <=> Phenylpyruvate + L-Glutamate\", \"enzyme\": \"2.6.1.1         2.6.1.5         2.6.1.9         2.6.1.57\", \"equation\": \"C00079 + C00026 <=> C00166 + C00025\", \"evidence_id\": \"E09\", \"fused_rank\": 9, \"fused_score\": 0.022888003086, \"kegg_id\": \"R00694\", \"name\": \"L-phenylalanine:2-oxoglutarate aminotransferase\", \"rclass\": \"RC00006  C00025_C00026  C00079_C00166\", \"trained_biencoder_rank\": 17}, {\"bm25_rank\": 24, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.1  Acting on the CH-OH group of donors\\n1.1.-  Acting on the CH-OH group of donors\\n1.1.-.-\\nR13036  (R)-2-Hydroxyglutarate <=> 2-Oxoglutarate\", \"definition\": \"(R)-2-Hydroxyglutarate <=> 2-Oxoglutarate\", \"enzyme\": \"1.1.-.-\", \"equation\": \"C01087 <=> C00026\", \"evidence_id\": \"E10\", \"fused_rank\": 10, \"fused_score\": 0.021904761905, \"kegg_id\": \"R13036\", \"name\": \"\", \"rclass\": \"RC00031  C00026_C01087\", \"trained_biencoder_rank\": 40}]",
  "instructions": "You annotate one biochemical reaction using only the supplied TARGET and EVIDENCE records. Do not use recalled knowledge, external tools, web search, or identifiers absent from EVIDENCE. If you answer, predicted_kegg_id must be the kegg_id at selected_evidence_rank, and supporting_evidence_ids must name one or more supplied evidence_id values including that selected record. If the evidence is insufficient, abstain. Return only the required structured response. When abstaining, set abstain to true, predicted_kegg_id and selected_evidence_rank to null, and supporting_evidence_ids to an empty list. Give a nonempty abstention_reason and reasoning_summary. Abstain when the supplied evidence cannot distinguish the candidates.",
  "max_output_tokens": 2048,
  "model": "gpt-6.1-terra",
  "reasoning": {
    "effort": "low"
  },
  "store": false,
  "text": {
    "format": {
      "type": "json_schema",
      "strict": true,
      "name": "GroundedAnnotation",
      "schema": {
        "additionalProperties": false,
        "description": "Strict provider schema; semantic evidence rules are checked afterward.",
        "properties": {
          "abstain": {
            "title": "Abstain",
            "type": "boolean"
          },
          "predicted_kegg_id": {
            "anyOf": [
              {
                "pattern": "^R[0-9]{5}$",
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "title": "Predicted Kegg Id"
          },
          "selected_evidence_rank": {
            "anyOf": [
              {
                "maximum": 10,
                "minimum": 1,
                "type": "integer"
              },
              {
                "type": "null"
              }
            ],
            "title": "Selected Evidence Rank"
          },
          "supporting_evidence_ids": {
            "items": {
              "type": "string"
            },
            "maxItems": 10,
            "title": "Supporting Evidence Ids",
            "type": "array"
          },
          "confidence": {
            "maximum": 1,
            "minimum": 0,
            "title": "Confidence",
            "type": "number"
          },
          "reasoning_summary": {
            "title": "Reasoning Summary",
            "type": "string"
          },
          "abstention_reason": {
            "anyOf": [
              {
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "title": "Abstention Reason"
          }
        },
        "required": [
          "abstain",
          "predicted_kegg_id",
          "selected_evidence_rank",
          "supporting_evidence_ids",
          "confidence",
          "reasoning_summary",
          "abstention_reason"
        ],
        "title": "GroundedAnnotation",
        "type": "object"
      }
    }
  },
  "tools": [],
  "service_tier": "default"
}
~~~

## v6 / S4 / repeat 1

~~~json
{
  "input": "TARGET\n{\"query\": \"Equation: SUCCSAL <=> SUCC\\nParticipants: SUCCSAL [species=SUCCSAL]; SUCC [species=SUCC]\\nCanonical names from supplied species annotations\\n[{\\\"name\\\":\\\"succinate(2-)\\\",\\\"species\\\":\\\"SUCC\\\"},{\\\"name\\\":\\\"succinic semialdehyde\\\",\\\"species\\\":\\\"SUCCSAL\\\"}]\\nReaction-associated EC support (historical origin unverified)\\n[{\\\"association\\\":\\\"modifier\\\",\\\"ec\\\":\\\"1.2.1.16\\\",\\\"source\\\":\\\"SBML associated species identifier\\\",\\\"species\\\":\\\"EC1p2p1p16\\\"}]\"}\nEVIDENCE\n[{\"bm25_rank\": 1, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.2  Acting on the aldehyde or oxo group of donors\\n1.2.1  With NAD+ or NADP+ as acceptor\\n1.2.1.16\\nR00713  Succinate semialdehyde + NAD+ + H2O <=> Succinate + NADH + H+\\n1.2.1.24\\nR00713  Succinate semialdehyde + NAD+ + H2O <=> Succinate + NADH + H+\", \"definition\": \"Succinate semialdehyde + NAD+ + H2O <=> Succinate + NADH + H+\", \"enzyme\": \"1.2.1.16        1.2.1.24\", \"equation\": \"C00232 + C00003 + C00001 <=> C00042 + C00004 + C00080\", \"evidence_id\": \"E01\", \"fused_rank\": 1, \"fused_score\": 0.032786885246, \"kegg_id\": \"R00713\", \"name\": \"succinate-semialdehyde:NAD+ oxidoreductase\", \"rclass\": \"RC00001  C00003_C00004\\nRC00080  C00042_C00232\", \"trained_biencoder_rank\": 1}, {\"bm25_rank\": 2, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.2  Acting on the aldehyde or oxo group of donors\\n1.2.1  With NAD+ or NADP+ as acceptor\\n1.2.1.16\\nR00714  Succinate semialdehyde + NADP+ + H2O <=> Succinate + NADPH + H+\\n1.2.1.79\\nR00714  Succinate semialdehyde + NADP+ + H2O <=> Succinate + NADPH + H+\", \"definition\": \"Succinate semialdehyde + NADP+ + H2O <=> Succinate + NADPH + H+\", \"enzyme\": \"1.2.1.16        1.2.1.79\", \"equation\": \"C00232 + C00006 + C00001 <=> C00042 + C00005 + C00080\", \"evidence_id\": \"E02\", \"fused_rank\": 2, \"fused_score\": 0.031513647643, \"kegg_id\": \"R00714\", \"name\": \"succinate-semialdehyde:NADP+ oxidoreductase\", \"rclass\": \"RC00001  C00005_C00006\\nRC00080  C00042_C00232\", \"trained_biencoder_rank\": 5}, {\"bm25_rank\": 3, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.2  Acting on the aldehyde or oxo group of donors\\n1.2.1  With NAD+ or NADP+ as acceptor\\n1.2.1.76\\nR09280  Succinyl-CoA + NADPH + H+ <=> Succinate semialdehyde + NADP+ + CoA\\nOverall reaction [br08210.html]\\nCarbon fixation\\nR09280\", \"definition\": \"Succinyl-CoA + NADPH + H+ <=> Succinate semialdehyde + NADP+ + CoA\", \"enzyme\": \"1.2.1.76\", \"equation\": \"C00091 + C00005 + C00080 <=> C00232 + C00006 + C00010\", \"evidence_id\": \"E03\", \"fused_rank\": 3, \"fused_score\": 0.02750092285, \"kegg_id\": \"R09280\", \"name\": \"succinate-semialdehyde:NADP+ oxidoreductase (CoA-acylating)\", \"rclass\": \"RC00001  C00005_C00006\\nRC00004  C00010_C00091\\nRC00184  C00091_C00232\", \"trained_biencoder_rank\": 26}, {\"bm25_rank\": 96, \"brite\": \"Enzymatic reactions [BR:br08201]\\n4. Lyase reactions\\n4.1  Carbon-carbon lyases\\n4.1.1  Carboxy-lyases\\n4.1.1.71\\nR00272  2-Oxoglutarate <=> Succinate semialdehyde + CO2\", \"definition\": \"2-Oxoglutarate <=> Succinate semialdehyde + CO2\", \"enzyme\": \"4.1.1.71\", \"equation\": \"C00026 <=> C00232 + C00011\", \"evidence_id\": \"E04\", \"fused_rank\": 4, \"fused_score\": 0.02203525641, \"kegg_id\": \"R00272\", \"name\": \"2-oxoglutarate carboxy-lyase\", \"rclass\": \"RC00506  C00026_C00232\", \"trained_biencoder_rank\": 4}, {\"bm25_rank\": 30, \"brite\": \"\", \"definition\": \"Succinate semialdehyde + Hydrogen cyanide + Ammonia <=> gamma-Amino-gamma-cyanobutanoate + H2O\", \"enzyme\": \"\", \"equation\": \"C00232 + C01326 + C00014 <=> C05715 + C00001\", \"evidence_id\": \"E05\", \"fused_rank\": 5, \"fused_score\": 0.021212121212, \"kegg_id\": \"R01650\", \"name\": \"\", \"rclass\": \"RC00576  C00232_C05715\\nRC00598  C01326_C05715\", \"trained_biencoder_rank\": 39}, {\"bm25_rank\": null, \"brite\": \"Enzymatic reactions [BR:br08201]\\n4. Lyase reactions\\n4.1  Carbon-carbon lyases\\n4.1.2  Aldehyde-lyases\\n4.1.2.52\\nR01647  Succinate semialdehyde + Pyruvate <=> 2,4-Dihydroxyhept-2-enedioate\", \"definition\": \"Succinate semialdehyde + Pyruvate <=> 2,4-Dihydroxyhept-2-enedioate\", \"enzyme\": \"4.1.2.52\", \"equation\": \"C00232 + C00022 <=> C06201\", \"evidence_id\": \"E06\", \"fused_rank\": 6, \"fused_score\": 0.016129032258, \"kegg_id\": \"R01647\", \"name\": \"2,4-dihydroxyhept-2-enedioate succinate-semialdehyde-lyase (pyruvate-forming)\", \"rclass\": \"RC00574  C00232_C06201\\nRC03057  C00022_C06201\", \"trained_biencoder_rank\": 2}, {\"bm25_rank\": null, \"brite\": \"Enzymatic reactions [BR:br08201]\\n4. Lyase reactions\\n4.1  Carbon-carbon lyases\\n4.1.2  Aldehyde-lyases\\n4.1.2.52\\nR01645  4-Hydroxy-2-oxo-heptanedioate <=> Succinate semialdehyde + Pyruvate\", \"definition\": \"4-Hydroxy-2-oxo-heptanedioate <=> Succinate semialdehyde + Pyruvate\", \"enzyme\": \"4.1.2.52\", \"equation\": \"C05601 <=> C00232 + C00022\", \"evidence_id\": \"E07\", \"fused_rank\": 7, \"fused_score\": 0.015873015873, \"kegg_id\": \"R01645\", \"name\": \"4-hydroxy-2-oxo-heptandioate succinate-semialdehyde-lyase (pyruvate-forming)\", \"rclass\": \"RC00307  C00022_C05601\\nRC00572  C00232_C05601\", \"trained_biencoder_rank\": 3}, {\"bm25_rank\": 4, \"brite\": \"Enzymatic reactions [BR:br08201]\\n1. Oxidoreductase reactions\\n1.16  Oxidizing metal ions\\n1.16.1  With NAD+ or NADP+ as acceptor\\n1.16.1.2\\nR04123  Transferrin[Fe(II)]2 + NAD+ + H+ <=> Transferrin[Fe(III)]2 + NADH\", \"definition\": \"Transferrin[Fe(II)]2 + NAD+ + H+ <=> Transferrin[Fe(III)]2 + NADH\", \"enzyme\": \"1.16.1.2\", \"equation\": \"C03029 + C00003 + C00080 <=> C03179 + C00004\", \"evidence_id\": \"E08\", \"fused_rank\": 8, \"fused_score\": 0.015625, \"kegg_id\": \"R04123\", \"name\": \"transferrin[Fe(II)]2:NAD+ oxidoreductase\", \"rclass\": \"RC00001  C00003_C00004\", \"trained_biencoder_rank\": null}, {\"bm25_rank\": 5, \"brite\": \"Enzymatic reactions [BR:br08201]\\n2. Transferase reactions\\n2.3  Acyltransferases\\n2.3.1  Transferring groups other than aminoacyl groups\\n2.3.1.9\\nR00238  2 Acetyl-CoA <=> CoA + Acetoacetyl-CoA\\n2.3.1.16\\nR00238  2 Acetyl-CoA <=> CoA + Acetoacetyl-CoA\\nIUBMB reaction hierarchy [BR:br08202]\\n2. Transferase reactions\\n2.3.1.16\\nR00391  Acyl-CoA <=> 3-Oxoacyl-CoA\\nR00238  Acetyl-CoA <=> Acetoacetyl-CoA\\nOverall reaction [br08210.html]\\nCarbon fixation\\nR00238\", \"definition\": \"2 Acetyl-CoA <=> CoA + Acetoacetyl-CoA\", \"enzyme\": \"2.3.1.9         2.3.1.16\", \"equation\": \"2 C00024 <=> C00010 + C00332\", \"evidence_id\": \"E09\", \"fused_rank\": 9, \"fused_score\": 0.015384615385, \"kegg_id\": \"R00238\", \"name\": \"acetyl-CoA:acetyl-CoA C-acetyltransferase\", \"rclass\": \"RC00004  C00010_C00024\\nRC00326  C00024_C00332\", \"trained_biencoder_rank\": null}, {\"bm25_rank\": null, \"brite\": \"Enzymatic reactions [BR:br08201]\\n3. Hydrolase reactions\\n3.5  Acting on carbon-nitrogen bonds, other than peptide bonds\\n3.5.1  In linear amides\\n3.5.1.29\\nR01649  2-(Acetamidomethylene)succinate + 2 H2O <=> Acetate + Succinate semialdehyde + Ammonia + CO2\", \"definition\": \"2-(Acetamidomethylene)succinate + 2 H2O <=> Acetate + Succinate semialdehyde + Ammonia + CO2\", \"enzyme\": \"3.5.1.29\", \"equation\": \"C01215 + 2 C00001 <=> C00033 + C00232 + C00014 + C00011\", \"evidence_id\": \"E10\", \"fused_rank\": 10, \"fused_score\": 0.015151515152, \"kegg_id\": \"R01649\", \"name\": \"2-(acetamidomethylene)succinate amidohydrolase (deaminating, decarboxylating)\", \"rclass\": \"RC00300  C00033_C01215\\nRC00575  C00232_C01215\", \"trained_biencoder_rank\": 6}]",
  "instructions": "You annotate one biochemical reaction using only the supplied TARGET and EVIDENCE records. Do not use recalled knowledge, external tools, web search, or identifiers absent from EVIDENCE. If you answer, predicted_kegg_id must be the kegg_id at selected_evidence_rank, and supporting_evidence_ids must name one or more supplied evidence_id values including that selected record. If the evidence is insufficient, abstain. Return only the required structured response. When abstaining, set abstain to true, predicted_kegg_id and selected_evidence_rank to null, and supporting_evidence_ids to an empty list. Give a nonempty abstention_reason and reasoning_summary. Abstain when the supplied evidence cannot distinguish the candidates.",
  "max_output_tokens": 2048,
  "model": "gpt-6.1-terra",
  "reasoning": {
    "effort": "low"
  },
  "store": false,
  "text": {
    "format": {
      "type": "json_schema",
      "strict": true,
      "name": "GroundedAnnotation",
      "schema": {
        "additionalProperties": false,
        "description": "Strict provider schema; semantic evidence rules are checked afterward.",
        "properties": {
          "abstain": {
            "title": "Abstain",
            "type": "boolean"
          },
          "predicted_kegg_id": {
            "anyOf": [
              {
                "pattern": "^R[0-9]{5}$",
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "title": "Predicted Kegg Id"
          },
          "selected_evidence_rank": {
            "anyOf": [
              {
                "maximum": 10,
                "minimum": 1,
                "type": "integer"
              },
              {
                "type": "null"
              }
            ],
            "title": "Selected Evidence Rank"
          },
          "supporting_evidence_ids": {
            "items": {
              "type": "string"
            },
            "maxItems": 10,
            "title": "Supporting Evidence Ids",
            "type": "array"
          },
          "confidence": {
            "maximum": 1,
            "minimum": 0,
            "title": "Confidence",
            "type": "number"
          },
          "reasoning_summary": {
            "title": "Reasoning Summary",
            "type": "string"
          },
          "abstention_reason": {
            "anyOf": [
              {
                "type": "string"
              },
              {
                "type": "null"
              }
            ],
            "title": "Abstention Reason"
          }
        },
        "required": [
          "abstain",
          "predicted_kegg_id",
          "selected_evidence_rank",
          "supporting_evidence_ids",
          "confidence",
          "reasoning_summary",
          "abstention_reason"
        ],
        "title": "GroundedAnnotation",
        "type": "object"
      }
    }
  },
  "tools": [],
  "service_tier": "default"
}
~~~
