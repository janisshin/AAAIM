from unittest.mock import Mock, patch

import pytest

from prompt14b3_baseline import ZERO_CALLS, corrected_queries, route


def test_corrected_staged_runner_explicitly_opts_out_and_restores_model_order():
    first = {"reaction_id": "z_internal", "query": "eligible"}
    skipped = {"reaction_id": "a_drain", "display_name": "", "exchange_skipped": True}
    last = {"reaction_id": "b_internal", "query": "also eligible"}
    with patch("core.reaction.species_evidence.build_queries",
               return_value=[skipped, last, first]) as build:
        queries = corrected_queries("source.xml", [{"id": "A"}],
                                    ["z_internal", "a_drain", "b_internal"])
    assert build.call_args.args[0] == "source.xml"
    assert build.call_args.args[1].to_dict("records") == [{"id": "A"}]
    assert build.call_args.kwargs == {"include_exchange_reactions": False}
    assert queries == [first, skipped, last]

    verify = Mock(side_effect=lambda ordinal, row: (row, {"ordinal": ordinal}))
    results = list(route(queries, verify))
    assert [call.args for call in verify.call_args_list] == [(1, first), (3, last)]
    excluded, proof = results[1]
    assert excluded["status"] == "exchange_skipped"
    assert excluded["biological_abstain"] is None and excluded["predicted_kegg_id"] is None
    assert excluded["provenance"]["invocations"] == ZERO_CALLS
    assert proof is None


def test_corrected_runner_rejects_excluded_row_that_contains_query_payload():
    verify = Mock()
    with pytest.raises(ValueError, match="contains query data"):
        list(route([{"reaction_id": "x", "display_name": "", "exchange_skipped": True,
                     "query": "unexpected"}], verify))
    verify.assert_not_called()
