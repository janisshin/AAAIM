import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from audit import HERE, mixed_csv, resources, lookup_species, read_json


class AuditTests(unittest.TestCase):
    def test_excluded_payload_not_decoded_even_when_multiline(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            path = Path(temp) / "mixed.csv"
            path.write_bytes(b'model_id,text\nBIOMD0000000002,"\xff\nblocked"\nBIOMD0000000001,allowed\n')
            self.assertEqual(list(mixed_csv(path, {"BIOMD0000000001"}, ["text"])), [{"text": "allowed"}])

    def test_fails_closed_without_record_boundary(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            path = Path(temp) / "mixed.csv"
            path.write_bytes(b'model_id,text\nunknown,value\n')
            with self.assertRaises(ValueError):
                list(mixed_csv(path, {"BIOMD0000000001"}, ["text"]))

    def test_rdf_qualifier_controls_new_identity_use(self):
        species = ET.fromstring('''<species xmlns:b="http://biomodels.net/biology-qualifiers/" xmlns:r="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <annotation><r:RDF><b:is><r:Bag><r:li r:resource="https://identifiers.org/chebi/CHEBI:1"/></r:Bag></b:is></r:RDF></annotation>
            </species>''')
        evidence = {"chebi": ["CHEBI:1"]}
        labels, mapping = {"1": "Example"}, {"CHEBI:1": ["C00001"]}
        row = lookup_species("example", evidence, resources(species), labels, mapping)
        self.assertFalse(row["new_name"])
        self.assertEqual(row["new_compound"], "C00001")
        self.assertFalse(lookup_species("other", evidence, [("hasPart", resources(species)[0][1])], labels, mapping)["new_name"])
        self.assertFalse(lookup_species("other", evidence, resources(species), labels,
                                        {"CHEBI:1": ["C00001", "C00002"]})["new_compound"])

    def test_review_gate_and_archived_baseline(self):
        provenance = read_json(HERE / "benchmark_provenance.json")
        self.assertEqual(provenance["validation_baseline_queries_compared"], 969)
        self.assertFalse(provenance["baseline_query_mismatches"])
        self.assertFalse(provenance["scoring_executed"])
        self.assertFalse(read_json(HERE / "proposed_config.json")["execution_authorized"])


if __name__ == "__main__":
    unittest.main()
