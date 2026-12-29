import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from tinygraph.graph import TinyGraph


class TestDisambiguation(unittest.TestCase):
    def load_document(self, reply, use_llm=True):
        graph = Mock(spec=TinyGraph)
        graph.get_loaded_documents.return_value = []
        graph.split_text.return_value = {"chunk": "sample"}
        graph.get_entity.return_value = [
            {"name": name, "entity id": key, "description": key, "chunks id": [key]}
            for name, key in [("A", "a1"), ("A", "a2"), ("A", "a3"), ("B", "b")]
        ]
        graph.get_triplets.return_value = [
            dict(subject="A", subject_id="a2", predicate="p", object="B", object_id="b"),
            dict(subject="B", subject_id="b", predicate="q", object="A", object_id="a3"),
        ]
        graph.llm = Mock()
        graph.llm.predict.return_value = f"<transformation>{reply}</transformation>"
        with tempfile.TemporaryDirectory() as tmp:
            graph.chunk_path = str(Path(tmp) / "chunks.json")
            TinyGraph.add_document(graph, "sample", use_llm_deambiguation=use_llm)
        return graph

    def test_merge_only_selected_ids(self):
        graph = self.load_document('{"a2": "a1"}')
        graph.llm.predict.assert_called_once()
        prompt = graph.llm.predict.call_args[0][0]
        self.assertIn("a2", prompt)
        self.assertNotIn("{entities}", prompt)
        first, second = graph.create_triplet.call_args_list
        self.assertEqual(first[0][0]["entity id"], "a1")
        self.assertEqual(first[0][0]["chunks id"], ["a1", "a2"])
        self.assertEqual(second[0][2]["entity id"], "a3")

    def test_invalid_or_missing_mapping_keeps_entities(self):
        for reply in ("None", "not JSON", "[]", '{"a2": "b"}', '{"a2": "invented"}'):
            with self.subTest(reply=reply):
                graph = self.load_document(reply)
                first, second = graph.create_triplet.call_args_list
                self.assertEqual(first[0][0]["entity id"], "a2")
                self.assertEqual(second[0][2]["entity id"], "a3")

    def test_default_merges_by_name_without_llm(self):
        graph = self.load_document("None", use_llm=False)
        graph.llm.predict.assert_not_called()
        first, second = graph.create_triplet.call_args_list
        self.assertEqual(first[0][0]["entity id"], "a1")
        self.assertEqual(second[0][2]["entity id"], "a1")
