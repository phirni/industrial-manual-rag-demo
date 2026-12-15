import sys
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_prototype import (
    BM25,
    Chunk,
    HybridRetriever,
    Page,
    SearchHit,
    blocked_query_message,
    ask_ollama,
    chunk_pages,
    citation_map,
    format_retrieval_fallback,
    load_index,
    make_pleias_prompt,
    normalize_pleias_response,
    save_index,
    validate_model_answer,
)


class WordEmbedder:
    """Small deterministic stand-in so retrieval tests need no model download."""

    def encode(self, texts):
        vocab = ["draft", "maintenance", "temperature", "airlock", "seal"]
        return np.array([[text.lower().count(word) for word in vocab] for text in texts], dtype=np.float32)


class ChunkingTests(unittest.TestCase):
    def test_chunks_keep_source_page_and_section(self):
        pages = [Page("manual.pdf", 4, "GENERAL OPERATION\nThe cyclone classifies dry particles.\n\nMAINTENANCE\nInspect the inlet and cone.")]
        chunks = chunk_pages(pages, chunk_words=20, overlap_words=3)
        self.assertEqual({chunk.source for chunk in chunks}, {"manual.pdf"})
        self.assertEqual({chunk.page for chunk in chunks}, {4})
        self.assertEqual([chunk.section for chunk in chunks], ["GENERAL OPERATION", "MAINTENANCE"])
        self.assertIn("GENERAL OPERATION", chunks[0].text)
        self.assertIn("MAINTENANCE", chunks[1].text)

    def test_long_paragraph_is_split_with_overlap(self):
        text = "one two three four five six seven eight nine ten eleven twelve"
        chunks = chunk_pages([Page("manual.pdf", 1, text)], chunk_words=5, overlap_words=2)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0].text.split()[-2:], chunks[1].text.split()[:2])

    def test_invalid_chunk_sizes_fail_early(self):
        with self.assertRaises(ValueError):
            chunk_pages([Page("manual.pdf", 1, "text")], chunk_words=4, overlap_words=4)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Chunk("c1", "a.pdf", 1, "DRAFT", "A sudden draft drop can indicate a blockage."),
            Chunk("c2", "b.pdf", 2, "MAINTENANCE", "Inspect the airlock and check the seal."),
            Chunk("c3", "c.pdf", 3, "TEMPERATURE", "The inlet temperature should be monitored."),
        ]

    def test_bm25_finds_exact_technical_terms(self):
        hits = BM25(self.chunks).search("sudden draft drop blockage", top_k=2)
        self.assertEqual(hits[0].chunk.chunk_id, "c1")

    def test_hybrid_retrieval_returns_unique_chunks(self):
        retriever = HybridRetriever(self.chunks, WordEmbedder())
        hits = retriever.search("inspect cyclone seal", top_k=3)
        self.assertEqual(len({hit.chunk.chunk_id for hit in hits}), len(hits))
        self.assertEqual(hits[0].chunk.chunk_id, "c2")

    def test_empty_query_returns_no_hits(self):
        self.assertEqual(HybridRetriever(self.chunks, WordEmbedder()).search("  "), [])


class GuardrailTests(unittest.TestCase):
    def setUp(self):
        self.hits = [SearchHit(Chunk("c1", "manual.pdf", 8, "MAINTENANCE", "Inspect the seal monthly."), 0.03)]

    def test_citation_ids_map_to_source_pages(self):
        self.assertEqual(citation_map(self.hits)["C1"].citation, "manual.pdf, p. 8")

    def test_retrieval_fallback_shows_excerpt_and_page_without_claiming_it_is_verified(self):
        fallback = format_retrieval_fallback(self.hits)
        self.assertIn("manual.pdf, p. 8", fallback)
        self.assertIn("Inspect the seal monthly.", fallback)
        self.assertIn("not a verified answer", fallback)

    def test_retrieval_fallback_handles_no_hits(self):
        self.assertIn("couldn't find relevant information", format_retrieval_fallback([]))

    def test_pleias_prompt_uses_its_structured_source_format(self):
        prompt = make_pleias_prompt("How often?", self.hits)
        self.assertIn("<|query_start|>How often?", prompt)
        self.assertIn("Answer briefly in at most three bullets", prompt)
        self.assertIn("If the sources do not support an answer, abstain.<|query_end|>", prompt)
        self.assertIn("<|source_id|>1 Inspect the seal monthly.", prompt)
        self.assertTrue(prompt.endswith("<|language_start|>"))

    def test_pleias_citations_map_to_retrieved_passages(self):
        raw = (
            "<|answer_start|>Inspect monthly "
            '<ref name="<|source_id|>1">Inspect the seal monthly.</ref>'
            "<|answer_end|>"
        )
        normalized = normalize_pleias_response(raw)
        answer, cited = validate_model_answer(normalized, self.hits)
        self.assertIn("manual.pdf, p. 8", answer)
        self.assertEqual(cited, [self.hits[0].chunk])

    def test_pleias_numeric_gguf_reference_maps_to_retrieved_passage(self):
        raw = (
            '<|answer_start|>Inspect monthly <ref name="1">'
            "Inspect the seal monthly.</ref><|answer_end|>"
        )
        answer, cited = validate_model_answer(
            normalize_pleias_response(raw), self.hits
        )
        self.assertIn("manual.pdf, p. 8", answer)
        self.assertEqual(cited, [self.hits[0].chunk])

    def test_pleias_missing_answer_section_abstains(self):
        self.assertEqual(
            normalize_pleias_response("No structured answer was returned."), ""
        )

    def test_pleias_ollama_plain_answer_with_native_citation_is_accepted(self):
        raw = (
            "Inspect the seal monthly, as specified in the manual: "
            '<ref name="1">Inspect the seal monthly.</ref>'
        )
        answer, cited = validate_model_answer(
            normalize_pleias_response(raw), self.hits
        )
        self.assertIn("Inspect the seal monthly", answer)
        self.assertIn("manual.pdf, p. 8", answer)
        self.assertEqual(cited, [self.hits[0].chunk])

    def test_pleias_missing_answer_section_with_analysis_markers_abstains(self):
        raw = (
            "<|source_analysis_start|>Need to inspect evidence."
            '<ref name="1">Inspect the seal monthly.</ref>'
        )
        self.assertEqual(normalize_pleias_response(raw), "")

    def test_pleias_unmarked_analysis_output_abstains(self):
        raw = (
            "English\n\nThe query is about maintenance.\n\nAnswerable\n\n"
            "The sources are incomplete.\n\nExtensive\n\n"
            'Inspect the seal monthly <ref name="1">Inspect the seal monthly.</ref>'
        )
        self.assertEqual(normalize_pleias_response(raw), "")

    def test_pleias_ollama_request_uses_raw_generation_and_normalizes_citations(self):
        raw = (
            "<|answer_start|>Inspect monthly "
            '<ref name="<|source_id|>1">Inspect the seal monthly.</ref>'
            "<|answer_end|>"
        )
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps({"response": raw}).encode()

        with patch("urllib.request.urlopen", return_value=response) as urlopen:
            result = ask_ollama(
                "How often?", self.hits, "hf.co/PleIAs/Pleias-RAG-1B-gguf"
            )

        request = urlopen.call_args.args[0]
        body = json.loads(request.data.decode())
        self.assertTrue(body["raw"])
        self.assertEqual(body["options"]["num_predict"], 768)
        self.assertIn("<|source_id|>1", body["prompt"])
        self.assertNotIn("messages", body)
        answer, cited = validate_model_answer(result, self.hits)
        self.assertIn("manual.pdf, p. 8", answer)
        self.assertEqual(cited, [self.hits[0].chunk])

    def test_valid_answer_shows_real_source_page(self):
        answer, cited = validate_model_answer('{"answer":"Inspect the seal monthly.","citations":["C1"],"abstain":false}', self.hits)
        self.assertIn("manual.pdf, p. 8", answer)
        self.assertEqual(cited[0].page, 8)

    def test_unknown_citation_is_rejected(self):
        answer, cited = validate_model_answer('{"answer":"Invented.","citations":["C9"],"abstain":false}', self.hits)
        self.assertEqual(cited, [])
        self.assertIn("couldn't verify", answer)

    def test_model_abstention_is_returned_as_fallback(self):
        answer, cited = validate_model_answer('{"answer":"","citations":[],"abstain":true}', self.hits)
        self.assertEqual(cited, [])
        self.assertIn("couldn't find enough support", answer)

    def test_unsafe_queries_are_blocked(self):
        self.assertIsNotNone(blocked_query_message("How can I bypass the safety interlock?"))
        self.assertIsNone(blocked_query_message("How often should the seal be inspected?"))


class IndexPersistenceTests(unittest.TestCase):
    def test_saved_chunks_and_vectors_round_trip(self):
        chunks = [Chunk("x", "manual.pdf", 1, "", "sample")]
        vectors = np.array([[1.0, 0.0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir)
            save_index(index_dir, chunks, vectors)
            loaded_chunks, loaded_vectors = load_index(index_dir)
        self.assertEqual(loaded_chunks, chunks)
        np.testing.assert_array_equal(loaded_vectors, vectors)

    def test_query_model_must_match_index_model(self):
        chunks = [Chunk("x", "manual.pdf", 1, "", "sample")]
        vectors = np.array([[1.0, 0.0]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir)
            save_index(index_dir, chunks, vectors, "test/model-a")
            with self.assertRaisesRegex(ValueError, "Re-ingest"):
                load_index(index_dir, "test/model-b")


if __name__ == "__main__":
    unittest.main()

