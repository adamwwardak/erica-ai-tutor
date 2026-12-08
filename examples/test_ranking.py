import unittest

from ranking import Chunk, pack_chunks, rank_nodes


class RankNodesTest(unittest.TestCase):
    def test_query_concept_outranks_hub(self):
        nodes = ["Backpropagation", "Neural Network", "Chain Rule"]
        edges = [("Neural Network", f"n{i}") for i in range(16)]
        edges += [("Chain Rule", "Backpropagation")]
        scores = rank_nodes(
            nodes,
            edges,
            seeds={"Backpropagation"},
            chunk_counts={"Backpropagation": 2, "Neural Network": 1},
            query_entities={"Backpropagation"},
        )
        self.assertEqual(scores["Backpropagation"], 1.0)
        self.assertLess(scores["Neural Network"], scores["Backpropagation"])

    def test_empty_subgraph(self):
        self.assertEqual(rank_nodes([], [], set(), {}, set()), {})


class PackChunksTest(unittest.TestCase):
    def test_oversized_chunk_is_skipped(self):
        long_chunk = Chunk("x" * 4000, score=0.95)
        short_chunks = [Chunk("y" * 400, score=0.9), Chunk("z" * 400, score=0.8)]
        packed = pack_chunks([long_chunk, *short_chunks], budget=1000)
        self.assertEqual(packed, short_chunks)

    def test_budget_stops_selection(self):
        chunks = [Chunk("a" * 1200, score=0.9), Chunk("b" * 1200, score=0.8), Chunk("c" * 1200, score=0.7)]
        packed = pack_chunks(chunks, budget=800)
        self.assertEqual(len(packed), 2)


if __name__ == "__main__":
    unittest.main()
