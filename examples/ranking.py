"""Node ranking and context packing from Erica's GraphRAG query path.

The engine expands a capped subgraph around the concepts found in a question,
scores every node in it, and then fills a fixed token budget with the best
chunks and graph facts. These functions reproduce that logic without the
Neo4j, Qdrant, or LLM clients so it can be read and tested on its own.
"""

import math
from dataclasses import dataclass

W_CHUNK = 1.0
W_DEGREE = 0.5
W_SEED = 1.0
W_QUERY_ENTITY = 1.5
CHARS_PER_TOKEN = 4.0


@dataclass
class Chunk:
    text: str
    score: float


def estimate_tokens(text: str) -> int:
    """Estimate the token count of text from its length in characters."""
    return int(len(text) / CHARS_PER_TOKEN)


def rank_nodes(nodes, edges, seeds, chunk_counts, query_entities):
    """Score each node in the expanded subgraph and return scores scaled to [0, 1].

    Degree enters through its square root, so a hub such as "Neural Network"
    gains some weight from its connections without outranking the concepts
    the question named.
    """
    degree = {}
    for source, target in edges:
        degree[source] = degree.get(source, 0) + 1
        degree[target] = degree.get(target, 0) + 1

    scores = {}
    for name in nodes:
        score = W_CHUNK * chunk_counts.get(name, 0)
        score += W_DEGREE * math.sqrt(degree.get(name, 0))
        if name in seeds:
            score += W_SEED
        if name in query_entities:
            score += W_QUERY_ENTITY
        scores[name] = score

    top = max(scores.values(), default=0)
    if top > 0:
        scores = {name: score / top for name, score in scores.items()}
    return scores


def pack_chunks(chunks, budget):
    """Return the highest-scoring chunks that fit within the token budget.

    A chunk larger than 40 percent of the budget is skipped, so one long
    passage cannot crowd out several shorter ones ranked just below it.
    """
    selected, used = [], 0
    for chunk in sorted(chunks, key=lambda c: c.score, reverse=True):
        tokens = estimate_tokens(chunk.text)
        if tokens > budget * 0.4:
            continue
        if used + tokens > budget:
            break
        selected.append(chunk)
        used += tokens
    return selected
