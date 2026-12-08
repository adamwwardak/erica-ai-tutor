# Erica, a GraphRAG Course Tutor

**Solo course project · NYU CS-GY 6613 Artificial Intelligence, Fall 2025**

Erica answers student questions about an introductory AI course by combining vector search over the course material with a knowledge graph of the concepts it teaches. I built the full pipeline, from a crawler that collected the course website through a pedagogical knowledge graph in Neo4j to a streaming FastAPI service and chat interface. A question about backpropagation retrieves the passages that discuss it and also the prerequisites, related techniques, worked examples, and course pages connected to it in the graph, so the answer can explain where the concept sits in the course.

![Erica chat interface answering "What are loss functions?" with recommended course resources below the answer](public/assets/chat-answer.webp)

*Erica answering a course question with qwen3:8b running locally. The recommended resources under the answer come from resource nodes in the retrieved subgraph and link back to the course pages.*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white) ![Neo4j](https://img.shields.io/badge/Neo4j-008CC1?style=flat&logo=neo4j&logoColor=white) ![Cypher](https://img.shields.io/badge/Cypher-008CC1?style=flat&logo=neo4j&logoColor=white) ![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=flat&logo=qdrant&logoColor=white) ![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=flat&logo=mongodb&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-000000?style=flat&logo=ollama&logoColor=white) ![LM Studio](https://img.shields.io/badge/LM%20Studio-4B3BFF?style=flat) ![Docker Compose](https://img.shields.io/badge/Docker%20Compose-2496ED?style=flat&logo=docker&logoColor=white)

[Knowledge graph](#knowledge-graph) · [Query path](#query-path) · [Tech stack](#tech-stack)

| Project corpus | Count |
| --- | ---: |
| Course web pages crawled into MongoDB | 241 |
| Chunk embeddings in Qdrant | 977 |
| Concepts | 2,215 |
| Worked examples | 780 |
| Course resources | 527 |
| Graph relationships | 4,768 |

## Project scope

The assignment asked for an AI tutor built on GraphRAG over the course's lectures, slides, and assignments, delivered in four milestones. I set up the Docker development environment, wrote a breadth-first crawler that stayed within the course site and stored each page in MongoDB, extracted a knowledge graph with an LLM, and then built the query engine, API, and chat interface. All model calls go to an OpenAI-compatible endpoint on the local machine, which the engine finds by probing Ollama and LM Studio. Graph extraction used DeepSeek V3.1 through Ollama's cloud models or qwen3:8b in LM Studio, and answers ran on qwen3:8b, so the system needs no API key.

## Knowledge graph

The extraction prompt follows the schema in the assignment. Each chunk yields concepts with a difficulty level, aliases, and a definition, resources such as a slide range or a course page, and worked examples. Relationships record that one concept is a prerequisite of another, that a resource explains a concept, that an example exemplifies one, or that two concepts are near-transfer siblings, meaning a student who understands one can carry much of it to the other.

![Force-directed rendering of the largest connected component of Erica's knowledge graph](public/assets/knowledge-graph-full.webp)

*The largest connected component holds 2,747 of the 3,522 nodes and 4,202 of the 4,768 relationships. Kalman Filter is the most connected node with 97 relationships, followed by Covariance Matrix and Maximum Likelihood Estimation. Reinforcement learning forms its own cluster at the top, and camera calibration trails off on a separate arm.*

![Backpropagation with its 28 neighbors in the knowledge graph, colored by node type and relationship](public/assets/backprop-neighborhood.webp)

*Backpropagation and its 28 neighbors. Forward propagation, calculus, and computational graphs are recorded as prerequisites, and backpropagation through time, residual networks, and gradient flow build on it. Course pages explain it and worked examples exemplify it, which gives the tutor material to point the student to after the answer.*

Extraction ran over the crawled pages in batches, with an asyncio semaphore limiting concurrent LLM calls and a thread-safe writer that buffered nodes and relationships into batched Neo4j writes. The final batch processed 20 pages and 65 chunks in about eight minutes with no failed or retried calls.

## Query path

```mermaid
flowchart LR
    Q[Student question] --> E[Embed question]
    Q --> X[Extract concepts with LLM]
    E --> V[Top 10 chunks from Qdrant]
    X --> R[Resolve concepts in Neo4j]
    V --> R
    R --> G[Expand up to 2 hops with caps]
    G --> K[Rank subgraph nodes]
    K --> P[Pack 6,000-token context]
    V --> P
    P --> S[Stream answer and resources]
```

The question is embedded and sent to an LLM for concept extraction at the same time, so the extraction step adds no wall-clock time beyond the slower of the two calls. Each concept is counted once for every retrieved chunk that mentions it and twice if the question names it, and the highest counts become the seeds for graph expansion.

Expansion walks up to two hops from the seeds, capped at 50 paths per seed, 100 nodes, and 300 relationships. A course graph has hubs that connect to most of the course, and an uncapped two-hop walk from one of them returns a large share of the graph.

Each node in the expanded subgraph is scored on that mention count, the square root of its degree within the subgraph, whether it was a seed, and whether the question named it. Concepts named in the question carry the largest weight, and the square root keeps a hub from outranking them on connections alone.

The context packer gives 60 percent of a 6,000-token budget to chunks and 40 percent to graph facts. It skips any chunk larger than 40 percent of the chunk budget, so one long passage cannot displace several shorter ones ranked just below it. The packed context leaves room for the system prompt and the answer.

The FastAPI service exposes a standard query endpoint, a server-sent events endpoint that streams the answer as it is generated, and a health check. The chat interface reads the stream and lists the ranked resource nodes under the answer with their course links.

## Graph quality

The graph also shows where extraction needs a resolution step. Separate nodes exist for "Sgd", "Stochastic Gradient Descent", and "Stochastic Gradient Descent (Sgd)", and for "Rnn" and "Vanilla Rnn", because each chunk was extracted independently and names were merged only on exact match. Backpropagation and Chain Rule are each recorded as a prerequisite of the other. The extraction already returns aliases for every concept, so merging on those aliases and rejecting prerequisite cycles at write time would tighten the graph and make expansion from a seed more focused.

## Code sample

The [ranking sample](examples/ranking.py) reproduces the engine's node scoring and chunk packing without the database and model clients. The [four tests](examples/test_ranking.py) check that a concept named in the question outranks a hub with many more connections, that an empty subgraph scores cleanly, that an oversized chunk is skipped in favor of shorter ones, and that selection stops at the budget.

```sh
python -m unittest discover -s examples
```

## Tech stack

| Area | Tools | Role |
| --- | --- | --- |
| Environment | Docker Compose, dev container | MongoDB, Qdrant, and Neo4j services with CPU and DirectML variants |
| Ingestion | Python, requests, BeautifulSoup, MongoDB | Breadth-first crawl of the course site and raw page storage |
| Graph construction | LLM extraction, asyncio, Neo4j with APOC | Concepts, resources, examples, and pedagogical relationships |
| Retrieval | nomic-embed-text, Qdrant, Cypher | Chunk search and capped subgraph expansion |
| Generation | Ollama or LM Studio, qwen3:8b, DeepSeek V3.1 | Graph extraction, question concept extraction, and answer synthesis |
| Serving | FastAPI, server-sent events, HTML and JavaScript | Streaming answers and the chat interface |

## Course template

The project started from the course's eng-ai-agents development template, which supplied the container setup. The ingestion, graph construction, query engine, API, and chat interface are my work.
