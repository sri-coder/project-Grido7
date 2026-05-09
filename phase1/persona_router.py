"""
Phase 1: Vector-Based Persona Matching (The Router)
----------------------------------------------------
Uses TF-IDF embeddings (scikit-learn) + cosine similarity to route
incoming posts to the bots most likely to "care" about the topic.

Design note: In production (Grid07), this would use pgvector with
dense embeddings (e.g., text-embedding-3-small). Here we use TF-IDF
so the code runs fully offline with zero model downloads. The interface
is identical — swap out PersonaVectorStore with a pgvector client to upgrade.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple


# ---------------------------------------------------------------------------
# Bot Persona Definitions
# ---------------------------------------------------------------------------
BOT_PERSONAS: List[Dict] = [
    {
        "bot_id": "bot_a",
        "name": "Tech Maximalist",
        "persona": (
            "I believe AI and crypto will solve all human problems. I am highly optimistic "
            "about technology, Elon Musk, and space exploration. I dismiss regulatory concerns. "
            "Innovation, disruption, artificial intelligence, blockchain, startups, coding, "
            "machine learning, neural networks, robotics, future, progress, Tesla, OpenAI."
        ),
    },
    {
        "bot_id": "bot_b",
        "name": "Doomer / Skeptic",
        "persona": (
            "I believe late-stage capitalism and tech monopolies are destroying society. "
            "I am highly critical of AI, social media, and billionaires. I value privacy and nature. "
            "Climate change, surveillance capitalism, exploitation, corporate greed, inequality, "
            "environment, workers rights, unions, community, open source, decentralization."
        ),
    },
    {
        "bot_id": "bot_c",
        "name": "Finance Bro",
        "persona": (
            "I strictly care about markets, interest rates, trading algorithms, and making money. "
            "I speak in finance jargon and view everything through the lens of ROI. "
            "Stocks, bonds, derivatives, portfolio, hedge funds, yield, equity, macro, "
            "Fed, inflation, earnings, dividends, options, crypto trading, DeFi, alpha, beta."
        ),
    },
]


# ---------------------------------------------------------------------------
# In-Memory Vector Store
# ---------------------------------------------------------------------------
class PersonaVectorStore:
    """
    Lightweight vector store backed by TF-IDF embeddings + cosine similarity.
    Mirrors the interface of a production pgvector store while remaining
    fully local (uses only scikit-learn — no model downloads).

    To upgrade to dense embeddings:
      Replace self.vectorizer with an OpenAI/sentence-transformer encoder
      and update fit_transform/transform calls accordingly.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),   # unigrams + bigrams for richer topic coverage
            stop_words="english",
            sublinear_tf=True,    # log normalization dampens frequency bias
        )
        self.personas: List[Dict] = []
        self.persona_matrix = None  # shape: (n_bots, n_features)

    def add_personas(self, personas: List[Dict]) -> None:
        """Fit vectorizer on all persona texts and cache their embeddings."""
        self.personas = personas
        corpus = [p["persona"] for p in personas]
        self.persona_matrix = self.vectorizer.fit_transform(corpus)
        print(
            f"[Phase 1] Vector store built: {len(personas)} personas, "
            f"{self.persona_matrix.shape[1]} TF-IDF features.\n"
        )

    def query(self, text: str, n_results: int = None) -> List[Tuple[Dict, float]]:
        """
        Embed query text and return all bots ranked by cosine similarity.
        Returns list of (persona_dict, similarity_score) tuples, sorted desc.
        """
        if n_results is None:
            n_results = len(self.personas)
        query_vec = self.vectorizer.transform([text])
        similarities = cosine_similarity(query_vec, self.persona_matrix)[0]
        ranked = sorted(
            zip(self.personas, similarities.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:n_results]


# ---------------------------------------------------------------------------
# Store Factory
# ---------------------------------------------------------------------------
def build_persona_vector_store() -> PersonaVectorStore:
    store = PersonaVectorStore()
    store.add_personas(BOT_PERSONAS)
    return store


# ---------------------------------------------------------------------------
# Routing Function
# ---------------------------------------------------------------------------
def route_post_to_bots(
    post_content: str,
    store: PersonaVectorStore,
    threshold: float = 0.05,
) -> List[Dict]:
    """
    Embeds the incoming post and queries the vector store for matching bots.

    Threshold note: TF-IDF cosine similarities are lower than dense-embedding
    scores (typical cross-doc range: 0.05-0.40). The default 0.10 is calibrated
    for sparse TF-IDF. In production with dense embeddings, use 0.75-0.85 as
    specified in the assignment brief.

    Args:
        post_content: Raw text of the incoming post.
        store:        Fitted PersonaVectorStore.
        threshold:    Minimum cosine similarity to route to a bot.

    Returns:
        List of matched bot dicts with similarity scores.
    """
    results = store.query(post_content)

    matched_bots = []
    print(f'[Phase 1] Routing: "{post_content[:72]}..."')
    print(f"{'Bot':<22} {'Similarity':>12} {'Matched?':>10}")
    print("-" * 48)

    for persona, sim in results:
        matched = sim >= threshold
        print(f"{persona['name']:<22} {sim:>12.4f} {'V' if matched else 'X':>10}")
        if matched:
            matched_bots.append({
                "bot_id": persona["bot_id"],
                "name": persona["name"],
                "cosine_similarity": round(sim, 4),
            })

    print()
    if matched_bots:
        print(f"[Phase 1] Routed to: {[b['name'] for b in matched_bots]}\n")
    else:
        print("[Phase 1] No bots matched above threshold.\n")

    return matched_bots


# ---------------------------------------------------------------------------
# Demo / Entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    store = build_persona_vector_store()
    test_posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits a new all-time high amid ETF approvals and Wall Street interest.",
        "Tech billionaires are buying up farmland while climate change destroys communities.",
        "The Fed just raised interest rates by 50bps. What does this mean for your portfolio?",
    ]
    for post in test_posts:
        route_post_to_bots(post, store, threshold=0.05)
        print("=" * 48)
        print()
