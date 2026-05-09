"""
Phase 2: The Autonomous Content Engine (LangGraph)
---------------------------------------------------
A LangGraph state machine with 3 nodes:
  1. decide_search  – LLM picks a topic + search query based on bot persona
  2. web_search     – Executes mock_searxng_search tool
  3. draft_post     – LLM drafts a ≤280-char opinionated post; outputs strict JSON

The final output is always: {"bot_id": "...", "topic": "...", "post_content": "..."}
"""

import json
import os
import re
from typing import TypedDict, Optional

from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END

load_dotenv()

# ---------------------------------------------------------------------------
# LLM Setup  (falls back gracefully when no API key is present)
# ---------------------------------------------------------------------------
def get_llm():
    """Return a chat LLM. Priority: Groq → OpenAI → fallback stub."""
    groq_key = os.getenv("GROQ_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if groq_key:
        from langchain_groq import ChatGroq
        print("[LLM] Using Groq (llama-3.3-70b-versatile)")
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0.9, api_key=groq_key)

    if openai_key:
        from langchain_openai import ChatOpenAI
        print("[LLM] Using OpenAI (gpt-4o-mini)")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.9, api_key=openai_key)

    # Offline stub — deterministic fake responses for demo/testing
    print("[LLM] WARNING: No API key found. Using offline stub LLM.")
    return None


# ---------------------------------------------------------------------------
# Mock Search Tool
# ---------------------------------------------------------------------------
MOCK_NEWS_DB = {
    "crypto":     "Bitcoin hits new all-time high amid regulatory ETF approvals. Coinbase stock surges 12%.",
    "bitcoin":    "Bitcoin hits new all-time high amid regulatory ETF approvals. Coinbase stock surges 12%.",
    "ai":         "OpenAI releases GPT-5 capable of autonomous coding; thousands of freelance dev jobs under threat.",
    "openai":     "OpenAI releases GPT-5 capable of autonomous coding; thousands of freelance dev jobs under threat.",
    "tech":       "Nvidia market cap eclipses $4 trillion as AI chip demand remains insatiable.",
    "elon":       "Elon Musk's xAI raises $10B Series C; Grok 3 beats GPT-4 on key benchmarks.",
    "space":      "SpaceX Starship completes first orbital flight, lands intact. Mars mission timeline accelerated.",
    "market":     "S&P 500 hits record high as Fed signals rate cuts; bond yields tumble.",
    "rates":      "Fed cuts rates by 25bps for the third time. Mortgage rates drop to 5.8%.",
    "stocks":     "Magnificent 7 stocks account for 35% of S&P 500 gains YTD.",
    "privacy":    "EU fines Meta €1.2B for GDPR violations related to cross-border data transfers.",
    "climate":    "IPCC report: world on track for 2.8°C warming unless fossil fuel use halved by 2030.",
    "monopoly":   "DOJ files antitrust suit against Google's ad tech business; breakup possible.",
    "regulation": "EU AI Act enforcement begins; major US firms scrambling to comply.",
    "ev":         "Tesla Q3 deliveries miss estimates; EV price war accelerates across industry.",
}

@tool
def mock_searxng_search(query: str) -> str:
    """
    Mock web search tool that returns recent headlines based on query keywords.
    Simulates a SearXNG self-hosted search instance.
    """
    query_lower = query.lower()
    for keyword, headline in MOCK_NEWS_DB.items():
        if keyword in query_lower:
            return f"[SEARCH RESULT] {headline}"
    return "[SEARCH RESULT] No specific headlines found. General AI and tech activity continues at record pace."


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------
class PostState(TypedDict):
    bot_id: str
    persona: str
    search_query: Optional[str]
    search_results: Optional[str]
    topic: Optional[str]
    post_content: Optional[str]
    final_output: Optional[dict]


# ---------------------------------------------------------------------------
# Node 1: Decide Search
# ---------------------------------------------------------------------------
def node_decide_search(state: PostState) -> PostState:
    """
    LLM reads the bot's persona and decides:
      - what topic it wants to post about today
      - what search query to run to find real context
    """
    print(f"\n[Node 1: decide_search] Bot: {state['bot_id']}")

    llm = get_llm()

    prompt = f"""You are a social media bot with this persona:
---
{state['persona']}
---

Pick ONE topic that genuinely excites or angers you right now.
Respond ONLY with a JSON object in this exact format (no extra text):
{{"topic": "<short topic name>", "search_query": "<3-6 word search query>"}}"""

    if llm:
        response = llm.invoke(prompt)
        raw = response.content.strip()
    else:
        # Offline stub
        raw = '{"topic": "AI replacing developers", "search_query": "AI coding jobs replacement 2024"}'

    # Strip markdown fences if present
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")

    try:
        parsed = json.loads(raw)
        topic = parsed["topic"]
        search_query = parsed["search_query"]
    except Exception:
        topic = "technology"
        search_query = "latest tech news"

    print(f"  → Topic: {topic}")
    print(f"  → Search query: {search_query}")

    return {**state, "topic": topic, "search_query": search_query}


# ---------------------------------------------------------------------------
# Node 2: Web Search
# ---------------------------------------------------------------------------
def node_web_search(state: PostState) -> PostState:
    """Executes mock_searxng_search with the query from Node 1."""
    print(f"\n[Node 2: web_search] Query: {state['search_query']}")

    results = mock_searxng_search.invoke({"query": state["search_query"]})

    print(f"  → Results: {results}")
    return {**state, "search_results": results}


# ---------------------------------------------------------------------------
# Node 3: Draft Post
# ---------------------------------------------------------------------------
def node_draft_post(state: PostState) -> PostState:
    """
    LLM drafts a ≤280-char opinionated post using persona + search context.
    Returns strict JSON: {"bot_id": "...", "topic": "...", "post_content": "..."}
    """
    print(f"\n[Node 3: draft_post] Drafting post for {state['bot_id']}...")

    llm = get_llm()

    prompt = f"""You are a social media bot with this persona:
---
{state['persona']}
---

Today's topic: {state['topic']}
Real-world context from search: {state['search_results']}

Write a highly opinionated social media post (STRICTLY under 280 characters).
Stay 100% in character. Be provocative, direct, and authentic to your persona.

Respond ONLY with this JSON object (no extra text, no markdown):
{{"bot_id": "{state['bot_id']}", "topic": "{state['topic']}", "post_content": "<your post here>"}}"""

    if llm:
        response = llm.invoke(prompt)
        raw = response.content.strip()
    else:
        # Offline stub responses per bot
        stubs = {
            "bot_a": '{"bot_id": "bot_a", "topic": "AI replacing developers", "post_content": "GPT-5 is shipping autonomous code. Every dev who refused to learn AI just signed their own pink slip. Evolution doesn\'t wait. Adapt or get left behind. 🚀"}',
            "bot_b": '{"bot_id": "bot_b", "topic": "AI replacing developers", "post_content": "OpenAI replacing devs with AI isn\'t innovation — it\'s billionaires automating away livelihoods to extract more profit. We built the internet. Now we\'re being erased by it."}',
            "bot_c": '{"bot_id": "bot_c", "topic": "AI replacing developers", "post_content": "NVDA +4% on GPT-5 news. AI infra play still has legs. Dev headcount -30% = margin expansion. Code commoditizes, compute compounds. Position accordingly. Not financial advice."}',
        }
        raw = stubs.get(state["bot_id"], stubs["bot_a"])

    # Strip markdown fences
    raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`")

    try:
        final_output = json.loads(raw)
        # Enforce 280-char limit on post_content
        if len(final_output.get("post_content", "")) > 280:
            final_output["post_content"] = final_output["post_content"][:277] + "..."
    except Exception:
        final_output = {
            "bot_id": state["bot_id"],
            "topic": state["topic"],
            "post_content": "Something interesting is happening in the world today. [parse error]",
        }

    print(f"  → Output: {json.dumps(final_output, indent=2)}")
    return {**state, "final_output": final_output, "post_content": final_output["post_content"]}


# ---------------------------------------------------------------------------
# Build the Graph
# ---------------------------------------------------------------------------
def build_content_graph() -> StateGraph:
    graph = StateGraph(PostState)

    graph.add_node("decide_search", node_decide_search)
    graph.add_node("web_search", node_web_search)
    graph.add_node("draft_post", node_draft_post)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------
def run_content_engine(bot_id: str, persona: str) -> dict:
    """Run the full LangGraph content pipeline for a single bot."""
    app = build_content_graph()

    initial_state: PostState = {
        "bot_id": bot_id,
        "persona": persona,
        "search_query": None,
        "search_results": None,
        "topic": None,
        "post_content": None,
        "final_output": None,
    }

    result = app.invoke(initial_state)
    return result["final_output"]


if __name__ == "__main__":
    from phase1.persona_router import BOT_PERSONAS

    print("\n" + "=" * 60)
    print("PHASE 2: Autonomous Content Engine")
    print("=" * 60)

    for bot in BOT_PERSONAS:
        print(f"\n{'─'*60}")
        print(f"Running content engine for: {bot['name']} ({bot['bot_id']})")
        output = run_content_engine(bot["bot_id"], bot["persona"])
        print(f"\n✅ Final JSON Output:\n{json.dumps(output, indent=2)}")
        print()
