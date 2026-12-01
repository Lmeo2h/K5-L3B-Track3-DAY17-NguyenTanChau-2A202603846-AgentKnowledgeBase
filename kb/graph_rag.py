"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, rrf, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 25
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    q_canon = canon(question)
    candidates: list[tuple[int, str]] = []
    for n, d in g.nodes(data=True):
        if d.get("type") in ("Page", "Section", "Object"):
            continue
        lbl = canon(d.get("label", ""))
        if not lbl:
            continue
        if " " not in lbl and "." not in lbl and len(lbl) < 4:
            continue
        if re.search(r"(?<![a-z0-9.])" + re.escape(lbl) + r"(?![a-z0-9.])", q_canon):
            candidates.append((len(lbl), n))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    out: list[str] = []
    seen: set[str] = set()
    for _, n in candidates:
        if n not in seen:
            seen.add(n)
            out.append(n)
    added_pages = 0
    for c in get_retriever().search(question, k_pages * 3):
        pid = f"page:{c['slug']}"
        if pid in g and pid not in seen:
            seen.add(pid)
            out.append(pid)
            added_pages += 1
            if added_pages >= k_pages:
                break
    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_list = [s for s in dict.fromkeys(start) if s in g]
    seed_set = set(seed_list)
    visited: set[str] = set(seed_list)
    frontier: deque[tuple[str, int]] = deque((s, 0) for s in seed_list)
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []
    while frontier:
        n, depth = frontier.popleft()
        if depth >= hops:
            continue
        if n not in seed_set and g.degree(n) > HUB_DEGREE:
            continue
        incident = list(g.out_edges(n, keys=True, data=True)) + list(g.in_edges(n, keys=True, data=True))
        for u, v, key, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            ekey = (u, v, key)
            if ekey not in seen_edges:
                seen_edges.add(ekey)
                edges.append((u, v, d))
            nbr = v if u == n else u
            if nbr not in visited:
                visited.add(nbr)
                frontier.append((nbr, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: rank reached pages by fusing graph fact support and query chunk relevance (RRF),
      keep MAX_PAGES, and attach the best BM25 chunks from each page (up to 2 chunks for top pages).
    * Global context (bonus): if Louvain community summaries exist, attach the top relevant summary.
    """
    q_tokens = set(tokenize(question))
    keep_rels = {"RELATED", "LINKS_TO", "MENTIONS"}
    cand = [e for e in edges if e[2].get("layer") == "llm" or e[2].get("relation") in keep_rels]
    cand.sort(key=lambda e: -_edge_score(e[2], q_tokens, g, e[0], e[1]))
    seen_fact: set[tuple] = set()
    kept: list[tuple] = []
    for u, v, d in cand:
        sig = (u, v, d.get("relation"), d.get("source", ""), d.get("evidence", ""))
        if sig in seen_fact:
            continue
        seen_fact.add(sig)
        kept.append((u, v, d))
        if len(kept) >= MAX_FACTS:
            break

    fact_lines: list[str] = []
    page_counts: Counter[str] = Counter()
    for u, v, d in kept:
        src = d.get("source", "")
        if d.get("layer") == "llm" and d.get("evidence"):
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}] "{d["evidence"]}"')
        else:
            fact_lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}   [{src}]')
        if src and f"page:{src}" in g:
            page_counts[src] += 2 if d.get("layer") == "llm" else 1
        for end in (u, v):
            if end.startswith("page:"):
                page_counts[end[5:]] += 1

    reached_slugs = {n[5:] for n in nodes if n.startswith("page:")} | set(page_counts)
    ret = get_retriever()
    bm_scores = ret.bm25.scores(tokenize(question))
    chunks_by_slug: dict[str, list[tuple[float, dict]]] = {}
    for chunk, sc in zip(ret.chunks, bm_scores):
        sl = chunk["slug"]
        if sl in reached_slugs:
            chunks_by_slug.setdefault(sl, []).append((sc, chunk))
    for sl in chunks_by_slug:
        chunks_by_slug[sl].sort(key=lambda x: -x[0])

    avail = sorted(chunks_by_slug)
    if avail:
        by_bm25 = sorted(avail, key=lambda sl: (-chunks_by_slug[sl][0][0], sl))
        by_graph = sorted((sl for sl in avail if page_counts.get(sl, 0) > 0),
                          key=lambda sl: (-page_counts[sl], -chunks_by_slug[sl][0][0], sl))
        # Fuse query relevance (weighted 2x via duplicate list) with graph support so relevant
        # seed/multi-hop pages are never evicted by high-degree hub neighbors.
        rankings = [by_bm25, by_bm25] + ([by_graph] if by_graph else [])
        ranked_slugs = [sl for sl, _ in rrf(rankings, k=20)][:MAX_PAGES]
    else:
        ranked_slugs = []

    passages: list[str] = []
    for idx, sl in enumerate(ranked_slugs):
        # Allow top-2 pages up to 2 high-scoring chunks so multi-section pages aren't cut in half
        take = 2 if idx < 2 else 1
        picked = chunks_by_slug[sl][:1]
        if take == 2 and len(chunks_by_slug[sl]) > 1 and chunks_by_slug[sl][1][0] > 0:
            picked.append(chunks_by_slug[sl][1])
        for _, ch in picked:
            passages.append(f"[{sl}] {ch['text']}")

    parts: list[str] = []
    if fact_lines:
        parts.append("Knowledge graph facts:\n" + "\n".join(fact_lines))
    if passages:
        parts.append("Relevant passages:\n\n" + "\n\n".join(passages))

    # Attach top relevant Louvain community summary if built (Bonus: Global Summaries)
    try:
        from .global_rag import search_communities
        comm_hits = search_communities(question, k=1)
        if comm_hits:
            c = comm_hits[0]
            parts.append(f"Community summary ({c['id']} — {c['title']}):\n{c['summary']}")
    except Exception:
        pass

    return "\n\n".join(parts), ranked_slugs


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends top retriever chunks deduplicated by chunk id."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 6) if c["text"][:120] not in context]
        if extra:
            context += "\n\nAdditional retrieved passages:\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
            pages = list(dict.fromkeys(pages + [c["slug"] for c in extra]))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
