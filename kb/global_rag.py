"""Bonus — GraphRAG Global Summaries using Louvain community detection (Edge et al., 2024).

Detects communities over the semantic/derived knowledge graph with
`networkx.community.louvain_communities`, summarizes each community once into
`out/community_summaries.json`, and answers broad/aggregation queries via Map-Reduce
Global Search (map over community summaries on the fast tier -> reduce with `generate()`).

    python -m kb.global_rag --build
    python -m kb.global_rag "Which centrality measures take link direction into account?"
    python -m kb.global_rag --eval
"""
from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache

import networkx as nx

from . import config, llm
from .compile_wiki import _save_index_cost
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load as load_graph
from .graph_rag import SKIP_RELATIONS
from .retriever import BM25, tokenize

SUMMARY_FILE = config.OUT / "community_summaries.json"

SUMMARY_SYSTEM = """You summarize one Louvain community from a software SDK knowledge graph (Graph Nexus).
Write a concise, information-dense markdown summary using ONLY the provided triples and page excerpts.
Rules:
- Start with `# <Community title>` and a 2-sentence overview.
- Under `## Key facts`, list all important rules, API methods, options, defaults, compatibility constraints,
  enumerations/lists (e.g. supported/unsupported items, metrics and their properties), and any contradictions.
- End EVERY bullet with its source page slug(s) in square brackets, e.g. [graph-nexus-features-graph-centrality].
- Keep exact API names, option values, and list items intact; do not drop specifics."""

MAP_SYSTEM = """You are a GraphRAG Global Search map analyst.
Given a user question and ONE community summary, extract only the points relevant to answering the question.
Reply with one JSON object and nothing else:
{"score": <integer 0 to 100; 0 if irrelevant>, "points": ["<specific fact with [slug] citation>", ...]}
Rules:
- Use ONLY facts explicitly present in the community summary.
- Preserve exact [slug] citations on every point.
- Return score=0 and points=[] if the community summary does not help answer the question."""


def detect_communities(g: nx.MultiDiGraph, seed: int = 42) -> list[set[str]]:
    """Run Louvain community detection on the non-structural undirected KG projection."""
    u_g = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS:
            continue
        w = 3.0 if d.get("layer") == "llm" else float(d.get("weight", 1.0))
        if u_g.has_edge(u, v):
            u_g[u][v]["weight"] += w
        else:
            u_g.add_edge(u, v, weight=w)
    comms = nx.community.louvain_communities(u_g, weight="weight", seed=seed)
    return sorted(comms, key=lambda c: (-len(c), sorted(c)[0]))


def _summarize_one(job: tuple[str, list[str], list[str], list[str], list[str]]) -> dict:
    cid, page_slugs, entities, fact_lines, page_excerpts = job
    prompt = (
        f"Community ID: {cid}\n"
        f"Member pages ({len(page_slugs)}): {', '.join(page_slugs) or '(none)'}\n"
        f"Key entities: {', '.join(entities[:40])}\n\n"
        f"Knowledge graph facts:\n" + ("\n".join(fact_lines[:100]) or "(none)") + "\n\n"
        f"Member page summaries & excerpts:\n" + ("\n\n".join(page_excerpts) or "(none)")
    )
    summary = llm.chat(prompt, system=SUMMARY_SYSTEM, tier="strong", max_tokens=2000).strip()
    title_m = re.search(r"^#\s+(.+)$", summary, re.M)
    title = title_m.group(1).strip() if title_m else cid
    return {
        "id": cid,
        "title": title,
        "n_nodes": len(entities) + len(page_slugs),
        "pages": page_slugs,
        "entities": entities[:40],
        "summary": summary,
    }


def build_summaries(seed: int = 42) -> tuple[list[dict], dict]:
    """Detect Louvain communities, summarize every community, and save to disk."""
    g = load_graph()
    pages_by_slug = {p["slug"]: p for p in load_pages()}
    notes_path = config.OUT / "page_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    comms = detect_communities(g, seed=seed)

    llm.reset_usage()
    jobs = []
    for idx, comm in enumerate(comms):
        cid = f"C{idx:02d}"
        page_slugs = sorted(n[5:] for n in comm if n.startswith("page:"))
        entities = sorted(
            {g.nodes[n].get("label", n) for n in comm if not n.startswith(("page:", "section:", "obj:"))}
        )

        # Collect semantic LLM edges touching this community (internal edges first)
        internal, boundary = [], []
        seen_f = set()
        for u, v, d in g.edges(data=True):
            if d.get("layer") != "llm":
                continue
            in_u, in_v = u in comm, v in comm
            if not (in_u or in_v):
                continue
            src = d.get("source", "")
            ev = d.get("evidence", "")
            sig = (u, d["relation"], v, src)
            if sig in seen_f:
                continue
            seen_f.add(sig)
            line = f'- {g.nodes[u].get("label", u)} -[{d["relation"]}]-> {g.nodes[v].get("label", v)} [{src}] "{ev}"'
            (internal if (in_u and in_v) else boundary).append(line)
            if src and src not in page_slugs and src in pages_by_slug:
                page_slugs.append(src)
        page_slugs = sorted(set(page_slugs))
        fact_lines = internal + boundary

        # Cover EVERY member page proportionally (combining full/partial excerpts + page notes)
        excerpts = []
        char_budget = 22000
        per_page = max(450, char_budget // max(1, len(page_slugs)))
        for sl in page_slugs:
            p = pages_by_slug.get(sl)
            if not p:
                continue
            block = [f"[{sl}] {p['title']}"]
            if sl in notes and notes[sl].get("facts"):
                block.append("Key facts: " + " | ".join(notes[sl]["facts"]))
            if len(page_slugs) <= 8:
                block.append(p["markdown"][:per_page])
            else:
                block.append(p["markdown"][:min(per_page, 600)])
            excerpts.append("\n".join(block))

        jobs.append((cid, page_slugs, entities, fact_lines, excerpts))

    print(f"  summarizing {len(jobs)} Louvain communities with {config.WORKERS} workers ...")
    summaries = llm.pmap(_summarize_one, jobs)
    SUMMARY_FILE.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    load_summaries.cache_clear()

    u = llm.reset_usage()
    stats = {
        "communities": len(summaries),
        "total_nodes_covered": sum(len(c) for c in comms),
        "calls": u.calls,
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "llm_seconds": round(u.seconds, 1),
        "cost_usd": round(u.cost_usd(), 4),
    }
    _save_index_cost("graph_global", stats)
    return summaries, stats


@lru_cache(maxsize=1)
def load_summaries() -> list[dict]:
    if not SUMMARY_FILE.exists():
        return []
    return json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _summary_bm25() -> tuple[list[dict], BM25]:
    sums = load_summaries()
    docs = [tokenize(s["title"] + " " + " ".join(s.get("entities", [])) + " " + s["summary"]) for s in sums]
    return sums, BM25(docs)


def search_communities(question: str, k: int = 2) -> list[dict]:
    """Fast local BM25 lookup over compiled Louvain community summaries (0 LLM calls)."""
    sums, bm = _summary_bm25()
    if not sums:
        return []
    hits = bm.top(tokenize(question), k)
    return [sums[i] for i, _ in hits]


def _map_community(args: tuple[str, dict]) -> dict:
    question, comm = args
    prompt = f"Question: {question}\n\nCommunity {comm['id']} — {comm['title']}:\n{comm['summary']}"
    raw = llm.chat(prompt, system=MAP_SYSTEM, tier="fast", max_tokens=500)
    data = llm.parse_json(raw, default={})
    if not isinstance(data, dict):
        data = {}
    try:
        score = int(float(data.get("score", 0)))
    except (TypeError, ValueError):
        score = 0
    points = [str(p).strip() for p in (data.get("points") or []) if str(p).strip()]
    return {"id": comm["id"], "title": comm["title"], "score": max(0, min(100, score)), "points": points}


def answer(question: str, top_k_map: int = 0) -> dict:
    """Microsoft GraphRAG Map-Reduce Global Search over Louvain community summaries.

    If `top_k_map` > 0, maps over only the top-k BM25 communities; otherwise maps over ALL
    communities in parallel (classic Global Search).
    """
    sums = load_summaries()
    if not sums:
        raise SystemExit("out/community_summaries.json missing: run `python -m kb.global_rag --build` first")
    targets = search_communities(question, top_k_map) if top_k_map > 0 else sums
    mapped = llm.pmap(_map_community, [(question, c) for c in targets])
    relevant = sorted((m for m in mapped if m["score"] > 0 and m["points"]), key=lambda m: -m["score"])

    blocks = []
    for m in relevant:
        pts = "\n".join(f"- {p}" for p in m["points"])
        blocks.append(f"### Community {m['id']} ({m['title']}, relevance={m['score']})\n{pts}")
    context = "\n\n".join(blocks) or "(No relevant community summaries found.)"

    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)", context) if s in known]
    return {
        "answer": generate(question, context),
        "pages": list(dict.fromkeys(cited)),
        "communities_used": [m["id"] for m in relevant],
        "context_tokens": llm.approx_tokens(context),
    }


def eval_aggregation() -> None:
    """Evaluate Global Search on all `aggregation` questions in data/questions.json."""
    from .benchmark import judge, load_questions, page_recall

    qs = [q for q in load_questions() if q["type"] == "aggregation"]
    print(f"Evaluating Global Search (Louvain Map-Reduce) on {len(qs)} aggregation questions:")
    scores, recalls, costs = [], [], []
    for q in qs:
        llm.reset_usage()
        out = answer(q["question"])
        u = llm.reset_usage()
        verdict = judge(q, out["answer"])
        llm.reset_usage()
        rec = page_recall(out["pages"], q["gold_pages"])
        scores.append(verdict["score"])
        recalls.append(rec)
        costs.append(u.cost_usd())
        print(f"\n=== {q['id']} (aggregation): {q['question']} ===")
        print(f"  communities={out['communities_used']} | pages={out['pages']} | recall={rec}")
        print(f"  calls={u.calls} | tokens={u.input_tokens}/{u.output_tokens} | cost=${u.cost_usd():.4f} | time={u.seconds:.1f}s")
        print(f"  score={verdict['score']} | reason={verdict['reason']}")
        print(f"  answer={out['answer']}")
    print(f"\nSUMMARY aggregation (n={len(qs)}): accuracy={100*sum(scores)/len(scores):.0f}% | "
          f"recall={100*sum(recalls)/len(recalls):.0f}% | avg_cost=${sum(costs)/len(costs):.4f}/q")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true", help="detect Louvain communities and build summaries")
    ap.add_argument("--eval", action="store_true", help="evaluate Global Search on aggregation questions")
    args = ap.parse_args()
    if args.build:
        _, stats = build_summaries()
        print(json.dumps(stats, indent=2))
    elif args.eval:
        eval_aggregation()
    else:
        q = " ".join(args.question) or "Which of the centrality measures documented by Nexus take link direction into account, and which one ignores it?"
        out = answer(q)
        print(out["answer"], "\n\ncommunities:", ", ".join(out["communities_used"]), "| pages:", ", ".join(out["pages"]))
