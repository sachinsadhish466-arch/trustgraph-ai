"""Graph analytics: PageRank, Betweenness Centrality, Community Detection, and Node2Vec random-walk embeddings."""

from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from graph.entities.schema import EntityType


def compute_centrality_and_communities(g: nx.MultiDiGraph, top_k: int = 15) -> dict[str, Any]:
    """Compute PageRank, betweenness centrality, and greedy modularity communities on the tenant graph."""
    if g.number_of_nodes() == 0:
        return {"top_pagerank": [], "top_betweenness": [], "communities": []}

    simple_di = nx.DiGraph(g)
    undirected = simple_di.to_undirected()

    try:
        pr = nx.pagerank(simple_di, alpha=0.85, max_iter=80)
    except Exception:
        pr = {n: 1.0 / g.number_of_nodes() for n in g.nodes()}

    k_sample = min(len(undirected.nodes()), 120)
    btw = nx.betweenness_centrality(undirected, k=k_sample, seed=42) if k_sample > 1 else {}

    top_pr = sorted(
        [
            {
                "entity_id": g.nodes[n].get("entity_id", n),
                "entity_type": g.nodes[n].get("entity_type", "Entity"),
                "pagerank": round(float(score), 6),
                "degree": g.degree(n),
            }
            for n, score in pr.items()
        ],
        key=lambda x: x["pagerank"],
        reverse=True,
    )[:top_k]

    top_btw = sorted(
        [
            {
                "entity_id": g.nodes[n].get("entity_id", n),
                "entity_type": g.nodes[n].get("entity_type", "Entity"),
                "betweenness": round(float(score), 6),
                "degree": g.degree(n),
            }
            for n, score in btw.items()
        ],
        key=lambda x: x["betweenness"],
        reverse=True,
    )[:top_k]

    communities_out: list[dict[str, Any]] = []
    try:
        comms = list(nx.algorithms.community.greedy_modularity_communities(undirected))
        for idx, comm in enumerate(comms[:12]):
            if len(comm) < 3:
                continue
            members = [g.nodes[n].get("entity_id", n) for n in comm]
            types = defaultdict(int)
            for n in comm:
                types[g.nodes[n].get("entity_type", "Entity")] += 1
            sub = undirected.subgraph(comm)
            communities_out.append(
                {
                    "community_id": f"comm_{idx + 1:02d}",
                    "size": len(comm),
                    "edge_count": sub.number_of_edges(),
                    "density": round(float(nx.density(sub)), 4),
                    "type_breakdown": dict(types),
                    "sample_members": sorted(members)[:10],
                }
            )
    except Exception:
        communities_out = []

    return {
        "top_pagerank": top_pr,
        "top_betweenness": top_btw,
        "communities": communities_out,
    }


def compute_node2vec_similar_entities(
    g: nx.MultiDiGraph,
    *,
    target_entity_id: str,
    dim: int = 16,
    walk_length: int = 8,
    num_walks: int = 6,
    top_k: int = 6,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute Node2Vec-style random-walk co-occurrence embeddings via TruncatedSVD and return nearest peers."""
    acct_nodes = [n for n, a in g.nodes(data=True) if a.get("entity_type") == EntityType.ACCOUNT.value]
    if len(acct_nodes) < 4:
        return []

    undirected = nx.Graph(g)
    nodes = list(undirected.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    target_nodes = [n for n in acct_nodes if g.nodes[n].get("entity_id") == target_entity_id]
    if not target_nodes:
        return []
    target_node = target_nodes[0]

    rng = np.random.default_rng(seed)
    cooccur = np.zeros((len(nodes), len(nodes)), dtype=np.float32)

    neighbors_cache = {n: list(undirected.neighbors(n)) for n in nodes}
    for _ in range(num_walks):
        for start in nodes:
            walk = [start]
            curr = start
            for _ in range(walk_length - 1):
                nbs = neighbors_cache.get(curr)
                if not nbs:
                    break
                curr = nbs[int(rng.integers(0, len(nbs)))]
                walk.append(curr)
            for i, u in enumerate(walk):
                ui = node_to_idx[u]
                for j in range(max(0, i - 2), min(len(walk), i + 3)):
                    if i != j:
                        cooccur[ui, node_to_idx[walk[j]]] += 1.0

    # PPMI weighting before SVD
    row_sum = np.maximum(cooccur.sum(axis=1, keepdims=True), 1.0)
    total = max(float(cooccur.sum()), 1.0)
    pmi = np.log1p((cooccur * total) / (row_sum * row_sum.T + 1e-6))

    actual_dim = min(dim, len(nodes) - 1, pmi.shape[1] - 1)
    if actual_dim < 2:
        return []

    svd = TruncatedSVD(n_components=actual_dim, random_state=seed)
    emb = normalize(svd.fit_transform(pmi))

    t_vec = emb[node_to_idx[target_node]]
    sims = emb @ t_vec

    ranked = np.argsort(-sims)
    results: list[dict[str, Any]] = []
    for idx in ranked:
        nk = nodes[int(idx)]
        if nk == target_node:
            continue
        if g.nodes[nk].get("entity_type") != EntityType.ACCOUNT.value:
            continue
        results.append(
            {
                "account_token": g.nodes[nk].get("entity_id", nk),
                "embedding_similarity": round(float(sims[int(idx)]), 4),
                "degree": g.degree(nk),
            }
        )
        if len(results) >= top_k:
            break
    return results
