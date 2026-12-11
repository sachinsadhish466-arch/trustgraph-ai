"""Graph analytics: PageRank, Betweenness Centrality, Community Detection, and Node2Vec random-walk embeddings."""

from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
from scipy import sparse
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

    k_sample = min(len(undirected.nodes()), 48)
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
        comms = list(nx.algorithms.community.louvain_communities(undirected, seed=42))
        comms.sort(key=len, reverse=True)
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


def compute_node2vec_embedding_table(
    g: nx.MultiDiGraph,
    *,
    dim: int = 16,
    walk_length: int = 8,
    num_walks: int = 5,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Compute sparse-PPMI Node2Vec-style embeddings via TruncatedSVD using O(edges) memory."""
    acct_nodes = [n for n, a in g.nodes(data=True) if a.get("entity_type") == EntityType.ACCOUNT.value]
    if len(acct_nodes) < 4:
        return None

    undirected = nx.Graph(g)
    nodes = list(undirected.nodes())
    n_nodes = len(nodes)
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    rng = np.random.default_rng(seed)
    cooccur_counts: dict[tuple[int, int], float] = defaultdict(float)
    row_sums = np.zeros(n_nodes, dtype=np.float64)
    total_pairs = 0.0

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
            walk_indices = [node_to_idx[u] for u in walk]
            w_len = len(walk_indices)
            for i, ui in enumerate(walk_indices):
                for j in range(max(0, i - 2), min(w_len, i + 3)):
                    if i != j:
                        vi = walk_indices[j]
                        cooccur_counts[(ui, vi)] += 1.0
                        row_sums[ui] += 1.0
                        total_pairs += 1.0

    if not cooccur_counts or total_pairs <= 0.0:
        return None

    row_sums = np.maximum(row_sums, 1.0)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for (ui, vi), cnt in cooccur_counts.items():
        pmi_val = float(np.log1p((cnt * total_pairs) / (row_sums[ui] * row_sums[vi] + 1e-6)))
        if pmi_val > 0.0:
            rows.append(ui)
            cols.append(vi)
            vals.append(pmi_val)

    if not vals:
        return None

    pmi_sparse = sparse.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32)
    actual_dim = min(dim, n_nodes - 1, pmi_sparse.shape[1] - 1)
    if actual_dim < 2:
        return None

    svd = TruncatedSVD(n_components=actual_dim, random_state=seed)
    emb = normalize(svd.fit_transform(pmi_sparse)).astype(np.float32, copy=False)
    return {
        "nodes": nodes,
        "node_to_idx": node_to_idx,
        "emb": emb,
    }


def rank_similar_accounts_from_table(
    g: nx.MultiDiGraph,
    table: dict[str, Any],
    *,
    target_entity_id: str,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Rank nearest account peers from a cached Node2Vec embedding table."""
    nodes = table["nodes"]
    node_to_idx = table["node_to_idx"]
    emb = table["emb"]

    target_nodes = [
        n
        for n, a in g.nodes(data=True)
        if a.get("entity_type") == EntityType.ACCOUNT.value and a.get("entity_id") == target_entity_id
    ]
    if not target_nodes or target_nodes[0] not in node_to_idx:
        return []
    target_node = target_nodes[0]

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


def compute_node2vec_similar_entities(
    g: nx.MultiDiGraph,
    *,
    target_entity_id: str,
    dim: int = 16,
    walk_length: int = 8,
    num_walks: int = 5,
    top_k: int = 6,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute Node2Vec-style random-walk co-occurrence embeddings via sparse TruncatedSVD and return nearest peers."""
    table = compute_node2vec_embedding_table(
        g,
        dim=dim,
        walk_length=walk_length,
        num_walks=num_walks,
        seed=seed,
    )
    if table is None:
        return []
    return rank_similar_accounts_from_table(g, table, target_entity_id=target_entity_id, top_k=top_k)
