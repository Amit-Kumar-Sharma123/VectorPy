"""
VectorDB Engine - Python port of main.cpp

HNSW + KD-Tree + BruteForce over 16D demo vectors,
plus a DocumentDB (HNSW over Ollama embeddings) and a RAG pipeline.

Run:  python main.py      ->  http://localhost:8080
"""
import heapq
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import requests
from flask import Flask, jsonify, request, make_response

DIMS = 16  # demo vectors; doc embedding dims are decided at runtime by Ollama

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =====================================================================
#  DATA TYPES
# =====================================================================

@dataclass
class VectorItem:
    id: int
    metadata: str
    category: str
    emb: np.ndarray


# =====================================================================
#  DISTANCE METRICS
# =====================================================================

def euclidean(a, b):
    d = a - b
    return float(math.sqrt(float(np.dot(d, d))))


def cosine(a, b):
    na = float(np.dot(a, a))
    nb = float(np.dot(b, b))
    if na < 1e-9 or nb < 1e-9:
        return 1.0
    return 1.0 - float(np.dot(a, b)) / (math.sqrt(na) * math.sqrt(nb))


def manhattan(a, b):
    return float(np.sum(np.abs(a - b)))


def get_dist_fn(m):
    if m == "cosine":
        return cosine
    if m == "manhattan":
        return manhattan
    return euclidean


# =====================================================================
#  BRUTE FORCE
# =====================================================================

class BruteForce:
    def __init__(self):
        self.items = []

    def insert(self, v):
        self.items.append(v)

    def knn(self, q, k, dist):
        r = [(dist(q, v.emb), v.id) for v in self.items]
        r.sort()
        return r[:k]

    def remove(self, id_):
        self.items = [v for v in self.items if v.id != id_]


# =====================================================================
#  KD-TREE
# =====================================================================

class KDNode:
    __slots__ = ("item", "left", "right")

    def __init__(self, item):
        self.item = item
        self.left = None
        self.right = None


class KDTree:
    def __init__(self, dims):
        self.root = None
        self.dims = dims

    def _ins(self, n, v, d):
        if n is None:
            return KDNode(v)
        ax = d % self.dims
        if v.emb[ax] < n.item.emb[ax]:
            n.left = self._ins(n.left, v, d + 1)
        else:
            n.right = self._ins(n.right, v, d + 1)
        return n

    def _knn(self, n, q, k, d, dist, heap):
        # heap is a max-heap of (dist, id), stored as (-dist, -id)
        if n is None:
            return
        dn = dist(q, n.item.emb)
        if len(heap) < k or dn < -heap[0][0]:
            heapq.heappush(heap, (-dn, -n.item.id))
            if len(heap) > k:
                heapq.heappop(heap)
        ax = d % self.dims
        diff = float(q[ax] - n.item.emb[ax])
        closer = n.left if diff < 0 else n.right
        farther = n.right if diff < 0 else n.left
        self._knn(closer, q, k, d + 1, dist, heap)
        if len(heap) < k or abs(diff) < -heap[0][0]:
            self._knn(farther, q, k, d + 1, dist, heap)

    def insert(self, v):
        self.root = self._ins(self.root, v, 0)

    def knn(self, q, k, dist):
        heap = []
        self._knn(self.root, q, k, 0, dist, heap)
        r = [(-d, -i) for d, i in heap]
        r.sort()
        return r

    def rebuild(self, items):
        self.root = None
        for v in items:
            self.insert(v)


# =====================================================================
#  HNSW - Hierarchical Navigable Small World
# =====================================================================

class HNSWNode:
    __slots__ = ("item", "max_lyr", "nbrs")

    def __init__(self, item, max_lyr):
        self.item = item
        self.max_lyr = max_lyr
        self.nbrs = [[] for _ in range(max_lyr + 1)]


class HNSW:
    def __init__(self, m=16, ef_build=200):
        self.G = {}
        self.M = m
        self.M0 = 2 * m
        self.ef_build = ef_build
        self.mL = 1.0 / math.log(m)
        self.top_layer = -1
        self.entry_pt = -1
        self.rng = random.Random(42)

    def _rand_level(self):
        u = self.rng.random()
        while u <= 0.0:
            u = self.rng.random()
        return int(math.floor(-math.log(u) * self.mL))

    def _search_layer(self, q, ep, ef, lyr, dist):
        G = self.G
        d0 = dist(q, G[ep].item.emb)
        vis = {ep}
        cands = [(d0, ep)]            # min-heap
        found = [(-d0, -ep)]          # max-heap (negated)

        while cands:
            cd, cid = heapq.heappop(cands)
            if len(found) >= ef and cd > -found[0][0]:
                break
            node = G[cid]
            if lyr >= len(node.nbrs):
                continue
            for nid in node.nbrs[lyr]:
                if nid in vis or nid not in G:
                    continue
                vis.add(nid)
                nd = dist(q, G[nid].item.emb)
                if len(found) < ef or nd < -found[0][0]:
                    heapq.heappush(cands, (nd, nid))
                    heapq.heappush(found, (-nd, -nid))
                    if len(found) > ef:
                        heapq.heappop(found)

        res = [(-d, -i) for d, i in found]
        res.sort()
        return res

    @staticmethod
    def _select_nbrs(cands, max_m):
        return [c[1] for c in cands[:max_m]]

    def insert(self, item, dist):
        G = self.G
        id_ = item.id
        lvl = self._rand_level()
        G[id_] = HNSWNode(item, lvl)

        if self.entry_pt == -1:
            self.entry_pt = id_
            self.top_layer = lvl
            return

        ep = self.entry_pt
        for lc in range(self.top_layer, lvl, -1):
            if lc < len(G[ep].nbrs):
                W = self._search_layer(item.emb, ep, 1, lc, dist)
                if W:
                    ep = W[0][1]

        for lc in range(min(self.top_layer, lvl), -1, -1):
            W = self._search_layer(item.emb, ep, self.ef_build, lc, dist)
            max_m = self.M0 if lc == 0 else self.M
            sel = self._select_nbrs(W, max_m)
            G[id_].nbrs[lc] = sel

            for nid in sel:
                if nid not in G:
                    continue
                nb = G[nid]
                while len(nb.nbrs) <= lc:
                    nb.nbrs.append([])
                conn = nb.nbrs[lc]
                conn.append(id_)
                if len(conn) > max_m:
                    ds = [(dist(nb.item.emb, G[c].item.emb), c) for c in conn if c in G]
                    ds.sort()
                    nb.nbrs[lc] = [c for _, c in ds[:max_m]]
            if W:
                ep = W[0][1]

        if lvl > self.top_layer:
            self.top_layer = lvl
            self.entry_pt = id_

    def knn(self, q, k, ef, dist):
        if self.entry_pt == -1:
            return []
        G = self.G
        ep = self.entry_pt
        for lc in range(self.top_layer, 0, -1):
            if lc < len(G[ep].nbrs):
                W = self._search_layer(q, ep, 1, lc, dist)
                if W:
                    ep = W[0][1]
        W = self._search_layer(q, ep, max(ef, k), 0, dist)
        return W[:k]

    def remove(self, id_):
        G = self.G
        if id_ not in G:
            return
        for nd in G.values():
            for layer in nd.nbrs:
                while id_ in layer:
                    layer.remove(id_)
        if self.entry_pt == id_:
            self.entry_pt = -1
            for nid in G:
                if nid != id_:
                    self.entry_pt = nid
                    break
        del G[id_]

    def get_info(self):
        max_l = max(self.top_layer + 1, 1)
        nodes_per_layer = [0] * max_l
        edges_per_layer = [0] * max_l
        nodes, edges = [], []
        for id_, nd in self.G.items():
            nodes.append({"id": id_, "metadata": nd.item.metadata,
                          "category": nd.item.category, "maxLyr": nd.max_lyr})
            for lc in range(0, min(nd.max_lyr, max_l - 1) + 1):
                nodes_per_layer[lc] += 1
                if lc < len(nd.nbrs):
                    for nid in nd.nbrs[lc]:
                        if id_ < nid:
                            edges_per_layer[lc] += 1
                            edges.append({"src": id_, "dst": nid, "lyr": lc})
        return {
            "topLayer": self.top_layer,
            "nodeCount": len(self.G),
            "nodesPerLayer": nodes_per_layer,
            "edgesPerLayer": edges_per_layer,
            "nodes": nodes,
            "edges": edges,
        }

    def size(self):
        return len(self.G)


# =====================================================================
#  VECTOR DATABASE (demo 16D index)
# =====================================================================

class VectorDB:
    def __init__(self, dims):
        self.dims = dims
        self.store = {}
        self.bf = BruteForce()
        self.kdt = KDTree(dims)
        self.hnsw = HNSW(16, 200)
        self.mu = threading.Lock()
        self.next_id = 1

    def insert(self, meta, cat, emb, dist):
        with self.mu:
            v = VectorItem(self.next_id, meta, cat, np.asarray(emb, dtype=np.float32))
            self.next_id += 1
            self.store[v.id] = v
            self.bf.insert(v)
            self.kdt.insert(v)
            self.hnsw.insert(v, dist)
            return v.id

    def remove(self, id_):
        with self.mu:
            if id_ not in self.store:
                return False
            del self.store[id_]
            self.bf.remove(id_)
            self.hnsw.remove(id_)
            self.kdt.rebuild(list(self.store.values()))
            return True

    def search(self, q, k, metric, algo):
        with self.mu:
            dfn = get_dist_fn(metric)
            t0 = time.perf_counter()
            if algo == "bruteforce":
                raw = self.bf.knn(q, k, dfn)
            elif algo == "kdtree":
                raw = self.kdt.knn(q, k, dfn)
            else:
                raw = self.hnsw.knn(q, k, 50, dfn)
            us = int((time.perf_counter() - t0) * 1e6)

            hits = []
            for d, id_ in raw:
                if id_ in self.store:
                    v = self.store[id_]
                    hits.append({"id": id_, "meta": v.metadata, "cat": v.category,
                                 "emb": v.emb, "dist": d})
            return {"hits": hits, "us": us, "algo": algo, "metric": metric}

    def benchmark(self, q, k, metric):
        with self.mu:
            dfn = get_dist_fn(metric)

            def timed(fn):
                t = time.perf_counter()
                fn()
                return int((time.perf_counter() - t) * 1e6)

            return {
                "bfUs": timed(lambda: self.bf.knn(q, k, dfn)),
                "kdUs": timed(lambda: self.kdt.knn(q, k, dfn)),
                "hnswUs": timed(lambda: self.hnsw.knn(q, k, 50, dfn)),
                "n": len(self.store),
            }

    def all(self):
        with self.mu:
            return list(self.store.values())

    def hnsw_info(self):
        with self.mu:
            return self.hnsw.get_info()

    def size(self):
        with self.mu:
            return len(self.store)


# =====================================================================
#  JSON / PARSING HELPERS
# =====================================================================

def j_vec(v):
    return [round(float(x), 4) for x in v]


def parse_vec(s):
    out = []
    for t in (s or "").split(","):
        try:
            out.append(float(t))
        except ValueError:
            pass
    return np.asarray(out, dtype=np.float32)


def get_body():
    data = request.get_json(force=True, silent=True)
    return data if isinstance(data, dict) else {}


def body_int(data, key, default):
    try:
        return int(data.get(key, default))
    except (TypeError, ValueError):
        return default


def arg_int(key, default):
    try:
        return int(request.args.get(key, default))
    except (TypeError, ValueError):
        return default


# =====================================================================
#  TEXT CHUNKER
# =====================================================================

def chunk_text(text, chunk_words=250, overlap_words=30):
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [text]
    chunks = []
    step = chunk_words - overlap_words
    i = 0
    while i < len(words):
        end = min(i + chunk_words, len(words))
        chunks.append(" ".join(words[i:end]))
        if end == len(words):
            break
        i += step
    return chunks


# =====================================================================
#  OLLAMA CLIENT
#  Install:  https://ollama.com
#  Models:   ollama pull nomic-embed-text
#            ollama pull llama3.2
# =====================================================================

class OllamaClient:
    def __init__(self, host="127.0.0.1", port=11434):
        self.base = f"http://{host}:{port}"
        self.embed_model = "nomic-embed-text"
        self.gen_model = "llama3.2"

    def is_available(self):
        try:
            r = requests.get(self.base + "/api/tags", timeout=2)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def embed(self, text):
        """Returns [] if Ollama is not running or the model is missing."""
        try:
            r = requests.post(self.base + "/api/embeddings",
                              json={"model": self.embed_model, "prompt": text},
                              timeout=(3, 30))
            if r.status_code != 200:
                return np.asarray([], dtype=np.float32)
            return np.asarray(r.json().get("embedding", []), dtype=np.float32)
        except (requests.RequestException, ValueError):
            return np.asarray([], dtype=np.float32)

    def generate(self, prompt):
        try:
            r = requests.post(self.base + "/api/generate",
                              json={"model": self.gen_model, "prompt": prompt,
                                    "stream": False},
                              timeout=(3, 180))
            if r.status_code != 200:
                return "ERROR: Ollama unavailable. Run: ollama serve"
            return r.json().get("response", "")
        except (requests.RequestException, ValueError):
            return "ERROR: Ollama unavailable. Run: ollama serve"


# =====================================================================
#  DOCUMENT DATABASE - HNSW over real Ollama embeddings
# =====================================================================

@dataclass
class DocItem:
    id: int
    title: str
    text: str
    emb: np.ndarray = field(repr=False)


class DocumentDB:
    def __init__(self):
        self.store = {}
        self.hnsw = HNSW(16, 200)
        self.bf = BruteForce()
        self.mu = threading.Lock()
        self.next_id = 1
        self.dims = 0

    def insert(self, title, text, emb):
        with self.mu:
            if self.dims == 0:
                self.dims = len(emb)
            item = DocItem(self.next_id, title, text, emb)
            self.next_id += 1
            self.store[item.id] = item
            vi = VectorItem(item.id, title, "doc", emb)
            self.hnsw.insert(vi, cosine)
            self.bf.insert(vi)
            return item.id

    def search(self, q, k, max_dist=0.7):
        with self.mu:
            if not self.store:
                return []
            if len(self.store) < 10:
                raw = self.bf.knn(q, k, cosine)
            else:
                raw = self.hnsw.knn(q, k, 50, cosine)
            return [(d, self.store[i]) for d, i in raw
                    if i in self.store and d <= max_dist]

    def remove(self, id_):
        with self.mu:
            if id_ not in self.store:
                return False
            del self.store[id_]
            self.hnsw.remove(id_)
            self.bf.remove(id_)
            return True

    def all(self):
        with self.mu:
            return list(self.store.values())

    def size(self):
        with self.mu:
            return len(self.store)

    def get_dims(self):
        return self.dims


# =====================================================================
#  DEMO DATA (16D categorical vectors)
# =====================================================================

def load_demo(db):
    dist = get_dist_fn("cosine")
    # Dims 0-3: CS | Dims 4-7: Math | Dims 8-11: Food | Dims 12-15: Sports
    data = [
        ("Linked List: nodes connected by pointers", "cs",
         [0.90, 0.85, 0.72, 0.68, 0.12, 0.08, 0.15, 0.10, 0.05, 0.08, 0.06, 0.09, 0.07, 0.11, 0.08, 0.06]),
        ("Binary Search Tree: O(log n) search and insert", "cs",
         [0.88, 0.82, 0.78, 0.74, 0.15, 0.10, 0.08, 0.12, 0.06, 0.07, 0.08, 0.05, 0.09, 0.06, 0.07, 0.10]),
        ("Dynamic Programming: memoization overlapping subproblems", "cs",
         [0.82, 0.76, 0.88, 0.80, 0.20, 0.18, 0.12, 0.09, 0.07, 0.06, 0.08, 0.07, 0.08, 0.09, 0.06, 0.07]),
        ("Graph BFS and DFS: breadth and depth first traversal", "cs",
         [0.85, 0.80, 0.75, 0.82, 0.18, 0.14, 0.10, 0.08, 0.06, 0.09, 0.07, 0.06, 0.10, 0.08, 0.09, 0.07]),
        ("Hash Table: O(1) lookup with collision chaining", "cs",
         [0.87, 0.78, 0.70, 0.76, 0.13, 0.11, 0.09, 0.14, 0.08, 0.07, 0.06, 0.08, 0.07, 0.10, 0.08, 0.09]),
        ("Calculus: derivatives integrals and limits", "math",
         [0.12, 0.15, 0.18, 0.10, 0.91, 0.86, 0.78, 0.72, 0.08, 0.06, 0.07, 0.09, 0.07, 0.08, 0.06, 0.10]),
        ("Linear Algebra: matrices eigenvalues eigenvectors", "math",
         [0.20, 0.18, 0.15, 0.12, 0.88, 0.90, 0.82, 0.76, 0.09, 0.07, 0.08, 0.06, 0.10, 0.07, 0.08, 0.09]),
        ("Probability: distributions random variables Bayes theorem", "math",
         [0.15, 0.12, 0.20, 0.18, 0.84, 0.80, 0.88, 0.82, 0.07, 0.08, 0.06, 0.10, 0.09, 0.06, 0.09, 0.08]),
        ("Number Theory: primes modular arithmetic RSA cryptography", "math",
         [0.22, 0.16, 0.14, 0.20, 0.80, 0.85, 0.76, 0.90, 0.08, 0.09, 0.07, 0.06, 0.08, 0.10, 0.07, 0.06]),
        ("Combinatorics: permutations combinations generating functions", "math",
         [0.18, 0.20, 0.16, 0.14, 0.86, 0.78, 0.84, 0.80, 0.06, 0.07, 0.09, 0.08, 0.06, 0.09, 0.10, 0.07]),
        ("Neapolitan Pizza: wood-fired dough San Marzano tomatoes", "food",
         [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.90, 0.86, 0.78, 0.72, 0.08, 0.06, 0.09, 0.07]),
        ("Sushi: vinegared rice raw fish and nori rolls", "food",
         [0.06, 0.08, 0.07, 0.09, 0.09, 0.06, 0.08, 0.07, 0.86, 0.90, 0.82, 0.76, 0.07, 0.09, 0.06, 0.08]),
        ("Ramen: noodle soup with chashu pork and soft-boiled eggs", "food",
         [0.09, 0.07, 0.06, 0.08, 0.08, 0.09, 0.07, 0.06, 0.82, 0.78, 0.90, 0.84, 0.09, 0.07, 0.08, 0.06]),
        ("Tacos: corn tortillas with carnitas salsa and cilantro", "food",
         [0.07, 0.09, 0.08, 0.06, 0.06, 0.07, 0.09, 0.08, 0.78, 0.82, 0.86, 0.90, 0.06, 0.08, 0.07, 0.09]),
        ("Croissant: laminated pastry with buttery flaky layers", "food",
         [0.06, 0.07, 0.10, 0.09, 0.10, 0.06, 0.07, 0.10, 0.85, 0.80, 0.76, 0.82, 0.09, 0.07, 0.10, 0.06]),
        ("Basketball: fast-paced shooting dribbling slam dunks", "sports",
         [0.09, 0.07, 0.08, 0.10, 0.08, 0.09, 0.07, 0.06, 0.08, 0.07, 0.09, 0.06, 0.91, 0.85, 0.78, 0.72]),
        ("Football: tackles touchdowns field goals and strategy", "sports",
         [0.07, 0.09, 0.06, 0.08, 0.09, 0.07, 0.10, 0.08, 0.07, 0.09, 0.08, 0.07, 0.87, 0.89, 0.82, 0.76]),
        ("Tennis: racket volleys groundstrokes and Wimbledon serves", "sports",
         [0.08, 0.06, 0.09, 0.07, 0.07, 0.08, 0.06, 0.09, 0.09, 0.06, 0.07, 0.08, 0.83, 0.80, 0.88, 0.82]),
        ("Chess: openings endgames tactics strategic board game", "sports",
         [0.25, 0.20, 0.22, 0.18, 0.22, 0.18, 0.20, 0.15, 0.06, 0.08, 0.07, 0.09, 0.80, 0.84, 0.78, 0.90]),
        ("Swimming: butterfly freestyle backstroke Olympic competition", "sports",
         [0.06, 0.08, 0.07, 0.09, 0.08, 0.06, 0.09, 0.07, 0.10, 0.08, 0.06, 0.07, 0.85, 0.82, 0.86, 0.80]),
    ]
    for meta, cat, emb in data:
        db.insert(meta, cat, emb, dist)


# =====================================================================
#  HTTP SERVER
# =====================================================================

app = Flask(__name__)

db = VectorDB(DIMS)
doc_db = DocumentDB()
ollama = OllamaClient()


@app.after_request
def add_cors(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


# -- DEMO VECTOR ENDPOINTS ---------------------------------------------

@app.get("/search")
def search():
    q = parse_vec(request.args.get("v", ""))
    if len(q) != DIMS:
        return jsonify({"error": f"need {DIMS}D vector"})
    k = arg_int("k", 5)
    metric = request.args.get("metric") or "cosine"
    algo = request.args.get("algo") or "hnsw"

    out = db.search(q, k, metric, algo)
    results = [{
        "id": h["id"],
        "metadata": h["meta"],
        "category": h["cat"],
        "distance": round(h["dist"], 6),
        "embedding": j_vec(h["emb"]),
    } for h in out["hits"]]
    return jsonify({"results": results, "latencyUs": out["us"],
                    "algo": out["algo"], "metric": out["metric"]})


@app.post("/insert")
def insert():
    data = get_body()
    meta = data.get("metadata") or ""
    cat = data.get("category") or ""
    emb = data.get("embedding") or []
    try:
        emb = [float(x) for x in emb]
    except (TypeError, ValueError):
        emb = []
    if not meta or len(emb) != DIMS:
        return jsonify({"error": "invalid body"})
    id_ = db.insert(meta, cat, emb, get_dist_fn("cosine"))
    return jsonify({"id": id_})


@app.delete("/delete/<int:id_>")
def delete(id_):
    return jsonify({"ok": db.remove(id_)})


@app.get("/items")
def items():
    return jsonify([{
        "id": v.id,
        "metadata": v.metadata,
        "category": v.category,
        "embedding": j_vec(v.emb),
    } for v in db.all()])


@app.get("/benchmark")
def benchmark():
    q = parse_vec(request.args.get("v", ""))
    if len(q) != DIMS:
        return jsonify({"error": f"need {DIMS}D vector"})
    k = arg_int("k", 5)
    metric = request.args.get("metric") or "cosine"
    b = db.benchmark(q, k, metric)
    return jsonify({"bruteforceUs": b["bfUs"], "kdtreeUs": b["kdUs"],
                    "hnswUs": b["hnswUs"], "itemCount": b["n"]})


@app.get("/hnsw-info")
def hnsw_info():
    return jsonify(db.hnsw_info())


# -- DOCUMENT + RAG ENDPOINTS ------------------------------------------

@app.post("/doc/insert")
def doc_insert():
    data = get_body()
    title = data.get("title") or ""
    text = data.get("text") or ""
    if not title or not text:
        return jsonify({"error": "need title and text"})

    chunks = chunk_text(text, 250, 30)
    ids = []
    for i, chunk in enumerate(chunks):
        emb = ollama.embed(chunk)
        if len(emb) == 0:
            return jsonify({"error": "Ollama unavailable. Install from https://ollama.com "
                                     "then run: ollama pull nomic-embed-text && ollama pull llama3.2"})
        chunk_title = f"{title} [{i + 1}/{len(chunks)}]" if len(chunks) > 1 else title
        ids.append(doc_db.insert(chunk_title, chunk, emb))

    return jsonify({"ids": ids, "chunks": len(chunks), "dims": doc_db.get_dims()})


@app.delete("/doc/delete/<int:id_>")
def doc_delete(id_):
    return jsonify({"ok": doc_db.remove(id_)})


@app.get("/doc/list")
def doc_list():
    out = []
    for d in doc_db.all():
        preview = d.text[:120]
        if len(d.text) > 120:
            preview += "\u2026"
        out.append({"id": d.id, "title": d.title, "preview": preview,
                    "words": d.text.count(" ") + 1})
    return jsonify(out)


@app.post("/doc/search")
def doc_search():
    data = get_body()
    question = data.get("question") or ""
    k = body_int(data, "k", 3)
    if not question:
        return jsonify({"error": "need question"})

    q_emb = ollama.embed(question)
    if len(q_emb) == 0:
        return jsonify({"error": "Ollama unavailable"})

    hits = doc_db.search(q_emb, k)
    return jsonify({"contexts": [
        {"id": d.id, "title": d.title, "distance": round(dist, 4)} for dist, d in hits
    ]})


@app.post("/doc/ask")
def doc_ask():
    data = get_body()
    question = data.get("question") or ""
    k = body_int(data, "k", 3)
    if not question:
        return jsonify({"error": "need question"})

    # Step 1: embed the question
    q_emb = ollama.embed(question)
    if len(q_emb) == 0:
        return jsonify({"error": "Ollama unavailable"})

    # Step 2: retrieve top-k relevant chunks
    hits = doc_db.search(q_emb, k)

    # Step 3: build prompt
    ctx = "".join(f"[{i + 1}] {d.title}:\n{d.text}\n\n" for i, (_, d) in enumerate(hits))
    prompt = (
        "You are a helpful assistant. Answer the user's question directly. "
        "Use the provided context if it contains relevant information. "
        "If it doesn't, just use your own general knowledge. "
        "IMPORTANT: Do NOT mention the 'context', 'provided text', or say things like "
        "'the context doesn't mention'. Just answer the question naturally.\n\n"
        "Context:\n" + ctx +
        "Question: " + question + "\n\n"
        "Answer:"
    )

    # Step 4: generate answer
    answer = ollama.generate(prompt)

    # Step 5: return everything
    return jsonify({
        "answer": answer,
        "model": ollama.gen_model,
        "contexts": [{"id": d.id, "title": d.title, "text": d.text,
                      "distance": round(dist, 4)} for dist, d in hits],
        "docCount": doc_db.size(),
    })


@app.get("/status")
def status():
    return jsonify({
        "ollamaAvailable": ollama.is_available(),
        "embedModel": ollama.embed_model,
        "genModel": ollama.gen_model,
        "docCount": doc_db.size(),
        "docDims": doc_db.get_dims(),
        "demoDims": DIMS,
        "demoCount": db.size(),
    })


@app.get("/stats")
def stats():
    return jsonify({
        "count": db.size(),
        "dims": DIMS,
        "algorithms": ["bruteforce", "kdtree", "hnsw"],
        "metrics": ["euclidean", "cosine", "manhattan"],
    })


# -- Serve index.html --------------------------------------------------

@app.get("/")
def index():
    path = os.path.join(BASE_DIR, "index.html")
    if not os.path.isfile(path):
        return make_response("index.html not found", 404)
    with open(path, "r", encoding="utf-8") as f:
        return make_response(f.read(), 200, {"Content-Type": "text/html; charset=utf-8"})


# =====================================================================
#  MAIN
# =====================================================================

if __name__ == "__main__":
    load_demo(db)
    ollama_up = ollama.is_available()
    print("=== VectorDB Engine ===")
    print("http://localhost:8080")
    print(f"{db.size()} demo vectors | {DIMS} dims | HNSW+KD-Tree+BruteForce")
    print("Ollama:", "ONLINE" if ollama_up else "OFFLINE (install from ollama.com)")
    if ollama_up:
        print(f"  embed model: {ollama.embed_model}  gen model: {ollama.gen_model}")

    app.run(host="0.0.0.0", port=8080, threaded=True)
