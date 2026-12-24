"""Beat the slime mould -- entry.py (v4).

Two candidate cores built deterministically, then both go through cover/fix/shorten
phases and the best feasible network is kept:
  A. ring        : NN+2-opt TSP over all peaks, chords for detour.
  B. bridge-fill : MST over peaks, then cheapest chords until no bridge has a
                   counted-peak block on both sides (2-edge-connects the peaks).
Cover phase: greedy attach edges (network -> heavy uncovered cells) until the
self-estimated people_near target (= 1.42 * share-within-2.5km-of-peaks + 0.02,
capped at 0.80, floored at 0.55; practice real coverage was 0.509-0.734 with
ratros 0.77-1.41 to that proxy).
Shorten phase: prune edges that keep gates + theta swaps (add chord, drop the
longest edge on the path), iterated until no change.
Gates: mean_detour <= 1.30, cut_off_share <= 0.02 (practice real minima: 1.422 / 0.035).
"""
import json, sys, math, time
import numpy as np
from scipy.spatial import cKDTree
import networkx as nx

COVER_K, COVER_B = 1.42, 0.02
COVER_MIN, COVER_CAP = 0.55, 0.80
DETOUR_MAX, CUT_MAX = 1.30, 0.02
BUDGET = 470.0
HALFB = 235.0
T0 = time.time()


def dist_seg_all(Pts, p, q):
    pq = q - p
    den = float(pq @ pq)
    t = np.clip(((Pts - p) @ pq) / max(den, 1e-9), 0.0, 1.0)
    return np.linalg.norm(Pts - (p + t[:, None] * pq), axis=1)


class Net:
    def __init__(self, d):
        self.X = np.array(d["people"], float)
        self.Xy = self.X[:, :2]
        self.W = self.X[:, 2].astype(float)
        self.TOTW = self.W.sum()
        self.P = np.array(d["peaks"], float)
        self.NP = len(self.P)
        self.nodes = [tuple(map(float, p)) for p in self.P]
        self.memo = {}
        q = cKDTree(self.P).query(self.Xy, distance_upper_bound=2.5)[0]
        proxy = self.W[np.isfinite(q)].sum() / self.TOTW
        # fixed target: every practice real covered 0.509-0.734; hidden-city
        # coverage is unknown, so aim above observed max with a small margin
        self.cov_target = 0.765
        self.proxy = proxy

    def add_node(self, xy):
        self.nodes.append(tuple(map(float, xy)))
        return len(self.nodes) - 1

    def xy(self, i):
        return self.nodes[i]

    def elen(self, a, b):
        return math.dist(self.nodes[a], self.nodes[b])

    def cells(self, a, b):
        k = (a, b)
        r = self.memo.get(k)
        if r is None:
            r = np.flatnonzero(dist_seg_all(self.Xy, np.array(self.nodes[a]), np.array(self.nodes[b])) <= 1.0)
            self.memo[k] = r
        return r

    def metrics(self, eset):
        G = nx.Graph()
        for (a, b) in eset:
            G.add_edge(a, b, km=self.elen(a, b))
        if any(i not in G for i in range(self.NP)) or not nx.is_connected(G):
            return None
        Lk = sum(w["km"] for _, _, w in G.edges(data=True))
        if Lk <= 0:
            return None
        cov = np.zeros(len(self.X), bool)
        for (a, b) in eset:
            cov[self.cells(a, b)] = True
        pn = float(self.W[cov].sum() / self.TOTW)
        det = []
        for i in range(self.NP):
            dl = nx.single_source_dijkstra_path_length(G, i, weight="km")
            for j in range(i + 1, self.NP):
                det.append(dl[j] / max(math.dist(self.nodes[i], self.nodes[j]), 1e-9))
        br = list(nx.bridges(G))
        co = 0.0
        if br:
            H = G.copy()
            H.remove_edges_from(br)
            cid = {}
            for ci, c in enumerate(nx.connected_components(H)):
                for u in c:
                    cid[u] = ci
            held = [0] * len(cid) if False else None
            comps = list(nx.connected_components(H))
            cid = {}
            for ci, c in enumerate(comps):
                for u in c:
                    cid[u] = ci
            held = [0] * len(comps)
            for i in range(self.NP):
                held[cid[i]] += 1
            T = nx.Graph()
            for a, b in br:
                ca, cb = cid[a], cid[b]
                if ca != cb:
                    T.add_edge(ca, cb, km=G[a][b]["km"])
            low = 0.0
            for c in nx.connected_components(T):
                root = next(iter(c))
                par = {ch: pa for pa, ch in nx.dfs_edges(T, root)}
                below = {}
                for u in nx.dfs_postorder_nodes(T, root):
                    below[u] = below.get(u, 0) + held[u]
                    if u in par:
                        below[par[u]] = below.get(par[u], 0) + below[u]
                        if 0 < below[u] < self.NP:
                            low += T[u][par[u]]["km"]
            co = low / Lk
        return dict(length_km=Lk, people_near=pn, mean_detour=float(np.mean(det)), cut_off_share=co)

    def gates(self, m):
        return m is not None and m["people_near"] >= self.cov_target - 1e-9 \
            and m["mean_detour"] <= DETOUR_MAX + 1e-9 and m["cut_off_share"] <= CUT_MAX + 1e-9

    def cover(self, eset, m, deadline):
        cov_mask = np.zeros(len(self.X), bool)
        for (a, b) in eset:
            cov_mask[self.cells(a, b)] = True
        weight = self.W
        gnodes = None
        gx = gtree = None
        for _ in range(3000):
            if m["people_near"] >= self.cov_target or time.time() > deadline:
                break
            G = nx.Graph()
            for (a, b) in eset:
                G.add_edge(a, b)
            gnodes = list(G)
            gx = np.array([self.nodes[u] for u in gnodes])
            gtree = cKDTree(gx)
            # approximate score all uncovered cells, exact-compute top candidates
            dmin, gidx = gtree.query(self.Xy)
            approx = np.where(cov_mask, -1.0, weight / np.maximum(dmin, 0.3))
            order = np.argsort(-approx)[:40]
            best = None
            for c in order:
                if approx[c] <= 0 or weight[c] < 1.0:
                    continue
                u = gnodes[int(gidx[c])]
                r = float(dmin[c])
                if r < 1e-6:
                    continue
                extra = np.setdiff1d(np.flatnonzero(dist_seg_all(self.Xy, np.array(self.nodes[u]), self.Xy[c]) <= 1.0), np.flatnonzero(cov_mask))
                if len(extra) == 0:
                    continue
                sc = weight[extra].sum() / r
                if best is None or sc > best[0]:
                    best = (sc, u, c)
            if best is None:
                break
            _, u, c = best
            x = self.add_node(self.Xy[c])
            eset.add((min(u, x), max(u, x)))
            cov_mask[self.cells(u, x)] = True
            m2 = self.metrics(eset)
            if m2 is None:
                eset.discard((min(u, x), max(u, x)))
                self.nodes.pop()
                break
            m = m2
        return eset, m

    def fix_detour(self, eset, m, deadline):
        for _ in range(200):
            if m["mean_detour"] <= DETOUR_MAX or time.time() > deadline:
                break
            G = nx.Graph()
            for (a, b) in eset:
                G.add_edge(a, b, km=self.elen(a, b))
            pairs = []
            for a in range(self.NP):
                dl = nx.single_source_dijkstra_path_length(G, a, weight="km")
                for b in range(a + 1, self.NP):
                    if (a, b) in eset:
                        continue
                    pairs.append((dl[b] / max(math.dist(self.nodes[a], self.nodes[b]), 1e-9), a, b))
            pairs.sort(reverse=True)
            added = False
            for ratio, a, b in pairs:
                if ratio <= DETOUR_MAX:
                    break
                if math.dist(self.nodes[a], self.nodes[b]) < 2.0:
                    continue
                eset.add((a, b))
                m2 = self.metrics(eset)
                if m2 is not None and m2["mean_detour"] < m["mean_detour"] - 1e-4:
                    m = m2
                    added = True
                    break
                eset.discard((a, b))
            if not added:
                break
        return eset, m

    def shorten(self, eset, m):
        while time.time() < self.deadline:
            changed = False
            for e in sorted(eset, key=lambda e: -self.elen(*e)):
                trial = eset - {e}
                m2 = self.metrics(trial)
                if self.gates(m2) and m2["length_km"] < m["length_km"]:
                    eset, m = trial, m2
                    changed = True
            G = nx.Graph()
            for (a, b) in eset:
                G.add_edge(a, b, km=self.elen(a, b))
            cands = []
            for a in range(self.NP):
                for b in range(a + 1, self.NP):
                    if (a, b) in eset or math.dist(self.nodes[a], self.nodes[b]) < 2.0:
                        continue
                    try:
                        path = nx.shortest_path(G, a, b)
                    except Exception:
                        continue
                    pedges = list(zip(path, path[1:]))
                    if not pedges:
                        continue
                    drop = max(((min(x, y), max(x, y)) for x, y in pedges), key=lambda e: self.elen(*e))
                    gain = self.elen(*drop) - math.dist(self.nodes[a], self.nodes[b])
                    if gain > 0:
                        cands.append((gain, a, b, drop))
            cands.sort(reverse=True)
            for gain, a, b, drop in cands[:150]:
                trial = (eset - {drop}) | {(a, b)}
                m2 = self.metrics(trial)
                if m2 is not None and self.gates(m2) and m2["length_km"] < m["length_km"]:
                    eset, m = trial, m2
                    changed = True
            # drop-and-reconnect: remove a long edge, reconnect closest cross pair
            for e in sorted(eset, key=lambda e: -self.elen(*e)):
                trial = eset - {e}
                G = nx.Graph()
                G.add_edges_from(trial)
                if not nx.is_connected(G):
                    comps = list(nx.connected_components(G))
                    if len(comps) != 2:
                        continue
                    ca, cb = (sorted(comps[0]), sorted(comps[1]))
                    A = np.array([self.nodes[v] for v in ca])
                    B = np.array([self.nodes[v] for v in cb])
                    dmat = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
                    ia, ib = np.unravel_index(np.argmin(dmat), dmat.shape)
                    u, v = ca[ia], cb[ib]
                    if u > v:
                        u, v = v, u
                    new = trial | {(u, v)}
                    m2 = self.metrics(new)
                    if m2 is not None and self.gates(m2) and m2["length_km"] < m["length_km"]:
                        eset, m = new, m2
                        changed = True
            if not changed:
                break
        return eset, m

    # ---------- seed A: ring ----------
    def seed_ring(self):
        NP = self.NP
        tour = [0]
        rest = list(range(1, NP))
        while rest:
            c = np.array(self.nodes[tour[-1]])
            j = min(rest, key=lambda j: math.dist(self.nodes[j], c))
            tour.append(j)
            rest.remove(j)
        improved, rounds = True, 0
        while improved and rounds < 80:
            improved = False
            rounds += 1
            for i in range(1, NP - 1):
                for j in range(i + 1, NP):
                    a, b, c, e = tour[i - 1], tour[i], tour[j], tour[(j + 1) % NP]
                    if self.elen(a, b) + self.elen(c, e) > self.elen(a, c) + self.elen(b, e) + 1e-9:
                        tour[i:j + 1] = tour[i:j + 1][::-1]
                        improved = True
        eset = set()
        for i in range(NP):
            a, b = tour[i], tour[(i + 1) % NP]
            eset.add((min(a, b), max(a, b)))
        return eset

    # ---------- seed B: MST + bridge fill ----------
    def seed_bridgefill(self):
        NP = self.NP
        M = nx.Graph()
        pts = [np.array(self.nodes[i]) for i in range(NP)]
        for a in range(NP):
            for b in range(a + 1, NP):
                M.add_edge(a, b, km=math.dist(self.nodes[a], self.nodes[b]))
        T = nx.minimum_spanning_tree(M)
        eset = set((min(a, b), max(a, b)) for a, b in T.edges)

        def peak_blocks(eset):
            G = nx.Graph()
            G.add_edges_from(eset)
            br = [e for e in nx.bbridges if False] if False else None
            return G
        for _ in range(4 * NP):
            G = nx.Graph()
            G.add_edges_from(eset)
            if not nx.is_connected(G):
                # connect components with cheapest cross edge
                comps = list(nx.connected_components(G))
                cid = {}
                for ci, c in enumerate(comps):
                    for u in c:
                        cid[u] = ci
                best = None
                for a in range(NP):
                    for b in range(a + 1, NP):
                        if cid.get(a, -1) != cid.get(b, -1):
                            d = math.dist(self.nodes[a], self.nodes[b])
                            if best is None or d < best[0]:
                                best = (d, (min(a, b), max(a, b)))
                if best is None:
                    break
                eset.add(best[1])
                continue
            br = [e for e in nx.bridges(G)] if True else []
            br = list(nx.bridges(G))
            # count bridges whose both sides hold >=1 peak
            H = G.copy()
            H.remove_edges_from(br)
            cid = {}
            for ci, c in enumerate(nx.connected_components(H)):
                for u in c:
                    cid[u] = ci
            need = [(a, b) for (a, b) in br]
            good = []
            for (a, b) in need:
                ca, cb = cid[a], cid[b]
                pa = sum(1 for i in G.nodes if cid.get(i) == ca and i < NP)
                pb = sum(1 for i in G.nodes if cid.get(i) == cb and i < NP)
                if pa and pb:
                    good.append((a, b))
            if not good:
                break
            # add chord removing the bridge with the largest km length
            bb = max(good, key=lambda e: self.elen(*e))
            best = None
            for a in range(NP):
                for b in range(a + 1, NP):
                    if (a, b) in eset:
                        continue
                    try:
                        pa = nx.shortest_path(G, a, b)
                    except Exception:
                        continue
                    pa = [(min(x, y), max(x, y)) for x, y in zip(pa, pa[1:])]
                    if bb in pa:
                        d = math.dist(self.nodes[a], self.nodes[b])
                        if best is None or d < best[0]:
                            best = (d, (a, b))
            if best is None:
                break
            eset.add(best[1])
        return eset

    def run_seed(self, seed_eset, deadline):
        self.deadline = deadline
        eset = set(seed_eset)
        m = self.metrics(eset)
        if m is None:
            return None, None
        eset, m = self.cover(eset, m, deadline)
        eset, m = self.fix_detour(eset, m, deadline)
        eset, m = self.shorten(eset, m)
        if not self.gates(m):
            return None, None
        return eset, m


def main():
    d = json.load(open(sys.argv[1]))
    N = Net(d)
    best = None
    for si, seed in enumerate((N.seed_ring(), N.seed_bridgefill())):
        dl = T0 + (215 if si == 0 else BUDGET)
        eset, m = N.run_seed(seed, dl)
        if m is not None and (best is None or m["length_km"] < best[1]["length_km"]):
            best = (eset, m)
    if best is None:
        # fallback: ring without cover tightening
        eset = N.seed_ring()
        m = N.metrics(eset)
        best = (eset, m)
    eset, m = best
    used = sorted({v for e in eset for v in e})
    pos = {v: i for i, v in enumerate(used)}
    net = {"nodes": [[round(N.nodes[v][0], 4), round(N.nodes[v][1], 4)] for v in used],
           "links": [[pos[a], pos[b]] for a, b in sorted(eset)],
           "peaks": [pos[i] for i in range(N.NP)]}
    json.dump(net, open(sys.argv[2], "w"))
    print({k: round(m[k], 4) for k in ("length_km", "people_near", "mean_detour", "cut_off_share")}, file=sys.stderr)


main()
