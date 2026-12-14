"""Exact minimum vertex cover sizes for a batch of graphs.

Reads the only file in /input, writes one answer per graph to the
matching file in /output.  Bipartite components are settled by
Koenig's theorem (maximum matching); other components use leaf and
isolated-vertex reductions plus branch-and-bound on a high-degree
vertex, memoised on the remaining-vertex bitmask.
"""

import os
import sys

sys.setrecursionlimit(10000)


def components(adj, mask):
    """Yield (vertex list, submask) for each connected component."""
    rest = mask
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            f = frontier
            while f:
                bit = f & -f
                nxt |= adj[bit.bit_length() - 1]
                f ^= bit
            frontier = nxt & rest & ~comp
            comp |= frontier
        rest &= ~comp
        verts = []
        c = comp
        while c:
            bit = c & -c
            verts.append(bit.bit_length() - 1)
            c ^= bit
        yield verts, comp


def bipartite_cover(adj, verts, mask):
    """Minimum cover size if the component is bipartite, else None."""
    colour = {}
    for start in verts:
        if start in colour:
            continue
        colour[start] = 0
        stack = [start]
        while stack:
            v = stack.pop()
            nb = adj[v] & mask
            while nb:
                bit = nb & -nb
                u = bit.bit_length() - 1
                nb ^= bit
                if u not in colour:
                    colour[u] = colour[v] ^ 1
                    stack.append(u)
                elif colour[u] == colour[v]:
                    return None
    # Maximum matching from colour-0 side (Kuhn's algorithm).
    match_to = {}

    def augment(v, seen):
        nb = adj[v] & mask
        while nb:
            bit = nb & -nb
            u = bit.bit_length() - 1
            nb ^= bit
            if u in seen:
                continue
            seen.add(u)
            if u not in match_to or augment(match_to[u], seen):
                match_to[u] = v
                return True
        return False

    total = 0
    for v in verts:
        if colour[v] == 0 and augment(v, set()):
            total += 1
    return total


def matching_lower_bound(adj, mask):
    """Size of a greedy maximal matching: a lower bound on any cover."""
    used = 0
    count = 0
    m = mask
    while m:
        bit = m & -m
        v = bit.bit_length() - 1
        m ^= bit
        if used & bit:
            continue
        nb = adj[v] & mask & ~used
        if nb:
            used |= bit | (nb & -nb)
            count += 1
    return count


def max_independent(adj, verts, mask):
    """Independence number via max clique on the complement graph,
    with greedy-colouring bounds (Tomita-style branch and bound)."""
    comp = {v: mask & ~adj[v] & ~(1 << v) for v in verts}
    best = [0]

    def colour_sort(pool):
        order = []
        colours = []
        uncoloured = pool[:]
        colour = 0
        while uncoloured:
            colour += 1
            avail = uncoloured[:]
            while avail:
                v = avail.pop(0)
                order.append(v)
                colours.append(colour)
                uncoloured.remove(v)
                cv = comp[v]
                avail = [u for u in avail if not (cv >> u) & 1]
        return order, colours

    def expand(depth, pool):
        order, colours = colour_sort(pool)
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best[0]:
                return
            v = order[i]
            cv = comp[v]
            new_pool = [u for u in order[:i] if (cv >> u) & 1]
            if new_pool:
                expand(depth + 1, new_pool)
            elif depth + 1 > best[0]:
                best[0] = depth + 1

    expand(0, verts[:])
    return best[0]


def solve_component(adj, verts, mask, memo):
    if mask == 0:
        return 0
    bip = bipartite_cover(adj, verts, mask)
    if bip is not None:
        return bip
    # Cover = vertices outside a maximum independent set.  This beat
    # direct cover branching on every random density tested locally.
    return len(verts) - max_independent(adj, verts, mask)


def branch(adj, mask, memo):
    """Exact cover size of the induced subgraph on mask."""
    # Reductions: drop isolated vertices; a leaf forces its neighbour.
    forced = 0
    while True:
        changed = False
        m = mask
        while m:
            bit = m & -m
            v = bit.bit_length() - 1
            m ^= bit
            nb = adj[v] & mask
            if nb == 0:
                mask ^= bit
                changed = True
            elif nb & (nb - 1) == 0:
                # Leaf: some minimum cover contains the neighbour.
                forced += 1
                mask &= ~nb
                mask ^= bit
                changed = True
                break
        if not changed:
            break
    if mask == 0:
        return forced
    if mask in memo:
        return forced + memo[mask]
    # Split into components when disconnected.
    comps = list(components(adj, mask))
    if len(comps) > 1:
        total = forced
        for verts, sub in comps:
            total += solve_component(adj, verts, sub, memo)
        memo[mask] = total - forced
        return total
    verts = comps[0][0]
    bip = bipartite_cover(adj, verts, mask)
    if bip is not None:
        memo[mask] = bip
        return forced + bip
    # Memo hits above keep repeated subgraphs (common after the leaf
    # reductions) from being branched on twice.
    # Pick a highest-degree vertex.
    best_v = -1
    best_deg = -1
    for v in verts:
        deg = (adj[v] & mask).bit_count()
        if deg > best_deg:
            best_deg = deg
            best_v = v
    v = best_v
    nb = adj[v] & mask
    # Branch 1: v in the cover.  Branch 2: v out, so all neighbours in.
    # Try the cheaper-looking branch first and prune with the matching
    # lower bound on the other.
    lower1 = 1 + matching_lower_bound(adj, mask & ~(1 << v))
    lower2 = best_deg + matching_lower_bound(adj, mask & ~nb & ~(1 << v))
    if lower1 <= lower2:
        first = 1 + branch(adj, mask & ~(1 << v), memo)
        if lower2 < first:
            second = best_deg + branch(adj, mask & ~nb & ~(1 << v), memo)
            first = min(first, second)
    else:
        first = best_deg + branch(adj, mask & ~nb & ~(1 << v), memo)
        if lower1 < first:
            second = 1 + branch(adj, mask & ~(1 << v), memo)
            first = min(first, second)
    memo[mask] = first
    return forced + first


def cover_size(adj, n):
    mask = (1 << n) - 1
    # Drop isolated vertices up front.
    keep = 0
    for v in range(n):
        if adj[v]:
            keep |= 1 << v
    if keep == 0:
        return 0
    memo = {}
    total = 0
    for verts, sub in components(adj, keep):
        total += solve_component(adj, verts, sub, memo)
    return total


def main():
    names = sorted(os.listdir("/input"))
    name = names[0]
    with open(os.path.join("/input", name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    answers = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(cover_size(adj, n)))
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
