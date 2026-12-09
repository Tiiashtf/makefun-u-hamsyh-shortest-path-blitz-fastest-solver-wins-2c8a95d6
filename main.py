"""Fastest exact shortest-path solver.

One Dijkstra run per distinct query source, stopping as soon as every
target asked from that source is settled.  Queries are grouped by source
so repeated pairs cost one lookup.  When every edge weight is small
(<= 64) a Dial bucket queue replaces the binary heap; otherwise the heap
holds single ints encoding (distance << 15) | node, and adjacency edges
are single ints encoding (weight << 15) | head, which keeps tuple
creation out of the hot loops.  Distances live in arrays reused across
sources via a generation stamp, so many-source cases never pay for a
fresh N-entry list per source.  All arithmetic is exact Python int.
"""

from os import listdir

try:
    from _heapq import heappop, heappush
except ImportError:  # pragma: no cover
    from heapq import heappop, heappush


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        nums = [int(tok) for tok in fh.read().split()]
    n, m, q = nums[0], nums[1], nums[2]
    answers = [-1] * q
    qbase = 3 + 3 * m
    if m == 0:
        for i in range(q):
            if nums[qbase + 2 * i] == nums[qbase + 2 * i + 1]:
                answers[i] = 0
    else:
        adj = [[] for _ in range(n)]
        for u, v, w in zip(
            nums[3:qbase:3], nums[4:qbase:3], nums[5:qbase:3]
        ):
            adj[u].append((w << 15) | v)
        max_w = max(nums[5:qbase:3])

        groups = {}
        qs = nums[qbase::2]
        qt = nums[qbase + 1 :: 2]
        for i in range(q):
            s = qs[i]
            try:
                groups[s].append((qt[i], i))
            except KeyError:
                groups[s] = [(qt[i], i)]

        dist = [0] * n
        seen = [0] * n
        is_target = bytearray(n)
        mark = 0
        pop = heappop
        push = heappush
        for s, items in groups.items():
            mark += 1
            remaining = 0
            for t, _ in items:
                if not is_target[t]:
                    is_target[t] = 1
                    remaining += 1
            dist[s] = 0
            seen[s] = mark
            if remaining > 1 or not is_target[s]:
                if max_w <= 64:
                    size = max_w + 1
                    buckets = [[] for _ in range(size)]
                    buckets[0].append(s)
                    pending = 1
                    cur = 0
                    idx = 0
                    while pending:
                        bucket = buckets[idx]
                        if not bucket:
                            cur += 1
                            idx += 1
                            if idx == size:
                                idx = 0
                            continue
                        u = bucket.pop()
                        pending -= 1
                        if dist[u] != cur:
                            continue
                        if is_target[u]:
                            remaining -= 1
                            if remaining == 0:
                                break
                        for e in adj[u]:
                            v = e & 32767
                            w = e >> 15
                            nd = cur + w
                            if seen[v] != mark or nd < dist[v]:
                                seen[v] = mark
                                dist[v] = nd
                                bi = idx + w
                                if bi >= size:
                                    bi -= size
                                buckets[bi].append(v)
                                pending += 1
                else:
                    heap = [s]
                    while heap:
                        code = pop(heap)
                        u = code & 32767
                        d = code >> 15
                        if d != dist[u]:
                            continue
                        if is_target[u]:
                            remaining -= 1
                            if remaining == 0:
                                break
                        for e in adj[u]:
                            v = e & 32767
                            nd = d + (e >> 15)
                            if seen[v] != mark or nd < dist[v]:
                                seen[v] = mark
                                dist[v] = nd
                                push(heap, (nd << 15) | v)
            for t, i in items:
                if seen[t] == mark:
                    answers[i] = dist[t]
                is_target[t] = 0

    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open("/output/" + out_name, "w") as fh:
        fh.write("\n".join([str(a) for a in answers]))
        fh.write("\n")


if __name__ == "__main__":
    main()
