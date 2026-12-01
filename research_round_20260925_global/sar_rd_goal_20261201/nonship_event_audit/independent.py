"""Independent certificates for compatible-site and repeat-history counts."""
from functools import lru_cache
import networkx as nx


def min_cover(edges):
    unique=[]
    for s in sorted({frozenset(s) for s in edges},key=len):
        if not any(t<=s for t in unique):unique.append(s)
    @lru_cache(maxsize=None)
    def cover(remaining):
        if not remaining:return 0
        first=min(remaining,key=lambda i:len(unique[i]))
        return 1+min(cover(tuple(i for i in remaining if x not in unique[i])) for x in unique[first])
    return cover(tuple(range(len(unique))))


def history_flow(candidates,k):
    if not candidates:return 0
    g=nx.DiGraph()
    if k==1:
        for i,old in enumerate(candidates):
            g.add_edge("start",("now",i),capacity=1)
            for record in old:
                g.add_edge(("now",i),("old",record),capacity=1)
                g.add_edge(("old",record),"end",capacity=1)
    else:
        # Local overlaps in these two passes have exactly two available prior
        # dates. Route one unique observation per side through each current site.
        graph=nx.Graph()
        for old in candidates:
            days={day for day,_ in old}
            assert len(days)==2
            graph.add_edge(*days)
        side=nx.bipartite.color(graph)
        for i,old in enumerate(candidates):
            g.add_edge(("in",i),("out",i),capacity=1)
            for record in old:
                if side[record[0]]:
                    g.add_edge("start",("left",record),capacity=1)
                    g.add_edge(("left",record),("in",i),capacity=1)
                else:
                    g.add_edge(("out",i),("right",record),capacity=1)
                    g.add_edge(("right",record),"end",capacity=1)
    return int(nx.maximum_flow_value(g,"start","end"))
