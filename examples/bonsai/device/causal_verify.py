"""Independent dense reference with the six-node, explicitly masked transport contract."""
import oracle

def accounting(s,graphs,queries,pairs):
    oracle.require(s["graphs"]==s["waits"]==graphs and s["nodes"]==6*graphs and
                   s["pd1_launches"]==s["pd"]==s["close_rc"]==0 and s["capacity"]==s["free"]==64<<20 and
                   s["pairs"]==pairs and s["h2d"]==queries*131072+graphs*393216 and
                   s["d2h"]==graphs*327680,"six-node causal kernel accounting")

if __name__=="__main__":
    oracle.check_stats=accounting
    oracle.main()
