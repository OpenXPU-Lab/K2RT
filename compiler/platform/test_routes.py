"""Only for mock collection. Synthetic boundaries are not hardware data."""
from copy import deepcopy
from routes import budget, choose, require


def tests(profile,ir,plan):
    key = profile["key"]
    require(key["backend"]=="mock" and choose(key,profile)["route"]=="pd0", "mock decision")
    require(choose(key,None)["route"]=="pd0", "default")
    small = dict(key,budget=budget(ir,plan,54_000_128))
    require(choose(small,None)["route"]=="rows", "capacity")
    denied = []
    try:
        choose(dict(key,budget=budget(ir,plan,1<<20)),None)
    except ValueError:
        denied.append("no capacity")
    for path, value in [
        (("key","shape"), [31,896]),
        (("key","platform","files","k2rt-tensor-worker"), "stale"),
        (("key","program"),"other kernel"),
        (("arms",1,"route"),"pd0"),
        (("arms",2,"pair"),0),
        (("arms",3,"released","pd",0,"waits"),7),
        (("arms",0,"loaded","pd",0,"h2d_bytes"),0),
        (("arms",1,"requests",2,"max_normalized_error"),2),
        (("arms",1,"requests",1,"output"),"0"*64),
        (("arms",1,"requests",3,"graph_begin"),-1),
        (("arms",2,"closed"),False)]:
        p = deepcopy(profile)
        obj = p
        for k in path[:-1]:
            obj = obj[k]
        obj[path[-1]]=value
        try:
            choose(key,p)
        except ValueError:
            denied.append(list(path))
        else:
            raise AssertionError(path)
    require(len(denied)==12, "negative controls")
    return dict(rejected=denied, mock_auto="pd0", low_budget="rows")
