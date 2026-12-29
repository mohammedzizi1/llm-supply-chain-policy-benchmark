from benchmark import Case
from functools import lru_cache
def rules(c):
    def cents(x):return int(round(100*x))
    def cost(s,q,t,d):
        n=s+c.inbound[t]+q-d
        return cents(c.c)*q+cents(c.k)*(q>0)+cents(c.h)*max(n,0)+cents(c.p)*max(-n,0)
    def immediate(s,q,t):
        return sum(cost(s,q,t,d) for d in c.demand(t))
    def quantity(s,t):
        return max(0,min(max(c.actions(s,t)),max(c.demand(t))-s-c.inbound[t]))
    def value(s,q,t):
        return 5*immediate(s,q,t)-(12*cents(c.c)*(s+c.inbound[t]+q) if t+1<c.T else 0)
    @lru_cache(None)
    def plan(s,t,left):
        if not left or t>=c.T:return (0,0)
        d=c.means[t]
        return min((cost(s,q,t,d)+plan(c.transition(s,q,t,d)[0],t+1,left-1)[0],q) for q in c.actions(s,t))
    return {'PFA':quantity,'CFA':lambda s,t:min(c.actions(s,t),key=lambda q:immediate(s,q,t)),
       'VFA':lambda s,t:min(c.actions(s,t),key=lambda q:value(s,q,t)),
       'DLA':lambda s,t:plan(s,t,3)[1]}
def pool():
    import random
    rng=random.Random(140142)
    for i in range(1,5001):
        family=rng.choice(['retail_inventory','production_backlog','returnable_packaging'])
        means=tuple(rng.randint(3,10) for _ in range(6))
        inbound=tuple(rng.randint(0,3) if family=='returnable_packaging' else 0 for _ in range(6))
        cap=tuple(rng.randint(4,12) for _ in range(6))
        yield Case(f'new-{i:04}',family,'backlog' if family=='production_backlog' else 'lost_sales',rng.randint(0,9),means,rng.randint(1,3),inbound,cap,24,rng.choice([1,2,3,4]),rng.choice([2,4,6,8,10]),rng.choice([.25,.5,1,1.5,2]),rng.choice([5,7,9,12,15]))
def balanced():
    from benchmark import evaluate
    n={k:0 for k in ['PFA','CFA','VFA','DLA']}
    for c in pool():
        if any(c.inbound[t] > min(c.demand(t-1)) for t in range(1,c.T)):continue
        v={k:evaluate(c,p) for k,p in rules(c).items()}
        a,b,*_=sorted(v,key=v.get)
        if n[a]<4 and v[b]>=1.01*v[a] and len(set(round(x,4) for x in v.values()))==4:
            n[a]+=1
            yield c
        if min(n.values())==4:return
    raise ValueError(n)
