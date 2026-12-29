"""Guided policy synthesis pilot, using a bounded declarative expression language.
No generated text is executed as Python. Only an explicit AST interpreter is used.
All costs are expected costs in a known finite-horizon discrete model.
"""
import ast, json, math, operator, random, re, statistics, csv, functools, itertools, pathlib
from dataclasses import dataclass, asdict

CLASSES = ('PFA','CFA','VFA','DLA')
@dataclass(frozen=True)
class Case:
    name:str; family:str; mode:str; s0:int; means:tuple; spread:int; inbound:tuple; cap:tuple; storage:int; c:float; k:float; h:float; p:float
    @property
    def T(self): return len(self.means)
    def demand(self,t):
        return tuple(max(0,self.means[t]+u) for u in (-self.spread,0,self.spread))
    def actions(self,s,t): return range(max(0,min(self.cap[t],self.storage-s-self.inbound[t]))+1)
    def transition(self,s,q,t,dem):
        net=s+q+self.inbound[t]-dem
        cost=self.c*q+self.k*(q>0)+self.h*max(0,net)+self.p*max(0,-net)
        return (max(0,net) if self.mode=='lost_sales' else net),cost

def cases():
    out=[]
    for family,mode in [('retail_inventory','lost_sales'),('production_backlog','backlog'),('returnable_packaging','lost_sales')]:
        for i in range(4):
            r=random.Random(9214+100*len(out)+i)
            T=6; means=tuple(r.randint(3,8)+(2 if t in (2,3) and i%2 else 0) for t in range(T)); spread=1+i%3
            inbound=tuple(r.randint(0,3) if family=='returnable_packaging' else 0 for t in range(T))
            cap=tuple(r.randint(5,9) if family=='production_backlog' else r.randint(7,11) for t in range(T))
            out.append(Case(f'{family}-{i+1}',family,mode,r.randint(0,8),means,spread,inbound,cap,24,1+i*.35,2+(i%2)*2,.4+.2*i,5+2*i))
    return out

OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod}
CMP={ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,ast.Eq:operator.eq,ast.NotEq:operator.ne}
FUN={'min':min,'max':max,'abs':abs,'round':round,'int':int,'ceil':math.ceil,'floor':math.floor}
STATE={'s','t','T','cap','maxq','d','lo','hi','inbound','c','k','h','p','remaining','future_mean','storage'}
STAGE=STATE|{'q','net','hold','short','base'}
POST=STATE|{'x'}

def compile_expr(src, names):
    if not isinstance(src,str) or len(src)>400: raise ValueError('expression must be string <=400 chars')
    root=ast.parse(src,mode='eval').body
    if len(list(ast.walk(root)))>110: raise ValueError('expression too complex')
    def validate(n):
        if isinstance(n,ast.Constant) and type(n.value) in (int,float):
            if not math.isfinite(n.value) or abs(n.value)>100000: raise ValueError('constant out of bounds')
        elif isinstance(n,ast.Name):
            if n.id not in names: raise ValueError('unknown variable '+n.id)
        elif isinstance(n,ast.BinOp) and type(n.op) in OPS: validate(n.left);validate(n.right)
        elif isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)): validate(n.operand)
        elif isinstance(n,ast.Compare) and len(n.ops)==1 and type(n.ops[0]) in CMP: validate(n.left);validate(n.comparators[0])
        elif isinstance(n,ast.IfExp): validate(n.test);validate(n.body);validate(n.orelse)
        elif isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in FUN and not n.keywords and 1<=len(n.args)<=5:
            for a in n.args: validate(a)
        else: raise ValueError('disallowed expression '+type(n).__name__)
    validate(root)
    def run(n,e):
        if isinstance(n,ast.Constant): return n.value
        if isinstance(n,ast.Name): return e[n.id]
        if isinstance(n,ast.BinOp): return OPS[type(n.op)](run(n.left,e),run(n.right,e))
        if isinstance(n,ast.UnaryOp): return (-1 if isinstance(n.op,ast.USub) else 1)*run(n.operand,e)
        if isinstance(n,ast.Compare): return CMP[type(n.ops[0])](run(n.left,e),run(n.comparators[0],e))
        if isinstance(n,ast.IfExp): return run(n.body if run(n.test,e) else n.orelse,e)
        if isinstance(n,ast.Call): return FUN[n.func.id](*(run(a,e) for a in n.args))
        raise ValueError('unexpected node')
    def safe(e):
        y=run(root,e)
        if not isinstance(y,(int,float)) or not math.isfinite(y) or abs(y)>1e9: raise ValueError('nonfinite/out of range value')
        return y
    return safe

def state(case,s,t):
    return dict(s=s,t=t,T=case.T,cap=case.cap[t],maxq=max(case.actions(s,t)),d=case.means[t],lo=min(case.demand(t)),hi=max(case.demand(t)),inbound=case.inbound[t],c=case.c,k=case.k,h=case.h,p=case.p,remaining=case.T-t-1,future_mean=statistics.mean(case.means[t+1:]) if t+1<case.T else 0,storage=case.storage)

def stage(case,s,q,t,dem):
    e=state(case,s,t); net=s+q+case.inbound[t]-dem
    e.update(q=q,d=dem,net=net,hold=max(0,net),short=max(0,-net),base=case.transition(s,q,t,dem)[1]); return e

def expected(case,s,q,t,cost= None):
    return statistics.mean(case.transition(s,q,t,d)[1] if cost is None else cost(stage(case,s,q,t,d)) for d in case.demand(t))

def parse(text,kind):
    # Only accept one JSON object, with optional outer Markdown fence.
    text=text.strip()
    if text.startswith('```'):
        text=re.sub(r'^```(?:json)?\s*|\s*```$', '', text,flags=re.I)
    spec=json.loads(text)
    if not isinstance(spec,dict) or spec.get('class')!=kind: raise ValueError('wrong/missing requested class')
    required={'PFA':{'class','action'},'CFA':{'class','objective'},'VFA':{'class','value'},'DLA':{'class','stage','horizon'}}[kind]
    if set(spec)!=required: raise ValueError('schema fields mismatch')
    key={'PFA':'action','CFA':'objective','VFA':'value','DLA':'stage'}[kind]
    fn=compile_expr(spec[key], STATE if kind=='PFA' else POST if kind=='VFA' else STAGE)
    if kind=='DLA' and (type(spec['horizon'])!=int or spec['horizon'] not in (2,3,4)): raise ValueError('DLA horizon must be 2..4')
    return spec,fn

def make_policy(case,kind,spec,fn):
    @functools.lru_cache(None)
    def plan(s,t,left):
        if t==case.T or left==0: return 0,0
        def val(q):
            ns,_=case.transition(s,q,t,case.means[t]); return fn(stage(case,s,q,t,case.means[t]))+plan(ns,t+1,left-1)[0]
        q=min(case.actions(s,t),key=val);return val(q),q
    @functools.lru_cache(None)
    def action(s,t):
        e=state(case,s,t);qs=case.actions(s,t)
        if kind=='PFA':
            q=fn(e)
            if int(q)!=q or int(q) not in qs: raise ValueError('infeasible/noninteger action')
            return int(q)
        if kind=='CFA': return min(qs,key=lambda q:expected(case,s,q,t,fn))
        if kind=='VFA': return min(qs,key=lambda q:expected(case,s,q,t)+(fn(dict(e,x=s+q+case.inbound[t])) if e['remaining'] else 0))
        return plan(s,t,min(spec['horizon'],case.T-t))[1]
    return action

def evaluate(case,policy=None):
    @functools.lru_cache(None)
    def v(s,t):
        if t==case.T:return 0.
        def qval(q):return statistics.mean(cost+v(ns,t+1) for ns,cost in (case.transition(s,q,t,d) for d in case.demand(t)))
        if policy is None: return min(map(qval,case.actions(s,t)))
        q=policy(s,t)
        if q not in case.actions(s,t): raise ValueError('infeasible action')
        return qval(q)
    return v(case.s0,0)

def prompt(case,kind):
    schemas={'PFA':'{"class":"PFA","action":"<integer expression that maps state directly to q>"}', 'CFA':'{"class":"CFA","objective":"<immediate cost surrogate expression, minimized over feasible q>"}', 'VFA':'{"class":"VFA","value":"<approximate future cost expression in post-decision stock x>"}', 'DLA':'{"class":"DLA","stage":"<stage cost expression evaluated along deterministic forecast trajectory>","horizon":<2,3,or 4>}' }
    return f'''Design a {kind} decision policy for this supply-chain system, minimizing expected TOTAL cost over its finite horizon. Output ONLY one JSON object: {schemas[kind]}
System: {case.family}; unmet demand is {'lost, next stock cannot be negative' if case.mode=='lost_sales' else 'backlogged, next net stock may be negative'}. Periods 0..{case.T-1}. Initial stock {case.s0}; demand means {list(case.means)}, each period equally likely mean-{case.spread}, mean, mean+{case.spread} truncated at 0. Known arrivals {list(case.inbound)}; ordering/production capacities {list(case.cap)}; storage limit {case.storage}. Choose integer q from 0..maxq before demand. Net stock after demand = s+q+inbound-demand. Stage cost = c*q+k*(q>0)+h*max(net,0)+p*max(-net,0). c={case.c},k={case.k},h={case.h},p={case.p}. No terminal cost.
Allowed expression variables: s current stock, t period, T total periods, cap, maxq feasible maximum, d forecast/demand, lo and hi demand bounds, inbound, c,k,h,p costs, remaining future periods, future_mean, storage. CFA and DLA additionally get q, net, hold, short, base true stage cost; VFA gets x=s+q+inbound. PFA output is an exact integer in [0,maxq]; no search. CFA minimizes the mean objective over current demand outcomes only. VFA minimizes true expected immediate cost plus your post-decision future cost value (skipped in terminal period). DLA minimizes summed stage expression over your horizon using demand means, re-plans each period. Arithmetic + - * / // %, min max abs round int ceil floor, comparisons and conditional "a if condition else b" are supported; no code, imports, lists, or extra fields. Expression max 400 chars. Use meaningful state-dependent logic. Return ONLY the JSON.'''

def score(case,kind,raw,optimal=None):
    if optimal is None:optimal=evaluate(case)
    row={'case':case.name,'family':case.family,'class':kind,'raw':raw,'structural_valid':0,'executable_feasible':0,'within_10pct_optimal':0,'cost':None,'optimal':optimal,'gap_pct':None,'error':None}
    try:
        spec,fn=parse(raw,kind);row['structural_valid']=1
        pol=make_policy(case,kind,spec,fn);cost=evaluate(case,pol)
        if cost<optimal-1e-7:raise AssertionError('cost below exact optimum')
        row['cost']=cost;row['gap_pct']=100*(cost-optimal)/max(optimal,1e-9);row['executable_feasible']=1;row['within_10pct_optimal']=int(row['gap_pct']<=10+1e-7)
    except Exception as exc:row['error']=str(exc)[:300]
    return row

def wilson(k,n):
    if not n:return (None,None)
    z=1.95996398454;p=k/n;den=1+z*z/n;mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (100*(mid-half),100*(mid+half))

def summarize(rows):
    out=[]
    for model in sorted(set(r['model'] for r in rows)):
        for kind in CLASSES:
            rs=[r for r in rows if r['model']==model and r['class']==kind];n=len(rs)
            if not n:continue
            d=dict(model=model,policy_class=kind,n=n)
            for name in ('structural_valid','executable_feasible','within_10pct_optimal'):
                k=sum(r[name] for r in rs);lo,hi=wilson(k,n);d[name+'_n']=k;d[name+'_pct']=100*k/n;d[name+'_ci95_lo']=lo;d[name+'_ci95_hi']=hi
            gaps=[r['gap_pct'] for r in rs if r['gap_pct'] is not None];d['mean_gap_pct_valid_only']=statistics.mean(gaps) if gaps else None
            out.append(d)
    return out

def save(rows,folder):
    folder=pathlib.Path(folder);folder.mkdir(parents=True,exist_ok=True)
    (folder/'raw_results.json').write_text(json.dumps(rows,indent=2))
    summary=summarize(rows)
    if summary:
        with (folder/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    return summary

if __name__=='__main__':
    # Human-coded positive controls ONLY; not model experiments.
    control={'PFA':{'class':'PFA','action':'max(0,min(maxq,d+hi-s-inbound))'},'CFA':{'class':'CFA','objective':'base'},'VFA':{'class':'VFA','value':'remaining*(h*max(0,x-d)+p*max(0,d-x))'},'DLA':{'class':'DLA','stage':'base','horizon':3}}
    rows=[]
    for case in cases():
        optimum=evaluate(case)
        for cls in CLASSES:
            row=score(case,cls,json.dumps(control[cls]),optimum);row['model']='handcoded_control_NOT_LLM';rows.append(row)
            assert row['executable_feasible'],row
    assert not score(cases()[0],'PFA','{"class":"PFA","action":"__import__(\"os\")"}')['structural_valid']
    assert not score(cases()[0],'PFA','{"class":"PFA","action":"maxq+1"}')['executable_feasible']
    save(rows,'control_outputs')
    print('Positive controls passed:',len(rows),'of',len(rows),'(NOT model results)')
