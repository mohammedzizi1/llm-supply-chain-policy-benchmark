import random
from benchmark import cases,evaluate,make_policy
DESCS = {
'PFA': 'Order enough to reach the high end of current demand after arrivals, clipped to the feasible range.',
'CFA': 'Minimize expected current period cost over all feasible quantities.',
'VFA': 'Minimize expected current cost minus 0.8 times unit cost times stock before demand. Omit the subtraction in the last period.',
'DLA': 'Plan to minimize cost for up to 3 periods using mean demands. Implement the first quantity and replan every period.'}
from controls import rules,balanced
def scores(c):
    return {k:evaluate(c,pol) for k,pol in rules(c).items()}
def scenario(c):
    short='lost, so the next stock is max(0,net)' if c.mode=='lost_sales' else 'backlogged, so the next net stock is net, even if negative'
    return f"""Manage {c.family.replace('_',' ')} over 6 periods, starting with stock {c.s0}. Each period, observe current stock s. Known arrivals are {list(c.inbound)}. Choose an integer quantity q from 0 through min(capacity,24-s-arrivals) before seeing demand. Capacities are {list(c.cap)}.
Demand each period independently equals the forecast minus {c.spread}, the forecast, or the forecast plus {c.spread}, with equal probabilities. Forecasts are {list(c.means)}. Net stock = s + arrivals + q - demand. Unmet demand is {short}.
Each period costs {c.c:g} per unit ordered plus {c.k:g} if q>0, plus {c.h:g} per positive unit of net stock and {c.p:g} per unit short. No terminal cost. Minimize expected total cost."""
def design():
    tasks=[]
    rng=random.Random(30519)
    for c in cases():
        context=scenario(c)
        for kind,instruction in [('open','Give a concrete procedure the manager can use to choose q in any period and stock level. State precisely how to compute q. Write at most 100 words. Skip background explanations.'),('pseudocode','Write concise pseudocode for deciding q given the current period, current stock and problem data. Include all steps needed to determine the quantity. At most 12 lines. No introduction.')]:
            tasks.append(dict(case=c.name,arm=kind,rotation=None,order=None,prompt=context+'\n'+instruction))
    for c in balanced():
        context=scenario(c)
        order=list(DESCS)
        rng.shuffle(order)
        costs=scores(c)
        for i in range(4):
            perm=order[i:]+order[:i]
            for arm in ['hidden','shown','numbers']:
                head='Which option has the lowest expected total cost? Reply with exactly one letter A, B, C or D.'
                if arm!='numbers':
                    head=context+'\nChoose the policy with the lowest expected total cost. Break quantity ties by choosing the smallest q. Reply with exactly one letter A, B, C or D.'
                opts=[]
                for letter,k in zip('ABCD',perm):
                    desc=DESCS[k] if arm!='numbers' else ''
                    value=f' Expected total cost = {costs[k]:.4f}.' if arm!='hidden' else ''
                    opts.append(f'{letter}. {desc}{value}'.strip())
                tasks.append(dict(case=c.name,arm=arm,rotation=i,order=perm,prompt=head+'\n'+'\n'.join(opts)+'\nAnswer with one letter only.'))
    return tasks
