"""Exact inventory costs for the four rules in the policy selection experiment.

Each period starts with stock s. A known delivery arrives, the manager orders
q units, then an independent demand shock occurs. The policy receives (s, t)
with zero-based t. Costs are rational numbers to preserve exact action ties.
"""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

Policy = Callable[[int, int], int]


@dataclass(frozen=True)
class Inventory:
    """A finite-horizon instance in the notation of selection_costs.json.

    s0 is the initial stock. The forecast, delivery and order limit in period
    t are means[t], inbound[t] and cap[t]. The four cost coefficients are unit
    purchase c, fixed order k, holding h and shortage p. In backlog mode,
    negative stock carries into the next period. Lost sales incur the same
    shortage charge but leave no outstanding demand.
    """

    s0: int
    means: tuple[int, ...]
    spread: int
    inbound: tuple[int, ...]
    cap: tuple[int, ...]
    storage: int
    c: Fraction | int | float
    k: Fraction | int | float
    h: Fraction | int | float
    p: Fraction | int | float
    mode: str = "lost_sales"

    def __post_init__(self):
        if self.mode not in {"lost_sales", "backlog"}:
            raise ValueError("mode must be 'lost_sales' or 'backlog'")
        if not self.means or len(self.inbound) != len(self.means) or len(self.cap) != len(self.means):
            raise ValueError("means, inbound and cap need the same positive length")
        for field in ("means", "inbound", "cap"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        quantities = (self.spread, self.storage, *self.means, *self.inbound, *self.cap)
        if any(type(n) is not int or n < 0 for n in quantities):
            raise ValueError("inventory parameters must be nonnegative integers")
        if type(self.s0) is not int or self.s0 > self.storage or (self.s0 < 0 and self.mode == "lost_sales"):
            raise ValueError("invalid initial stock")
        for field in ("c", "k", "h", "p"):
            amount = Fraction(str(getattr(self, field)))
            if amount < 0:
                raise ValueError("cost coefficients must be nonnegative")
            object.__setattr__(self, field, amount)

    def demands(self, t: int) -> tuple[int, ...]:
        """Three equally likely outcomes. Repeated values retain their mass."""
        m = self.means[t]
        return max(0, m - self.spread), m, m + self.spread

    def orders(self, s: int, t: int) -> range:
        """Known arrivals take priority over discretionary orders."""
        room = self.storage - s - self.inbound[t]
        return range(max(0, min(room, self.cap[t])) + 1)

    def step(self, s: int, t: int, q: int, demand: int) -> tuple[int, Fraction]:
        """Return next stock and realized cost for a feasible order."""
        if type(q) is not int or q not in self.orders(s, t):
            raise ValueError(f"infeasible order {q!r} at t={t}, stock={s}")
        net = s + self.inbound[t] + q - demand
        cost = self.c * q + self.k * (q > 0) + self.h * max(net, 0) + self.p * max(-net, 0)
        return (net if self.mode == "backlog" else max(net, 0)), cost


def expected_cost(problem: Inventory, policy: Policy | None = None) -> Fraction:
    """Evaluate a deterministic policy, or minimize over orders when omitted.

    For each feasible order, average current cost plus continuation value over
    demand. Minimization happens *outside* that average because the manager
    must order before observing demand. There is no terminal cost.
    """
    @cache
    def value(s, t):
        if t == len(problem.means):
            return Fraction(0)

        def order_cost(q):
            total = Fraction(0)
            for demand in problem.demands(t):
                stock, cost = problem.step(s, t, q, demand)
                total += cost + value(stock, t + 1)
            return total / 3

        if policy is None:
            return min(order_cost(q) for q in problem.orders(s, t))
        return order_cost(policy(s, t))

    return value(problem.s0, 0)


def menu(problem: Inventory) -> dict[str, Policy]:
    """Build the four published rules. Equal objectives favor smaller orders.

    The labels describe these specific implementations. Their performance
    cannot characterize every policy in the corresponding class.
    """
    def high_demand(s, t):
        target = max(problem.demands(t)) - s - problem.inbound[t]
        return max(0, min(target, problem.orders(s, t)[-1]))

    def immediate(s, t, q):
        return sum(problem.step(s, t, q, d)[1] for d in problem.demands(t)) / 3

    def myopic(s, t):
        return min(problem.orders(s, t), key=lambda q: immediate(s, t, q))

    def stock_credit(s, t):
        # Credit pre-demand inventory at 80% of unit cost until the last period.
        credit = Fraction(4, 5) * problem.c if t + 1 < len(problem.means) else 0

        def objective(q):
            return immediate(s, t, q) - credit * (s + problem.inbound[t] + q)

        return min(problem.orders(s, t), key=objective)

    @cache
    def plan(s, t, remaining):
        if remaining == 0 or t == len(problem.means):
            return Fraction(0), 0

        def forecast_cost(q):
            stock, cost = problem.step(s, t, q, problem.means[t])
            future, _ = plan(stock, t + 1, remaining - 1)
            return cost + future

        return min((forecast_cost(q), q) for q in problem.orders(s, t))

    def lookahead(s, t):
        # Apply only the first decision and replan at the next observed stock.
        return plan(s, t, 3)[1]

    return {"PFA": high_demand, "CFA": myopic, "VFA": stock_credit, "DLA": lookahead}
