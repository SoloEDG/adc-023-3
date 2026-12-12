"""Fixed-target actor/value loss, analytic recurrent reverse pass and momentum.

``evaluate``/``update`` train one segment at a time and truncate the backward
pass at each segment entry.  ``episode_result``/``update_episodes`` instead
train a closed episode as one unit: the reverse pass runs uninterrupted across
segment cuts, the initial hidden state is zero, and the target policy is the
caller's snapshot for the whole update.
"""
from dataclasses import dataclass
import math
from .model import Policy
from .fragments import Fragment, replay
from .correction import weights
from .targets import construct
from .episodes import Submission

@dataclass(frozen=True)
class TrainState:
    policy: Policy = Policy()
    momentum: tuple = (0.0,) * 7
    step: int = 0

@dataclass(frozen=True)
class Result:
    loss: float
    gradient: tuple
    targets: tuple
    advantages: tuple
    count: int


def frozen_loss(policy, fragment, target, advantage):
    _,_,logp,values,_ = replay(policy,fragment)
    n=len(values)
    return math.fsum(-lp*a+0.5*(v-y)**2 for lp,a,v,y in zip(logp,advantage,values,target))/n


def evaluate(policy, fragment):
    if fragment.version > policy.version:
        raise ValueError('future behavior version')
    hs,prev,logp,values,bootstrap = replay(policy, fragment)
    rho,c = weights(logp, tuple(r.behavior_logp for r in fragment.rows))
    ys,adv = construct(fragment.rows,values,bootstrap,rho,c)
    g=[0.0]*7
    carry=0.0
    wx,wh,b,wp,bp,wv,bv=policy.theta
    for i in range(len(hs)-1,-1,-1):
        row=fragment.rows[i];h=hs[i]
        p=policy.forward(row.observation,prev[i])[1]
        dz=(p-row.action)*adv[i]
        dv=values[i]-ys[i]
        g[3]+=dz*h;g[4]+=dz;g[5]+=dv*h;g[6]+=dv
        dh=dz*wp+dv*wv+carry
        da=dh*(1-h*h)
        g[0]+=da*row.observation;g[1]+=da*prev[i];g[2]+=da
        carry=da*wh
    n=len(hs)
    return Result(frozen_loss(policy,fragment,ys,adv),tuple(v/n for v in g),ys,adv,n)


def update(state, fragments, lr=0.01, beta=0.9):
    if not fragments or not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    results=tuple(evaluate(state.policy,f) for f in fragments)
    n=sum(r.count for r in results)
    gradient=tuple(math.fsum(r.gradient[j]*r.count for r in results)/n for j in range(7))
    momentum=tuple(beta*m+g for m,g in zip(state.momentum,gradient))
    theta=tuple(w-lr*m for w,m in zip(state.policy.theta,momentum))
    new=TrainState(Policy(state.policy.version+1,theta),momentum,state.step+1)
    return new,results


@dataclass(frozen=True)
class EpisodeResult:
    identity: tuple
    loss: float
    policy_loss: float
    value_loss: float
    gradient: tuple
    targets: tuple
    advantages: tuple
    count: int


def _episode_sequence(unit):
    if unit.pieces and unit.pieces[0].start != 0:
        raise ValueError('episode must start at position zero')
    return unit.rows, unit.versions


def _episode_fragment(unit):
    """Read-only fragment view used for one replay; shares the unit's rows."""
    return Fragment(unit.actor, unit.episode, 0, unit.version, 0.0, unit.rows)


def episode_result(policy, unit):
    """Full-episode training result against one fixed target snapshot."""
    rows, versions = _episode_sequence(unit)
    hs, prev, logp, values, bootstrap = replay(policy, _episode_fragment(unit))
    rho, c = weights(logp, tuple(r.behavior_logp for r in rows))
    ys, adv = construct(rows, values, bootstrap, rho, c)
    n = len(rows)
    policy_loss = math.fsum(-lp * a for lp, a in zip(logp, adv)) / n
    value_loss = math.fsum(0.5 * (v - y) ** 2 for v, y in zip(values, ys)) / n
    loss = policy_loss + value_loss
    g = [0.0] * 7
    carry = 0.0
    wx, wh, b, wp, bp, wv, bv = policy.theta
    for i in range(n - 1, -1, -1):
        row = rows[i]
        h = hs[i]
        p = policy.forward(row.observation, prev[i])[1]
        dz = (p - row.action) * adv[i]
        dv = values[i] - ys[i]
        # Every row is scored by the behavior logp it actually carries and the
        # target snapshot is fixed for the submission; no hidden state is
        # replayed as if the target policy had produced the episode.
        g[3] += dz * h; g[4] += dz; g[5] += dv * h; g[6] += dv
        dh = dz * wp + dv * wv + carry
        da = dh * (1 - h * h)
        g[0] += da * row.observation; g[1] += da * prev[i]; g[2] += da
        carry = da * wh
    return EpisodeResult(unit.identity, loss, policy_loss,
                         value_loss, tuple(v / n for v in g), ys, adv, n)


def _submission_units(state, submission):
    if isinstance(submission, Submission):
        units = submission.units
    else:
        units = tuple(submission)
    # Canonical order makes the transition-weighted sum independent of the
    # caller's arrival order; the caller still names the submission set.
    return tuple(sorted(units, key=lambda u: (u.actor, u.episode)))


def update_episodes(state, submission, lr=0.01, beta=0.9, targets=None):
    """One update over the caller's explicitly named complete episodes.

    The target policy is ``targets`` (defaulting to the state's policy at call
    entry) for the whole submission; behavior logp stays per generating row.
    Repeated sends of the same submission are numerically identical.  Use
    ``train_episodes`` when the per-transition targets and the gradient itself
    are part of the deliverable.
    """
    if not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    units = _submission_units(state, submission)
    if not units:
        raise ValueError('empty update')
    target = state.policy if targets is None else targets
    for unit in units:
        if any(v > target.version for v in unit.versions):
            raise ValueError('future behavior version')
    results = tuple(episode_result(target, u) for u in units)
    gradient, _ = aggregate(results)
    base = TrainState(Policy(max(target.version, state.policy.version),
                             target.theta),
                      state.momentum, state.step)
    new, _ = momentum_update(base, gradient, lr, beta)
    return new, results


def momentum_update(state, gradient, lr=0.01, beta=0.9):
    """One momentum step consuming an already aggregated gradient."""
    if not 0 <= beta < 1 or lr <= 0 or len(gradient) != 7:
        raise ValueError('invalid update')
    if not all(math.isfinite(g) for g in gradient):
        raise ValueError('invalid gradient')
    momentum = tuple(beta * m + g for m, g in zip(state.momentum, gradient))
    theta = tuple(w - lr * m for w, m in zip(state.policy.theta, momentum))
    return TrainState(Policy(state.policy.version + 1, theta), momentum,
                      state.step + 1), momentum


def aggregate(results):
    """Transition-weighted mean gradient and transition count."""
    if not results:
        raise ValueError('empty update')
    n = sum(r.count for r in results)
    if n <= 0:
        raise ValueError('empty update')
    return tuple(math.fsum(r.gradient[j] * r.count for r in results) / n
                 for j in range(7)), n


def train_episodes(state, submission, lr=0.01, beta=0.9, targets=None):
    """Deliver per-transition targets, policy/value loss, gradients, one step.

    The target snapshot is fixed for the whole submission, so an off-policy
    ratio is defined per row; momentum is built from the submission's own
    transition-weighted gradient, never from a cross-update order.  An explicit
    target may be newer than the state's policy, but never older.

    Returns ``(new_state, results, gradient, momentum)``.
    """
    target = state.policy if targets is None else targets
    if not 0 <= beta < 1 or lr <= 0:
        raise ValueError('invalid update')
    units = _submission_units(state, submission)
    if not units:
        raise ValueError('empty update')
    if targets is not None and targets.version < state.policy.version:
        raise ValueError('stale target snapshot')
    for unit in units:
        if any(v > target.version for v in unit.versions):
            raise ValueError('future behavior version')
    results = tuple(episode_result(target, u) for u in units)
    gradient, n = aggregate(results)
    base = TrainState(Policy(max(target.version, state.policy.version),
                             target.theta),
                      state.momentum, state.step)
    new, momentum = momentum_update(base, gradient, lr, beta)
    return new, results, gradient, momentum
