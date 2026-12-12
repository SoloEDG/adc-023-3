"""Episode-level asynchronous driver: one update per caller-named episode set.

Samplers return fragment pieces, not whole episodes.  A piece is buffered under
its identity and only complete episodes enter an update; the target policy is
one snapshot taken at the start of the call, while every row keeps the behavior
log probability of the version that really produced it.  Callers name the
episode set and, separately, the order between submissions.
"""
import time

from .episodes import FragmentBuffer, assemble
from .learner import (TrainState, aggregate, episode_result, momentum_update,
                      train_episodes)
from .publication import Publisher


class EpisodeDriver:
    def __init__(self, state, buffer=None):
        self.state = state
        self.publisher = Publisher(state.policy)
        self.buffer = FragmentBuffer() if buffer is None else buffer
        self.submissions = []

    def ingest(self, pieces):
        """Offer arrived pieces; rejections propagate to the caller."""
        accepted, seated = 0, []
        for piece in pieces:
            if self.buffer.offer(piece, self.publisher.snapshot().version):
                accepted += 1
                seated.append(piece.identity)
        return accepted, tuple(seated)

    def ready(self):
        return self.buffer.complete_identities()

    def update(self, identities, lr=0.01, beta=0.9):
        """One update over the caller's explicit complete-episode set."""
        target = self.publisher.snapshot()
        submission = assemble(self.buffer, identities)
        if any(v > target.version for v in submission.versions):
            raise ValueError('future behavior version')
        new, results, _, _ = train_episodes(
            TrainState(target, self.state.momentum, self.state.step),
            submission, lr, beta, target)
        gradient, count = aggregate(results)
        self.state = new
        self.publisher.publish(new.policy)
        self.submissions.append((target.version, tuple(submission.identities)))
        return {'step': new.step, 'version': new.policy.version,
                'target_version': target.version,
                'episodes': tuple(submission.identities),
                'behavior_versions': submission.versions,
                'transitions': count, 'momentum': new.momentum,
                'loss': [r.loss for r in results],
                'policy_loss': [r.policy_loss for r in results],
                'value_loss': [r.value_loss for r in results],
                'targets': [r.targets for r in results],
                'gradient': gradient, 'theta': new.policy.theta}


def drain(driver, sampler, identities, length_rounds, lr=0.01, beta=0.9):
    """Convenience loop: dispatch a snapshot, ingest each returned piece."""
    records = []
    for _ in range(length_rounds):
        sampler.dispatch(driver.publisher.snapshot())
    for _ in range(length_rounds * len(sampler.processes)):
        piece = sampler.receive()
        driver.ingest((piece,))
    if not identities:
        return records
    records.append(driver.update(identities, lr, beta))
    return records
