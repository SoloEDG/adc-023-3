import json
import time

from .driver import EpisodeDriver
from .handoff import Samplers
from .learner import TrainState, update
from .publication import Publisher


def run(actors=2, rounds=4, length=8):
    state = TrainState()
    publication = Publisher(state.policy)
    reports = []
    start = time.perf_counter()
    with Samplers(actors, rounds, length) as sampling:
        for r in range(rounds):
            # Alternating old/new snapshots exercises genuine behavior lag.
            chosen = publication.snapshot() if r % 2 == 0 else old
            old = publication.snapshot()
            sampling.dispatch(chosen)
            batch = [sampling.receive() for _ in range(actors)]
            batch.sort(key=lambda f: f.identity)
            state, results = update(state, batch)
            publication.publish(state.policy)
            reports.append({'step': state.step, 'version': state.policy.version,
                            'behavior_versions': [f.version for f in batch],
                            'identities': [f.identity for f in batch],
                            'transitions': sum(r.count for r in results),
                            'loss': [r.loss for r in results]})
        pids = sorted(sampling.pids)
    return {'sampler_pids': pids, 'reports': reports, 'theta': state.policy.theta,
            'momentum': state.momentum, 'seconds': time.perf_counter() - start}


def run_episodes(actors=2, waves=6, length=8):
    """Episode-level demo: pieces arrive interleaved, whole episodes train.

    Every wave dispatches the latest snapshot to all actors and collects one
    piece from each, so one wave can complete several episodes.  Each update
    names the closed episodes that became available in that wave and uses the
    snapshot published before the wave as its single target.
    """
    driver = EpisodeDriver(TrainState())
    reports = []
    start = time.perf_counter()
    with Samplers(actors, waves, length) as sampling:
        for wave in range(waves):
            sampling.dispatch(driver.publisher.snapshot())
            arrivals = [sampling.receive() for _ in range(actors)]
            arrivals.sort(key=lambda f: f.identity)
            accepted, seated = driver.ingest(arrivals)
            ready = driver.ready()
            already = {tuple(e) for r in reports for e in r['episodes']}
            chosen = [key for key in ready if key not in already]
            chosen = sorted(chosen)
            if not chosen:
                reports.append({'wave': wave, 'accepted': accepted,
                                'seated': seated, 'episodes': (),
                                'waiting': [list(s.identity) for s in
                                            driver.buffer.statuses()
                                            if not s.complete],
                                'behavior_versions': [f.version for f in arrivals]})
                continue
            record = dict(driver.update(chosen))
            record['wave'] = wave
            record['accepted'] = accepted
            record['seated'] = seated
            record['targets_count'] = sum(len(t) for t in record['targets'])
            reports.append(record)
        pids = sorted(sampling.pids)
    return {'sampler_pids': pids, 'reports': reports,
            'theta': driver.state.policy.theta,
            'momentum': driver.state.momentum,
            'buffer': {'stored': driver.buffer.stored,
                       'resends': driver.buffer.resends,
                       'rejections': driver.buffer.rejections},
            'waiting': [{'episode': list(s.identity), 'reason': s.reason,
                         'pieces': s.pieces}
                        for s in driver.buffer.statuses() if not s.complete],
            'seconds': time.perf_counter() - start}


if __name__ == '__main__':
    print(json.dumps(run_episodes(), indent=2))
