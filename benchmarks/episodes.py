"""Episode-level benchmark: same protocol as ``benchmarks.run``.

Seed 23, 32 samplers, 16 pieces each, at most 8 steps per piece.  Episodes that
are still open after the last piece are left waiting and do not enter the
update.  Behavior pieces alternate between two real snapshots, so a closed
episode can span versions.

Reported numbers
----------------
``episode path``: the whole path the caller actually uses (offering pieces into
the identity buffer, assembling the named complete episodes, one update).  Its
memory scope starts at input construction and ends while the returned result is
still alive, so original inputs and results are both counted.

``reference``: a same-semantic whole-episode reference, i.e. the prebuilt
complete episodes as single uncut fragments through the original update, under
the normal documentation's metering basis (inputs prebuilt, learner update only,
allocation peak a separate run).

The episode path is also run twice over the same input objects, once with each
piece sent and once with every piece sent again; retained-object counts must be
identical and the peak may only move by interpreter jitter.

Object bookkeeping counts raw ``Transition`` objects actually retained by
business positions; metadata and reference occupancy is reported separately as
a byte peak.
"""
import gc
import json
import platform
import statistics
import sys
import time
import tracemalloc

from arl.episodes import EpisodeUnit, FragmentBuffer, Submission, assemble
from arl.fragments import Fragment, Transition
from arl.learner import TrainState, aggregate, episode_result, momentum_update, update
from arl.model import Policy
from arl.sampling import Actor

SEED = 23
ACTORS = 32
PIECES = 16
LENGTH = 8
ROUNDS = 5


def behavior_policies():
    """Two real snapshots used while collecting pieces."""
    return (Policy(0, (0.4, 0.55, -0.1, 0.7, 0.1, 0.6, -0.05)),
            Policy(1, (0.55, 0.35, 0.05, 0.45, 0.2, 0.75, -0.15)))


def target_policy():
    """The single snapshot taken when the measured training starts."""
    return Policy(2, (0.5, 0.45, -0.02, 0.6, 0.15, 0.65, -0.1))


def build_pieces(policies):
    pieces = []
    call = 0
    for actor_id in range(ACTORS):
        actor = Actor(actor_id, SEED)
        for _ in range(PIECES):
            pieces.append(actor.sample(policies[call % 2], LENGTH))
            call += 1
    return tuple(pieces)


def whole_episodes(pieces):
    groups = {}
    for piece in pieces:
        groups.setdefault((piece.actor, piece.episode), []).append(piece)
    out = []
    for key in sorted(groups):
        rows = tuple(row for piece in groups[key] for row in piece.rows)
        closed = rows[-1].terminated or rows[-1].truncated
        closed = closed and groups[key][0].start == 0
        closed = closed and all(
            a.start + len(a.rows) == b.start
            for a, b in zip(groups[key], groups[key][1:]))
        if not closed:
            continue
        out.append(Fragment(key[0], key[1], 0, max(p.version for p in groups[key]),
                            0.0, rows))
    return tuple(out)


def complete_identities(buffer):
    return buffer.complete_identities()


def transition_ids(roots=()):
    """Transition objects reachable from ``roots`` (or all live objects)."""
    if not roots:
        return {id(obj) for obj in gc.get_objects() if isinstance(obj, Transition)}
    seen, out = set(), set()

    def walk(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, Transition):
            out.add(id(obj))
            return
        if isinstance(obj, (tuple, list, set, frozenset)):
            for item in obj:
                walk(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                walk(item)
        elif hasattr(obj, '__dict__'):
            for item in vars(obj).values():
                walk(item)

    walk(roots)
    return out


def container_bytes(obj, seen=None, skip=(Transition,)):
    """Metadata and reference bytes, not bytes of shared transition rows."""
    if isinstance(obj, skip):
        return 0
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, (tuple, list, frozenset, set)):
        total += sum(container_bytes(x, seen, skip) for x in obj)
    elif isinstance(obj, dict):
        total += sum(container_bytes(k, seen, skip) + container_bytes(v, seen, skip)
                     for k, v in obj.items())
    elif isinstance(obj, (EpisodeUnit, Submission, FragmentBuffer)):
        total += sum(container_bytes(v, seen, skip) for v in vars(obj).values())
    return total


def offer_all(buffer, pieces):
    for piece in pieces:
        buffer.offer(piece)


def episode_update(state, submission, target):
    results = tuple(episode_result(target, unit) for unit in submission.units)
    gradient, count = aggregate(results)
    base = TrainState(target, state.momentum, state.step)
    new, momentum = momentum_update(base, gradient)
    return new, results, count, momentum


def timed_episode_round(state, pieces, target):
    buffer = FragmentBuffer()
    offer_all(buffer, pieces)
    submission = assemble(buffer, complete_identities(buffer))
    new, results, _, _ = episode_update(state, submission, target)
    return new, results, submission, buffer


def bench():
    policies = behavior_policies()
    target = target_policy()

    reference_input = build_pieces(policies)
    input_transitions = sum(len(p.rows) for p in reference_input)
    whole = whole_episodes(reference_input)
    base = TrainState(target)

    # Warm once, then five timed rounds of the full episode path.
    timed_episode_round(base, reference_input, target)
    episode_times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        timed_episode_round(base, reference_input, target)
        episode_times.append(time.perf_counter() - start)

    # Same-semantic reference over prebuilt whole episodes.
    update(base, whole)
    reference_times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        update(base, whole)
        reference_times.append(time.perf_counter() - start)

    # Numeric agreement against the one-shot whole-episode reference.
    episode_new, episode_results, submission, buffer = timed_episode_round(
        base, reference_input, target)
    reference_new, reference_results = update(base, whole)
    numeric_error = max(
        [abs(a - b) for a, b in zip(episode_new.policy.theta,
                                    reference_new.policy.theta)]
        + [abs(a - b) for a, b in zip(episode_new.momentum,
                                      reference_new.momentum)]
        + [abs(a - b) for x, y in zip(episode_results, reference_results)
           for a, b in zip(x.targets, y.targets)]
        + [abs(a - b) for x, y in zip(episode_results, reference_results)
           for a, b in zip(x.advantages, y.advantages)])

    # Independent peak: episode path, from input construction to live result.
    gc.collect()
    tracemalloc.start()
    live_pieces = build_pieces(policies)
    live_new, live_results, live_submission, live_buffer = timed_episode_round(
        base, live_pieces, target)
    episode_peak_current, episode_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    live_input_ids = {id(row) for p in live_pieces for row in p.rows}
    live_store_ids = {id(row) for p in live_buffer.accepted_fragments()
                      for row in p.rows}
    live_unit_ids = {id(row) for u in live_submission.units for row in u.rows}
    episode_working_ids = transition_ids((live_pieces, live_buffer,
                                          live_submission, live_results))

    # Peak with the same prebuilt pieces sent once, then twice.  Both runs use
    # the same input objects, so only the redundant delivery differs.
    resend_source = build_pieces(policies)
    gc.collect()
    tracemalloc.start()
    once_buffer = FragmentBuffer()
    offer_all(once_buffer, resend_source)
    once_submission = assemble(once_buffer, complete_identities(once_buffer))
    once_new, once_results, _, _ = episode_update(base, once_submission, target)
    _, once_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del once_buffer, once_submission, once_new, once_results

    gc.collect()
    tracemalloc.start()
    resend_buffer = FragmentBuffer()
    offer_all(resend_buffer, resend_source)
    # Every piece is offered a second time; nothing new may be retained.
    offer_all(resend_buffer, resend_source)
    resend_submission = assemble(resend_buffer, complete_identities(resend_buffer))
    resend_new, resend_results, _, _ = episode_update(
        base, resend_submission, target)
    _, resend_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    resend_working_ids = transition_ids((resend_source, resend_buffer,
                                         resend_submission, resend_results))
    resend_input_ids = {id(row) for p in resend_source for row in p.rows}
    resend_store_ids = {id(row) for p in resend_buffer.accepted_fragments()
                        for row in p.rows}
    resend_unit_ids = {id(row) for u in resend_submission.units for row in u.rows}
    resend_stored = len(resend_store_ids)

    # Independent peak: reference scope, learner only, prebuilt input, result
    # held alive as in the normal protocol.
    reference_pieces = build_pieces(policies)
    reference_whole = whole_episodes(reference_pieces)
    gc.collect()
    tracemalloc.start()
    reference_out = update(base, reference_whole)
    _, reference_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del reference_out

    # Separate byte peak for metadata and reference occupancy: offer/assemble
    # only, over already-built input rows, so no transition body is counted.
    gc.collect()
    tracemalloc.start()
    meta_buffer = FragmentBuffer()
    offer_all(meta_buffer, reference_pieces)
    meta_submission = assemble(meta_buffer, complete_identities(meta_buffer))
    _, metadata_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    metadata_bytes = (container_bytes(meta_submission)
                      + container_bytes(meta_buffer))
    del meta_submission, meta_buffer

    peak_delta = resend_peak - once_peak

    del live_results, resend_results

    return {
        'environment': platform.platform(),
        'python': platform.python_version(),
        'protocol': {'seed': SEED, 'actors': ACTORS, 'pieces_per_actor': PIECES,
                     'max_length': LENGTH, 'warmup_rounds': 1,
                     'timed_rounds': ROUNDS},
        'input': {
            'pieces': len(reference_input),
            'transitions': input_transitions,
            'closed_episodes': len(submission.units),
            'closed_transitions': submission.transitions,
            'waiting_episodes': len({(p.actor, p.episode) for p in reference_input})
            - len(submission.units),
            'closed_episodes_mixing_behavior_versions':
            sum(1 for u in submission.units if len(set(u.versions)) > 1),
        },
        'numeric_max_abs_error_vs_whole_reference': numeric_error,
        'median_seconds': {
            'episode_path': statistics.median(episode_times),
            'reference_whole_episode': statistics.median(reference_times)},
        'all_seconds': {'episode_path': episode_times,
                        'reference_whole_episode': reference_times},
        'traced_peak_bytes': {
            'episode_path_input_to_live_result': episode_peak,
            'resend_same_input_single_send': once_peak,
            'resend_same_input_sent_twice': resend_peak,
            'reference_learner_only_prebuilt_inputs': reference_peak},
        'tracked_current_bytes_at_end': episode_peak_current,
        # The repeated send reuses the very same piece objects, so the working
        # set of raw transitions cannot grow with the resend.
        # Two separate runs; a handful of interpreter bytes of jitter is noise,
        # whereas retaining any resent payload would show up in the object
        # counts below (exactly zero extra transitions).
        'resend_peak_delta_bytes': peak_delta,
        'resend_peak_flat_within_1KiB': abs(peak_delta) <= 1024,
        'resend_reuses_input_rows':
            resend_unit_ids <= resend_store_ids == resend_input_ids,
        'working_set_extra_transitions': {
            'episode_path': len(episode_working_ids) - len(live_input_ids),
            'resend_path': len(resend_working_ids) - len(resend_input_ids)},
        'raw_transition_objects': {
            'input': input_transitions,
            'buffer_retained': len(live_store_ids),
            'unit_rows_share_input_objects':
                live_unit_ids <= live_store_ids == live_input_ids,
            'waiting_rows_retained_but_unused':
                len(live_store_ids) - len(live_unit_ids),
            'episode_working_set': len(episode_working_ids),
            'resend_input': len(resend_input_ids),
            'resend_buffer_retained': resend_stored,
            'resend_unit_rows': len(resend_unit_ids),
            'resend_working_set': len(resend_working_ids),
            'resend_did_not_increase_stored':
                resend_stored == len(resend_input_ids)},
        'metadata_and_reference_bytes': {
            'peak_offer_and_assemble_only': metadata_peak,
            'container_steady_state': metadata_bytes,
            'note': 'transition rows are shared by reference; container and '
                    'reference bytes are reported separately from object counts'},
        'theta': live_new.policy.theta,
        'scope': 'episode path: input construction through returned result alive, '
                 'original inputs and results included; reference: learner update '
                 'only with prebuilt inputs; peaks from independent tracemalloc runs',
    }
def main():
    print(json.dumps(bench(), indent=2))


if __name__ == '__main__':
    main()
