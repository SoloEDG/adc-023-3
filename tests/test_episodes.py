import unittest

from arl.episodes import FragmentBuffer, FragmentConflict, assemble
from arl.fragments import Fragment, Transition
from arl.learner import (TrainState, aggregate, episode_result, frozen_loss,
                         train_episodes, update, update_episodes)
from arl.model import Policy
from arl.sampling import Actor

P0 = Policy()
P1 = Policy(1, (0.5, 0.4, 0.1, 0.9, -0.2, 0.3, 0.2))


def collect(actor_id, episodes, length):
    """One actor, alternating behavior snapshots, cut into pieces."""
    actor = Actor(actor_id)
    pieces = []
    call = 0
    for _ in range(episodes):
        while True:
            piece = actor.sample((P0, P1)[call % 2], length)
            call += 1
            pieces.append(piece)
            if piece.rows[-1].terminated or piece.rows[-1].truncated:
                break
    return pieces


def load(pieces, resend=False):
    buffer = FragmentBuffer()
    for piece in pieces:
        buffer.offer(piece)
    if resend:
        for piece in pieces:
            assert buffer.offer(piece) is False
    return buffer


def whole(pieces):
    """Reference: the same rows as one uncut fragment per episode."""
    groups = {}
    for piece in pieces:
        groups.setdefault((piece.actor, piece.episode), []).append(piece)
    units = []
    for key in sorted(groups):
        rows = tuple(row for piece in groups[key] for row in piece.rows)
        version = max(v for piece in groups[key] for v in piece.versions)
        units.append(Fragment(key[0], key[1], 0, version, 0.0, rows))
    return tuple(units)


class Episodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pieces = collect(0, 4, 4)
        cls.buffer = load(cls.pieces)
        cls.submission = assemble(cls.buffer, cls.buffer.complete_identities())

    def test_complete_episode_matches_whole_reference(self):
        target = Policy(2)
        state = TrainState(target)
        new, ra = update_episodes(state, self.submission)
        other, rb = update(state, whole(self.pieces))
        close = lambda a, b: max(abs(x - y) for x, y in zip(a, b)) <= 1e-10
        for x, y in zip(ra, rb):
            self.assertLessEqual(abs(x.loss - y.loss), 1e-10)
            self.assertTrue(close(x.gradient, y.gradient))
            self.assertTrue(close(x.targets, y.targets))
            self.assertTrue(close(x.advantages, y.advantages))
            self.assertEqual(x.count, y.count)
        self.assertTrue(close(new.policy.theta, other.policy.theta))
        self.assertTrue(close(new.momentum, other.momentum))
        self.assertEqual(state.momentum, (0.0,) * 7)

    def test_resend_with_different_hidden_is_a_conflict(self):
        buffer = load(self.pieces)
        piece = self.pieces[1]
        self.assertNotEqual(piece.start, 0)
        resend = Fragment(piece.actor, piece.episode, piece.start,
                          piece.version, piece.hidden + 0.25, piece.rows)
        with self.assertRaises(FragmentConflict):
            buffer.offer(resend)
        self.assertEqual(buffer.conflicts, 1)
        self.assertEqual(buffer.resends, 0)

    def test_gradient_matches_finite_difference(self):
        unit = self.submission.units[0]
        p = Policy(2)
        r = episode_result(p, unit)
        for j, g in enumerate(r.gradient):
            hi = list(p.theta); lo = list(p.theta)
            hi[j] += 1e-6; lo[j] -= 1e-6
            num = (frozen_loss(Policy(2, tuple(hi)), unit, r.targets, r.advantages)
                   - frozen_loss(Policy(2, tuple(lo)), unit, r.targets, r.advantages)) / 2e-6
            self.assertLess(abs(g - num), 1e-9)

    def test_cross_version_episode_keeps_per_row_versions(self):
        status = self.buffer.status((0, 0))
        self.assertTrue(status.complete)
        self.assertEqual(set(status.versions), {0, 1})
        unit = self.buffer.episode((0, 0)).unit()
        self.assertEqual(unit.versions,
                         tuple(v for piece in unit.pieces for v in piece.versions))
        self.assertEqual(unit.versions[0], 0)
        self.assertEqual(unit.hidden, 0.0)

    def test_order_and_split_and_whole_are_equal(self):
        target = Policy(2)
        state = TrainState(target)
        identities = [(0, 0), (0, 1), (0, 2), (0, 3)]
        reference = train_episodes(state, assemble(self.buffer, identities))
        reordered = train_episodes(state, assemble(self.buffer, identities[::-1]))
        self.assertEqual(reference[2], reordered[2])
        self.assertEqual(reference[0].policy.theta, reordered[0].policy.theta)
        one_by_one = [train_episodes(state, assemble(self.buffer, [k]))[1]
                      for k in identities]
        merged = aggregate([r for rs in one_by_one for r in rs])
        self.assertEqual(reference[3], merged[0])
        self.assertEqual(reference[2], merged[0])

    def test_resend_is_idempotent(self):
        target = Policy(2)
        state = TrainState(target)
        first = train_episodes(state, self.submission)
        resent = load(self.pieces, resend=True)
        self.assertEqual(resent.stored, self.buffer.stored)
        self.assertEqual(resent.rejections, 0)
        self.assertEqual(resent.retained_transitions, self.buffer.retained_transitions)
        second = train_episodes(state, assemble(resent, resent.complete_identities()))
        self.assertEqual(first[2], second[2])

    def test_content_conflict_rejected_and_state_preserved(self):
        buffer = load(self.pieces)
        before = buffer.status((0, 0))
        piece = self.pieces[0]
        changed = tuple(Transition(r.observation, r.action, r.reward,
                                   r.next_observation, r.terminated, r.truncated,
                                   r.behavior_logp - 1e-6, r.version)
                        for r in piece.rows)
        conflict = Fragment(piece.actor, piece.episode, piece.start,
                            piece.version, piece.hidden, changed)
        with self.assertRaises(FragmentConflict):
            buffer.offer(conflict)
        self.assertEqual(buffer.status((0, 0)), before)
        self.assertEqual(buffer.stored, self.buffer.stored)
        self.assertEqual(buffer.conflicts, 1)

    def test_rejection_releases_position_then_corrected_resend(self):
        buffer = FragmentBuffer()
        piece = self.pieces[0]
        invalid = Fragment(piece.actor, piece.episode, piece.start,
                           piece.version, 1.0, piece.rows)
        with self.assertRaises(ValueError):
            buffer.offer(invalid)
        self.assertEqual(buffer.stored, 0)
        self.assertEqual(buffer.rejections, 1)
        self.assertTrue(buffer.offer(piece))
        self.assertEqual(buffer.retained_transitions, len(piece.rows))

    def test_future_version_rejected_at_receipt(self):
        buffer = FragmentBuffer(known_version=0)
        future = next(p for p in self.pieces if max(p.versions) > 0)
        with self.assertRaises(ValueError):
            buffer.offer(future)
        self.assertEqual(buffer.stored, 0)

    def test_nonzero_start_hidden_rejected(self):
        buffer = FragmentBuffer()
        piece = self.pieces[0]
        self.assertEqual(piece.start, 0)
        with self.assertRaises(ValueError):
            buffer.offer(Fragment(piece.actor, piece.episode, piece.start,
                                  piece.version, 0.5, piece.rows))
        self.assertEqual(buffer.stored, 0)

    def test_incomplete_or_missing_cannot_participate(self):
        pieces = self.pieces
        gap = load([p for p in pieces if not (p.episode == 0 and p.start == 4)])
        self.assertFalse(gap.status((0, 0)).complete)
        self.assertEqual(gap.status((0, 0)).reason, 'missing segment')
        with self.assertRaises(ValueError):
            assemble(gap, [(0, 0)])
        open_end = load([p for p in pieces if not (p.episode == 0 and p.start >= 8)])
        self.assertFalse(open_end.status((0, 0)).complete)
        with self.assertRaises(ValueError):
            assemble(open_end, [(0, 0)])
        with self.assertRaises(ValueError):
            assemble(self.buffer, [])
        with self.assertRaises(ValueError):
            assemble(self.buffer, [(0, 1), (0, 1)])

    def test_explicit_target_must_not_be_stale(self):
        state = TrainState(Policy(3))
        with self.assertRaises(ValueError):
            train_episodes(state, self.submission, targets=Policy(1))
        newer = Policy(4)
        new, results, gradient, momentum = train_episodes(
            state, self.submission, targets=newer)
        self.assertEqual(new.policy.version, 5)
        self.assertEqual(len(gradient), 7)
        self.assertEqual(new.momentum, momentum)

    def test_incomplete_episodes_wait_without_blocking_update(self):
        buffer = FragmentBuffer()
        for piece in self.pieces:
            if not (piece.episode == 3 and piece.start == 0):
                buffer.offer(piece)
        ready = buffer.complete_identities()
        self.assertNotIn((0, 3), ready)
        submission = assemble(buffer, ready)
        new, results = update_episodes(TrainState(Policy(2)), submission)
        self.assertEqual(new.step, 1)
        self.assertTrue(all(r.count > 0 for r in results))


if __name__ == '__main__':
    unittest.main()
