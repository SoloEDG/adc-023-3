"""Closed-episode assembly over out-of-order, resent and rejected fragments.

A fragment's identity is ``(actor, episode, start)``.  Accepting a fragment is
atomic: rejected content is never stored, so it cannot occupy an episode
position, and a corrected resend of the same identity is accepted as a fresh
piece.  A piece whose identity is already accepted is either an identical
resend (ignored, no extra retained transition) or a content conflict (rejected,
the accepted piece stays put).

An episode is complete only when its accepted pieces start at zero, cover a
gap-free prefix, meet observation-by-observation, and end with a confirmed
terminal or truncation boundary.  Complete episodes are replayed from a zero
hidden state; each transition keeps the behavior log probability and behavior
version that actually generated it, which may differ between pieces of the
same episode.  No hidden state of a piece is treated as a target-policy replay.
"""
from dataclasses import dataclass
import bisect

from .fragments import Fragment


def piece_identity(fragment):
    return fragment.actor, fragment.episode, fragment.start


def episode_identity(key):
    if isinstance(key, Fragment):
        key = (key.actor, key.episode)
    key = tuple(key)
    if len(key) != 2:
        raise ValueError('episode identity must be (actor, episode)')
    actor, episode = key
    if not all(isinstance(x, int) and x >= 0 for x in (actor, episode)):
        raise ValueError('invalid episode identity')
    return key


class FragmentConflict(ValueError):
    """A known piece identity arrived with content that differs."""


def same_content(a, b):
    """Do two pieces make the same claim under one identity?

    Content is the pinned behavior version, the entry hidden state and the
    delivered rows.  Training replays from zero, but a resend that changes the
    stored hidden state still claims different content and is a conflict.
    """
    if a is b:
        return True
    if (a.version != b.version or a.hidden != b.hidden
            or len(a.rows) != len(b.rows)):
        return False
    if a.rows == b.rows:
        return True
    for x, y in zip(a.rows, b.rows):
        if (x.observation != y.observation or x.action != y.action
                or x.reward != y.reward
                or x.next_observation != y.next_observation
                or x.terminated != y.terminated or x.truncated != y.truncated
                or x.behavior_logp != y.behavior_logp or x.version != y.version):
            return False
    return True


@dataclass(frozen=True)
class EpisodeStatus:
    identity: tuple
    complete: bool
    reason: str
    transitions: int
    versions: tuple
    pieces: int


@dataclass(frozen=True)
class EpisodeUnit:
    """A complete episode as references to accepted transitions.

    ``rows`` is a concatenation of references to the accepted ``Transition``
    objects, never a copy, so assembling units adds no raw transition objects.
    """

    actor: int
    episode: int
    pieces: tuple
    rows: tuple
    versions: tuple

    def __post_init__(self):
        if not self.rows or len(self.rows) != len(self.versions):
            raise ValueError('invalid episode unit')
        last = self.rows[-1]
        if not (last.terminated or last.truncated):
            raise ValueError('episode unit has no confirmed end')
        if any(r.terminated or r.truncated for r in self.rows[:-1]):
            raise ValueError('episode unit crosses a boundary')

    @property
    def identity(self):
        return self.actor, self.episode

    @property
    def count(self):
        return len(self.rows)

    @property
    def hidden(self):
        """Episodes always replay from a zero hidden state."""
        return 0.0

    @property
    def version(self):
        """Latest behavior version carried by the episode's rows."""
        return max(self.versions)


@dataclass(frozen=True)
class Submission:
    """Explicit caller-named set of complete episodes for one update."""

    units: tuple

    def __post_init__(self):
        if not self.units:
            raise ValueError('empty submission')

    @property
    def identities(self):
        return tuple(u.identity for u in self.units)

    @property
    def transitions(self):
        return sum(u.count for u in self.units)

    @property
    def versions(self):
        return tuple(v for u in self.units for v in u.versions)


class FragmentBuffer:
    """Identity-keyed store of accepted pieces plus rejection accounting."""

    def __init__(self, known_version=None):
        self._pieces = {}
        # Episode key -> sorted piece starts, maintained on acceptance.
        self._by_episode = {}
        self.known_version = known_version
        self._resends = 0
        self._rejections = 0
        self._conflicts = 0

    def offer(self, fragment, known_version=None):
        """Accept, ignore an identical resend, or reject atomically.

        Returns ``True`` when a new piece was stored and ``False`` for an
        identical resend.  Rejections raise and leave stored state untouched.
        """
        if not isinstance(fragment, Fragment):
            raise TypeError('Fragment required')
        bound = self.known_version if known_version is None else known_version
        key = piece_identity(fragment)
        prior = self._pieces.get(key)
        if prior is not None:
            if not same_content(prior, fragment):
                self._conflicts += 1
                self._rejections += 1
                raise FragmentConflict(
                    'identity %r already holds different content' % (key,))
            self._resends += 1
            return False
        try:
            self._receipt_check(fragment, bound)
        except ValueError:
            self._rejections += 1
            raise
        self._pieces[key] = fragment
        episode = key[:2]
        starts = self._by_episode.get(episode)
        if starts is None:
            self._by_episode[episode] = [key[2]]
        else:
            bisect.insort(starts, key[2])
        return True

    def _pieces_of(self, episode):
        return tuple(self._pieces[(episode[0], episode[1], start)]
                     for start in self._by_episode.get(episode, ()))

    def _receipt_check(self, fragment, bound):
        if bound is not None and fragment.version > bound:
            raise ValueError('future behavior version')
        for row in fragment.rows:
            if row.version > fragment.version:
                raise ValueError('row claims a version newer than its piece')
        if fragment.start == 0 and fragment.hidden != 0.0:
            raise ValueError('episode start must have zero hidden state')

    def episode(self, key):
        key = episode_identity(key)
        return EpisodeView(self, key, self._pieces_of(key))

    def status(self, key):
        return self.episode(key).status()

    def statuses(self):
        return tuple(self.episode(episode).status()
                     for episode in sorted(self._by_episode))

    def complete_identities(self):
        return tuple(s.identity for s in self.statuses() if s.complete)

    def accepted_fragments(self):
        return tuple(self._pieces[k] for k in sorted(self._pieces))

    @property
    def stored(self):
        return len(self._pieces)

    @property
    def retained_transitions(self):
        return sum(len(f.rows) for f in self.accepted_fragments())

    @property
    def resends(self):
        return self._resends

    @property
    def rejections(self):
        return self._rejections

    @property
    def conflicts(self):
        return self._conflicts

    def __len__(self):
        return len(self._pieces)


class EpisodeView:
    """Accepted pieces of one episode, ordered by start; never rewinds hidden."""

    def __init__(self, buffer, key, pieces):
        self.buffer = buffer
        self.key = key
        self.pieces = pieces

    def status(self):
        pieces = self.pieces
        if not pieces:
            return EpisodeStatus(self.key, False, 'empty', 0, (), 0)
        incomplete = lambda reason: EpisodeStatus(
            self.key, False, reason, 0, (), len(pieces))
        if pieces[0].start != 0:
            return incomplete('missing prefix')
        for before, after in zip(pieces, pieces[1:]):
            end = before.start + len(before.rows)
            if after.start < end:
                return incomplete('overlapping coverage')
            if after.start > end:
                return incomplete('missing segment')
            if before.rows[-1].next_observation != after.rows[0].observation:
                return incomplete('observation mismatch')
        last = pieces[-1].rows[-1]
        if not (last.terminated or last.truncated):
            return incomplete('no confirmed episode end')
        for piece in pieces[:-1]:
            final = piece.rows[-1]
            if final.terminated or final.truncated:
                return incomplete('pieces after episode end')
        versions = tuple(v for p in pieces for v in p.versions)
        return EpisodeStatus(self.key, True, 'closed',
                             sum(len(p.rows) for p in pieces), versions, len(pieces))

    def complete(self):
        return self.status().complete

    def unit(self):
        """Complete-episode unit; raises when the episode cannot participate."""
        status = self.status()
        if not status.complete:
            raise ValueError('episode %r cannot participate: %s'
                             % (self.key, status.reason))
        rows = tuple(row for piece in self.pieces for row in piece.rows)
        versions = tuple(v for piece in self.pieces for v in piece.versions)
        return EpisodeUnit(self.key[0], self.key[1], self.pieces, rows, versions)


def assemble(buffer, identities):
    """Build the caller-specified submission, or raise without changing state."""
    keys = []
    seen = set()
    for raw in identities:
        key = episode_identity(raw)
        if key in seen:
            raise ValueError('duplicate episode in submission: %r' % (key,))
        seen.add(key)
        keys.append(key)
    if not keys:
        raise ValueError('empty submission')
    units = []
    for key in keys:
        view = buffer.episode(key)
        unit = view.unit()
        units.append(unit)
    return Submission(tuple(units))
