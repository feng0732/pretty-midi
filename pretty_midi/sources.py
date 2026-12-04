"""Note source provenance and row-aligned melody reference associations.

The melody evaluation entry point
:meth:`pretty_midi.PrettyMIDI.get_intervals_and_pitches` turns a multi-voice
MIDI object into onset-sorted time intervals (seconds) and reference
frequencies (Hz).  When called with ``include_sources=True`` it additionally
returns one :class:`NoteAssociation` per reference row, in exactly the same
row order as the interval/frequency arrays.

Each association keeps two kinds of coordinates strictly separate:

* **Current position** -- the voice (index into
  :attr:`pretty_midi.PrettyMIDI.instruments`) and the note position (index
  into ``instrument.notes``) at the time the reference is computed.  These
  move when voices are reordered or notes are edited/deleted.
* **Original source** -- the SMF track index and the indices of the original
  note-on and note-off (or velocity-zero note-on) events captured while the
  file was parsed.  These stay attached to the :class:`pretty_midi.Note`
  (``note.source``) and therefore survive reordering and editing.

Provenance must be captured during parsing: equal-pitch notes that overlap
and one note-off event closing several open note-ons make the original
event pairing impossible to reconstruct from the output intervals/frequencies
(or from a re-written MIDI file).

Notes that were created in code/by the editor rather than imported carry an
explicit :data:`NoteSource.ORIGIN_NEW` marker; provenance that cannot be
restored carries :data:`NoteSource.ORIGIN_UNKNOWN`.
"""
from __future__ import print_function

try:  # Python 3.3+
    from collections.abc import Mapping
except ImportError:  # pragma: no cover - Python 2.7 compatibility
    from collections import Mapping


# Origin markers for :class:`NoteSource`.
ORIGIN_SMF = 'smf'
"""The note was produced by parsing an SMF file; event coordinates are known."""

ORIGIN_NEW = 'new'
"""The note was created after import (e.g. by the editor or user code)."""

ORIGIN_UNKNOWN = 'unknown'
"""The note exists but its original SMF provenance cannot be restored."""


def _json_safe(value):
    """Convert numpy scalars (e.g. ``np.int64`` instrument programs) to
    JSON-safe Python natives, leaving ordinary values untouched."""
    # numpy scalars expose ``item()``; avoid importing numpy in this module.
    if hasattr(value, 'dtype') and callable(getattr(value, 'item', None)):
        try:
            return value.item()
        except Exception:
            return value
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class NoteSource(Mapping):
    """Traceable origin of a single :class:`pretty_midi.Note`.

    A source record is plain data (no references to mido objects) so it can
    be copied/deep-copied together with the note (e.g. by
    :meth:`pretty_midi.PrettyMIDI.adjust_times`).  Use
    :meth:`pretty_midi.PrettyMIDI.get_smf_event` /
    :meth:`pretty_midi.PrettyMIDI.trace_note_source` to resolve the stored
    event indices back to the original mido events retained at import.

    Parameters
    ----------
    origin : str
        One of :data:`ORIGIN_SMF`, :data:`ORIGIN_NEW`,
        :data:`ORIGIN_UNKNOWN`.
    track : int or None
        Index of the original SMF track (``midi_data.tracks[track]``).
    channel : int or None
        MIDI channel of the note events, in ``[0, 15]``.
    start_event : int or None
        Index of the note-on event within the original track.
    end_event : int or None
        Index of the note-off event (or note-on with velocity 0) within the
        original track.  Several notes closed by the same note-off share
        this index.
    start_event_type, end_event_type : str or None
        mido event type names (``'note_on'`` / ``'note_off'``).
    start_tick, end_tick : int or None
        Absolute tick positions of the start/end events in the imported SMF
        tick domain (delta times are accumulated to absolute ticks during
        loading).
    start_time, end_time : float or None
        Start/end times in seconds as mapped at import.  These preserve the
        original performance timing even if the note's current ``start`` /
        ``end`` are later edited.
    source_file : str or None
        Path or name of the file the SMF was loaded from, when known.
    reason : str or None
        Human-readable explanation, typically used for ``new`` / ``unknown``
        markers.

    Attributes
    ----------
    origin, track, channel, start_event, end_event, start_event_type,
    end_event_type, start_tick, end_tick, start_time, end_time,
    source_file, reason
        As described above.
    """

    #: Canonical mapping of attribute names to the keys used by
    #: :meth:`to_dict` and mapping access.  Aliases are exposed as properties
    #: below so callers may use either naming convention.
    _FIELDS = (
        'origin', 'track', 'channel', 'start_event', 'end_event',
        'start_event_type', 'end_event_type', 'start_tick', 'end_tick',
        'start_time', 'end_time', 'source_file', 'reason',
    )

    def __init__(self, origin=ORIGIN_UNKNOWN, track=None, channel=None,
                 start_event=None, end_event=None,
                 start_event_type=None, end_event_type=None,
                 start_tick=None, end_tick=None,
                 start_time=None, end_time=None, source_file=None,
                 reason=None):
        self.origin = origin
        self.track = track
        self.channel = channel
        self.start_event = start_event
        self.end_event = end_event
        self.start_event_type = start_event_type
        self.end_event_type = end_event_type
        self.start_tick = start_tick
        self.end_tick = end_tick
        self.start_time = start_time
        self.end_time = end_time
        self.source_file = source_file
        self.reason = reason

    # -- Constructors -------------------------------------------------------
    @classmethod
    def smf(cls, track, start_event, end_event, channel=None,
            start_event_type='note_on', end_event_type='note_off',
            start_tick=None, end_tick=None, start_time=None, end_time=None,
            source_file=None):
        """Create a fully traced SMF source captured during loading."""
        return cls(
            origin=ORIGIN_SMF, track=track, channel=channel,
            start_event=start_event, end_event=end_event,
            start_event_type=start_event_type,
            end_event_type=end_event_type,
            start_tick=start_tick, end_tick=end_tick,
            start_time=start_time, end_time=end_time,
            source_file=source_file)

    @classmethod
    def new(cls, reason='note created after SMF import'):
        """Mark a note that was newly added by the editor or user code."""
        return cls(origin=ORIGIN_NEW, reason=reason)

    #: Alias for :meth:`new`, matching the wording "added note".
    added = new

    @classmethod
    def unresolved(cls, reason='original SMF source cannot be restored'):
        """Mark a note whose original provenance is missing or unresolvable."""
        return cls(origin=ORIGIN_UNKNOWN, reason=reason)

    # -- Convenience views --------------------------------------------------
    @property
    def kind(self):
        """Alias for :attr:`origin` (``'smf'`` / ``'new'`` / ``'unknown'``)."""
        return self.origin

    @property
    def source_type(self):
        """Alias for :attr:`origin`."""
        return self.origin

    @property
    def track_index(self):
        """Alias for :attr:`track`."""
        return self.track

    @property
    def start_event_index(self):
        """Alias for :attr:`start_event`."""
        return self.start_event

    @property
    def end_event_index(self):
        """Alias for :attr:`end_event`."""
        return self.end_event

    @property
    def note_on_event(self):
        """Alias for :attr:`start_event`."""
        return self.start_event

    @property
    def note_off_event(self):
        """Alias for :attr:`end_event`."""
        return self.end_event

    @property
    def is_imported(self):
        """True when this source claims an SMF origin with event coordinates."""
        return (self.origin == ORIGIN_SMF and self.track is not None and
                self.start_event is not None and self.end_event is not None)

    @property
    def is_traceable(self):
        """Alias for :attr:`is_imported`; event resolution is checked by
        :meth:`PrettyMIDI.trace_note_source`."""
        return self.is_imported

    @property
    def is_new(self):
        """True for an explicit newly-added-note marker."""
        return self.origin == ORIGIN_NEW

    @property
    def is_unresolved(self):
        """True for a missing/unrestorable source marker."""
        return self.origin == ORIGIN_UNKNOWN

    def to_dict(self):
        """Return a JSON-safe dictionary of the source record, including
        common aliases for the coordinate fields."""
        data = {field: getattr(self, field) for field in self._FIELDS}
        data.update({
            'kind': self.origin,
            'source_type': self.origin,
            'track_index': self.track,
            'start_event_index': self.start_event,
            'end_event_index': self.end_event,
            'note_on_event': self.start_event,
            'note_off_event': self.end_event,
            'is_imported': self.is_imported,
            'is_traceable': self.is_traceable,
            'is_new': self.is_new,
            'is_unresolved': self.is_unresolved,
        })
        return _json_safe(data)

    # Mapping access so callers may treat a source like a row dictionary
    # (``source['track']``, ``dict(source)``, ``**source``, ...).
    def __getitem__(self, key):
        return self.to_dict()[key]

    def __iter__(self):
        return iter(self.to_dict())

    def __len__(self):
        return len(self.to_dict())

    def __repr__(self):
        if self.origin == ORIGIN_SMF:
            return ('NoteSource(origin={!r}, track={}, '
                    'start_event={}, end_event={})').format(
                        self.origin, self.track, self.start_event,
                        self.end_event)
        return 'NoteSource(origin={!r}, reason={!r})'.format(
            self.origin, self.reason)


class NoteAssociation(Mapping):
    """Row-aligned link between one melody reference row and its note.

    A list of these objects is returned (alongside the interval and frequency
    arrays) by
    :meth:`pretty_midi.PrettyMIDI.get_intervals_and_pitches` when
    ``include_sources=True``.  ``associations[row]`` corresponds to row
    ``row`` of the returned ``intervals`` / ``pitches`` arrays.

    Parameters
    ----------
    row : int
        Zero-based row index in the reference arrays.
    instrument_index : int
        Current voice position, i.e. the index of
        :attr:`instrument` in ``PrettyMIDI.instruments`` at computation
        time.
    note_index : int
        Current note position, i.e. the index of :attr:`note` in
        ``instrument.notes`` at computation time.
    instrument : pretty_midi.Instrument
        The current voice object (live reference).
    note : pretty_midi.Note
        The current note object (live reference).  The editor can mark the
        evaluation result directly on this object, e.g.
        ``association.note.evaluation = score`` or via
        :func:`bind_evaluation_to_notes`.
    source : NoteSource
        Original provenance record; never ``None`` (missing provenance is
        normalized to an :class:`NoteSource` with origin
        :data:`ORIGIN_UNKNOWN`).

    Attributes
    ----------
    row, instrument_index, note_index, instrument, note, source
        As described above.
    """

    def __init__(self, row, instrument_index, note_index, instrument, note,
                 source):
        self.row = int(row)
        self.instrument_index = int(instrument_index)
        self.note_index = int(note_index)
        self.instrument = instrument
        self.note = note
        if source is None:
            source = NoteSource.unresolved(
                reason='note carries no source record')
        elif not isinstance(source, NoteSource):
            # Tolerate plain mappings/other objects by wrapping the minimal
            # information; normally Note.source is a NoteSource.
            source = NoteSource.unresolved(
                reason='unrecognized source record: {!r}'.format(source))
        self.source = source

    # -- Current-position views --------------------------------------------
    @property
    def index(self):
        """Alias for :attr:`row`."""
        return self.row

    @property
    def row_index(self):
        """Alias for :attr:`row`."""
        return self.row

    @property
    def voice_index(self):
        """Alias for :attr:`instrument_index` (the current voice)."""
        return self.instrument_index

    @property
    def current_position(self):
        """``(instrument_index, note_index)`` -- the note's current location
        in the edited ``PrettyMIDI``."""
        return (self.instrument_index, self.note_index)

    def location(self):
        """Return :attr:`current_position`."""
        return self.current_position

    # -- Original-source views (convenience delegation) ---------------------
    @property
    def origin(self):
        """Origin marker of the original source."""
        return self.source.origin

    @property
    def track(self):
        """Original SMF track index, or ``None``."""
        return self.source.track

    @property
    def track_index(self):
        """Alias for :attr:`track`."""
        return self.source.track

    @property
    def start_event(self):
        """Original note-on event index, or ``None``."""
        return self.source.start_event

    @property
    def end_event(self):
        """Original note-off event index, or ``None``."""
        return self.source.end_event

    @property
    def is_traceable(self):
        """True when the row has complete SMF event coordinates."""
        return self.source.is_traceable

    @property
    def is_new(self):
        """True when the row is a newly added note."""
        return self.source.is_new

    @property
    def is_unresolved(self):
        """True when the original source cannot be restored."""
        return self.source.is_unresolved

    def to_dict(self):
        """Return a JSON-safe, row-aligned dictionary describing the
        association.  Live ``instrument``/``note`` objects are represented by
        their current coordinates and musical values."""
        note = self.note
        return _json_safe({
            'row': self.row,
            'instrument_index': self.instrument_index,
            'voice_index': self.instrument_index,
            'note_index': self.note_index,
            'current_position': list(self.current_position),
            'instrument_program': getattr(self.instrument, 'program', None),
            'instrument_name': getattr(self.instrument, 'name', None),
            'is_drum': getattr(self.instrument, 'is_drum', None),
            'note_pitch': getattr(note, 'pitch', None),
            'note_start': getattr(note, 'start', None),
            'note_end': getattr(note, 'end', None),
            'note_velocity': getattr(note, 'velocity', None),
            'source': self.source.to_dict(),
            'origin': self.origin,
            'track': self.track,
            'track_index': self.track,
            'start_event': self.start_event,
            'end_event': self.end_event,
            'is_traceable': self.is_traceable,
            'is_new': self.is_new,
            'is_unresolved': self.is_unresolved,
        })

    # Mapping access for row-dictionary style consumption
    # (``assoc['track']``, ``dict(assoc)``, ``**assoc``, ...).
    def __getitem__(self, key):
        return self.to_dict()[key]

    def __iter__(self):
        return iter(self.to_dict())

    def __len__(self):
        return len(self.to_dict())

    def __repr__(self):
        return ('NoteAssociation(row={}, current_voice={}, '
                'current_note={}, origin={!r}, track={}, '
                'start_event={}, end_event={})').format(
                    self.row, self.instrument_index, self.note_index,
                    self.origin, self.track, self.start_event,
                    self.end_event)


def association_table(associations):
    """Flatten a sequence of :class:`NoteAssociation` objects into parallel
    lists, one entry per reference row.

    Parameters
    ----------
    associations : sequence of NoteAssociation
        Associations returned by
        :meth:`pretty_midi.PrettyMIDI.get_intervals_and_pitches` with
        ``include_sources=True``.

    Returns
    -------
    table : dict of list
        Keys: ``row``, ``instrument_index``, ``note_index``, ``origin``,
        ``track``, ``channel``, ``start_event``, ``end_event``,
        ``start_event_type``, ``end_event_type``, ``start_tick``,
        ``end_tick``, ``start_time``, ``end_time``, ``source_file``,
        ``is_traceable``, ``is_new``, ``is_unresolved``.  Every list has the
        same length as ``associations`` and is ordered row-by-row.
    """
    keys = (
        'row', 'instrument_index', 'note_index', 'origin', 'track',
        'channel', 'start_event', 'end_event', 'start_event_type',
        'end_event_type', 'start_tick', 'end_tick', 'start_time',
        'end_time', 'source_file', 'is_traceable', 'is_new',
        'is_unresolved',
    )
    table = {key: [] for key in keys}
    for association in associations:
        source = association.source
        values = {
            'row': association.row,
            'instrument_index': association.instrument_index,
            'note_index': association.note_index,
            'origin': source.origin,
            'track': source.track,
            'channel': source.channel,
            'start_event': source.start_event,
            'end_event': source.end_event,
            'start_event_type': source.start_event_type,
            'end_event_type': source.end_event_type,
            'start_tick': source.start_tick,
            'end_tick': source.end_tick,
            'start_time': source.start_time,
            'end_time': source.end_time,
            'source_file': source.source_file,
            'is_traceable': source.is_traceable,
            'is_new': source.is_new,
            'is_unresolved': source.is_unresolved,
        }
        for key in keys:
            table[key].append(values[key])
    return table


def bind_evaluation_to_notes(associations, results,
                             attribute='evaluation'):
    """Write per-row evaluation results back onto the current note objects.

    This is the editor-side "mark the evaluation onto the notes" step.  The
    reference computation itself is read-only; calling this helper is an
    explicit mutation of the note containers.

    Parameters
    ----------
    associations : sequence of NoteAssociation
        Row-aligned associations from
        :meth:`pretty_midi.PrettyMIDI.get_intervals_and_pitches`
        (``include_sources=True``).
    results : sequence
        One evaluation value per reference row, in the same order as
        ``associations`` (and therefore as the interval/frequency arrays).
    attribute : str
        Name of the attribute to set on each :class:`pretty_midi.Note`.
        Defaults to ``'evaluation'``.

    Returns
    -------
    notes : list of pretty_midi.Note
        The current note objects that received the results, in row order.

    Raises
    ------
    ValueError
        If ``results`` and ``associations`` have different lengths.
    """
    results = list(results)
    if len(results) != len(associations):
        raise ValueError(
            'results length ({}) does not match association rows ({})'.format(
                len(results), len(associations)))
    notes = []
    for association, result in zip(associations, results):
        setattr(association.note, attribute, result)
        notes.append(association.note)
    return notes


__all__ = [
    'NoteSource',
    'NoteAssociation',
    'association_table',
    'bind_evaluation_to_notes',
    'ORIGIN_SMF',
    'ORIGIN_NEW',
    'ORIGIN_UNKNOWN',
]
