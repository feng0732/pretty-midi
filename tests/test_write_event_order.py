"""Tests for the ordering of simultaneous events when writing an SMF file.

When a ``PrettyMIDI`` object is serialized to a Standard MIDI File, several
events may share the same tick.  Their order is part of the written file's
semantics: a note-off (note-on with velocity zero) emitted after the note-on
of the same pitch would be interpreted differently by a sequencer, and a
control change is meant to take effect before the notes it modifies.  Keeping
the internal note/control-change lists in a particular order cannot guarantee
the output order, so ``PrettyMIDI.write`` sorts the events with a documented
secondary key (see the ``event_compare`` comparator inside ``write``).

These tests pin down that contract on two levels:

1. The raw SMF message stream (absolute tick, message type and message
   fields), including the delta times between messages and the placement of
   the end-of-track marker.
2. The performance read back through the public ``PrettyMIDI`` reader, to
   make sure the written events keep their meaning once re-parsed.
"""
import io

import mido
import numpy as np
import pytest

import pretty_midi


# A fixed resolution/tempo makes tick arithmetic exact: at 100 BPM one beat is
# 0.6 s and, with 480 ticks per beat, 0.00125 s per tick.
RESOLUTION = 480
TEMPO = 100.0
BEAT = 60.0 / TEMPO


def _write_midi(pm):
    """Serialize ``pm`` to an SMF byte stream and re-open it with mido."""
    buffer = io.BytesIO()
    pm.write(buffer)
    buffer.seek(0)
    return mido.MidiFile(file=buffer)


def _roundtrip(pm):
    """Write ``pm`` and parse the bytes back through the public reader."""
    buffer = io.BytesIO()
    pm.write(buffer)
    buffer.seek(0)
    return pretty_midi.PrettyMIDI(buffer)


def _absolute_events(midi_track):
    """Convert a delta-time mido track into ``(absolute_tick, message)``."""
    tick = 0
    events = []
    for message in midi_track:
        tick += message.time
        events.append((tick, message))
    return events


def _event_signature(tick, message):
    """Compact, type-independent description of an SMF message."""
    signature = [tick, message.type]
    if message.type == 'note_on':
        signature += [message.note, message.velocity, message.channel]
    elif message.type == 'control_change':
        signature += [message.control, message.value, message.channel]
    elif message.type == 'pitchwheel':
        signature += [message.pitch, message.channel]
    elif message.type == 'program_change':
        signature += [message.program, message.channel]
    elif message.type == 'end_of_track':
        pass
    elif message.type in ('set_tempo', 'time_signature', 'key_signature',
                          'lyrics', 'text'):
        # Meta events are distinguished by type alone in these tests.
        pass
    else:  # pragma: no cover - new event types should be added explicitly.
        raise AssertionError('unexpected message type: {}'.format(message.type))
    return tuple(signature)


def _signatures(midi_track):
    return [_event_signature(tick, message)
            for tick, message in _absolute_events(midi_track)]


def _make_cluster_midi(insert_reversed=False):
    """Build a part whose control and note events all coincide on one tick.

    At beat 1 the following must be expressed simultaneously:

    * a pitch bend,
    * three control changes (two on the same controller number),
    * the end of pitch 60, immediately re-triggered,
    * the start of pitch 64.

    The internal lists are populated in a scrambled order on purpose: the
    writer has to impose the canonical SMF order regardless of insertion
    order.
    """
    pm = pretty_midi.PrettyMIDI(resolution=RESOLUTION, initial_tempo=TEMPO)
    instrument = pretty_midi.Instrument(program=0)

    notes = [
        # Pitch 60 is open from beat 0 and re-struck at beat 1.
        pretty_midi.Note(velocity=100, pitch=60, start=0.0, end=BEAT),
        pretty_midi.Note(velocity=80, pitch=60, start=BEAT, end=2 * BEAT),
        # Pitch 64 starts at the same tick as the re-struck pitch 60.
        pretty_midi.Note(velocity=90, pitch=64, start=BEAT, end=2 * BEAT),
    ]
    control_changes = [
        pretty_midi.ControlChange(number=7, value=100, time=BEAT),
        pretty_midi.ControlChange(number=7, value=64, time=BEAT),
        pretty_midi.ControlChange(number=10, value=5, time=BEAT),
    ]
    if insert_reversed:
        notes = list(reversed(notes))
        control_changes = list(reversed(control_changes))
    instrument.notes = notes
    instrument.control_changes = control_changes
    instrument.pitch_bends = [pretty_midi.PitchBend(pitch=200, time=BEAT)]
    pm.instruments.append(instrument)
    return pm


def test_simultaneous_control_and_note_events_are_sorted_in_smf():
    midi = _write_midi(_make_cluster_midi())
    assert midi.ticks_per_beat == RESOLUTION

    # Expected absolute-tick order, per the write() event_compare contract:
    # program change, pitch bend, control changes (control then value),
    # note-offs before note-ons, notes ordered by pitch then velocity.
    expected = [
        (0, 'program_change', 0, 0),
        (0, 'note_on', 60, 100, 0),
        (RESOLUTION, 'pitchwheel', 200, 0),
        (RESOLUTION, 'control_change', 7, 64, 0),
        (RESOLUTION, 'control_change', 7, 100, 0),
        (RESOLUTION, 'control_change', 10, 5, 0),
        # The closing note-on (velocity 0) must precede the re-trigger so the
        # sequencer never sees two simultaneous note-ons on pitch 60.
        (RESOLUTION, 'note_on', 60, 0, 0),
        (RESOLUTION, 'note_on', 60, 80, 0),
        (RESOLUTION, 'note_on', 64, 90, 0),
        (2 * RESOLUTION, 'note_on', 60, 0, 0),
        (2 * RESOLUTION, 'note_on', 64, 0, 0),
        (2 * RESOLUTION + 1, 'end_of_track'),
    ]
    assert _signatures(midi.tracks[1]) == expected


def test_simultaneous_event_order_is_independent_of_list_insertion_order():
    forward = _write_midi(_make_cluster_midi(insert_reversed=False))
    reversed_lists = _write_midi(_make_cluster_midi(insert_reversed=True))

    # The public in-memory lists genuinely differ in order, yet the written
    # byte stream must be identical because the SMF order is deterministic.
    forward_bytes = io.BytesIO()
    reversed_bytes = io.BytesIO()
    forward.save(file=forward_bytes)
    reversed_lists.save(file=reversed_bytes)
    assert forward_bytes.getvalue() == reversed_bytes.getvalue()
    assert (_signatures(forward.tracks[1])
            == _signatures(reversed_lists.tracks[1]))


def test_smf_delta_times_are_non_negative_and_reconstruct_absolute_ticks():
    midi = _write_midi(_make_cluster_midi())
    raw_track = midi.tracks[1]

    # Delta-time encoding: only the first event of each simultaneous group
    # carries the elapsed ticks; every other message in the group has dt 0.
    expected_deltas = [
        0,          # program_change @ tick 0
        0,          # note_on 60 @ tick 0
        RESOLUTION, # pitchwheel @ tick 480
        0, 0, 0,    # three control changes @ tick 480
        0, 0, 0,    # three note messages @ tick 480
        RESOLUTION, # note_off 60 @ tick 960
        0,          # note_off 64 @ tick 960
        1,          # end_of_track @ tick 961
    ]
    assert [message.time for message in raw_track] == expected_deltas
    assert all(message.time >= 0 for message in raw_track)

    # Re-accumulating the delta times must reproduce strictly non-decreasing
    # absolute ticks, matching the sorted order.
    absolute_ticks = [tick for tick, _ in _absolute_events(raw_track)]
    assert absolute_ticks == sorted(absolute_ticks)


def test_end_of_track_follows_the_last_event_by_one_tick():
    midi = _write_midi(_make_cluster_midi())
    events = _absolute_events(midi.tracks[1])

    *_, (last_tick, last_message), (eot_tick, eot) = events
    assert last_message.type != 'end_of_track'
    assert eot.type == 'end_of_track'
    assert eot_tick == last_tick + 1

    # The timing track has the same one-tick tail convention.
    timing_events = _absolute_events(midi.tracks[0])
    timing_eot_tick, timing_eot = timing_events[-1]
    assert timing_eot.type == 'end_of_track'
    assert timing_eot_tick == timing_events[-2][0] + 1


def test_roundtrip_preserves_note_intervals_and_velocities():
    source = _make_cluster_midi()
    parsed = _roundtrip(source)
    instrument = parsed.instruments[0]

    expected_notes = [
        (60, 100, 0.0, BEAT),
        (60, 80, BEAT, 2 * BEAT),
        (64, 90, BEAT, 2 * BEAT),
    ]
    actual_notes = [
        (note.pitch, note.velocity, float(note.start), float(note.end))
        for note in instrument.notes]
    assert sorted(actual_notes) == sorted(expected_notes)

    # Each note has a positive, tick-aligned duration; the re-triggered pitch
    # 60 must parse as two distinct notes rather than one merged note.
    pitch_60 = [note for note in instrument.notes if note.pitch == 60]
    assert len(pitch_60) == 2
    assert all(note.end > note.start for note in instrument.notes)
    for note in instrument.notes:
        assert parsed.time_to_tick(note.start) % RESOLUTION == 0
        assert parsed.time_to_tick(note.end) % RESOLUTION == 0

    # The performance read back matches the source note list numerically,
    # even though both went through tick quantization.
    source_notes = sorted(
        source.instruments[0].notes,
        key=lambda note: (note.pitch, note.start, note.end))
    parsed_notes = sorted(
        instrument.notes, key=lambda note: (note.pitch, note.start, note.end))
    np.testing.assert_allclose(
        [(note.start, note.end) for note in parsed_notes],
        [(note.start, note.end) for note in source_notes])
    assert [note.velocity for note in parsed_notes] == \
        [note.velocity for note in source_notes]


def test_roundtrip_preserves_control_changes_and_pitch_bends():
    parsed = _roundtrip(_make_cluster_midi())
    instrument = parsed.instruments[0]

    expected_controls = sorted([(7, 64), (7, 100), (10, 5)])
    actual_controls = sorted(
        (control.number, control.value)
        for control in instrument.control_changes)
    assert actual_controls == expected_controls
    # All control changes remain anchored to the shared beat-1 tick.
    assert all(control.time == BEAT
               for control in instrument.control_changes)

    assert len(instrument.pitch_bends) == 1
    bend = instrument.pitch_bends[0]
    assert bend.pitch == 200
    assert bend.time == BEAT


def test_roundtrip_event_times_match_the_written_smf_ticks():
    source = _make_cluster_midi()
    midi = _write_midi(source)
    parsed = _roundtrip(source)

    # Every non-meta channel message in the file must land on an event that
    # the reader exposes at the same absolute time.
    written_times = set()
    for tick, message in _absolute_events(midi.tracks[1]):
        if message.type in ('note_on', 'control_change', 'pitchwheel'):
            written_times.add(parsed.tick_to_time(tick))

    exposed_times = set()
    for note in parsed.instruments[0].notes:
        exposed_times.update((note.start, note.end))
    exposed_times.update(control.time
                         for control in
                         parsed.instruments[0].control_changes)
    exposed_times.update(bend.time
                         for bend in parsed.instruments[0].pitch_bends)
    assert written_times == exposed_times


def test_simultaneous_meta_events_are_sorted_on_timing_track():
    pm = pretty_midi.PrettyMIDI(resolution=RESOLUTION, initial_tempo=TEMPO)
    # Populate in an order different from the secondary-sort priority.
    pm.text_events = [pretty_midi.Text('hi', BEAT)]
    pm.lyrics = [pretty_midi.Lyric('la', BEAT)]
    pm.key_signature_changes = [
        pretty_midi.KeySignature(key_number=5, time=BEAT)]
    pm.time_signature_changes = [
        pretty_midi.TimeSignature(numerator=3, denominator=4, time=BEAT)]

    midi = _write_midi(pm)
    types_at_beat = [
        message.type for tick, message in _absolute_events(midi.tracks[0])
        if tick == RESOLUTION]
    # Priority from event_compare: time_signature, key_signature, lyrics,
    # text.  (Tempo lives at tick 0 here.)
    assert types_at_beat == ['time_signature', 'key_signature',
                             'lyrics', 'text']

    # The default time signature and the initial tempo share tick 0; tempo
    # sorts before the time signature.
    types_at_zero = [
        message.type for tick, message in _absolute_events(midi.tracks[0])
        if tick == 0]
    assert types_at_zero == ['set_tempo', 'time_signature']


def test_note_off_before_note_on_same_pitch_survives_roundtrip():
    """Explicit re-trigger scenario at two ticks, including an unrelated note.

    A sequencer reading the file must see, at the shared tick, the closing
    note-off before the opening note-on for the same pitch, while an
    independent pitch interleaves according to the pitch ordering.
    """
    pm = pretty_midi.PrettyMIDI(resolution=RESOLUTION, initial_tempo=TEMPO)
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes = [
        # Re-struck pitch: closed and re-opened at beat 1.
        pretty_midi.Note(100, 60, 0.0, BEAT),
        pretty_midi.Note(80, 60, BEAT, 2 * BEAT),
        # A lower-pitched note that only starts at beat 1.
        pretty_midi.Note(90, 48, BEAT, 2 * BEAT),
        # A control change at the same tick must still come first.
    ]
    instrument.control_changes = [
        pretty_midi.ControlChange(number=64, value=127, time=BEAT)]
    pm.instruments.append(instrument)

    midi = _write_midi(pm)
    beat_one = [
        (message.type, getattr(message, 'note', None),
         getattr(message, 'velocity', None),
         getattr(message, 'control', None))
        for tick, message in _absolute_events(midi.tracks[1])
        if tick == RESOLUTION]
    assert beat_one == [
        ('control_change', None, None, 64),
        ('note_on', 48, 90, None),
        ('note_on', 60, 0, None),    # note-off first ...
        ('note_on', 60, 80, None),   # ... then the re-trigger
    ]

    parsed = _roundtrip(pm)
    notes = sorted(
        ((note.pitch, note.velocity, float(note.start), float(note.end))
         for note in parsed.instruments[0].notes),
        key=lambda item: (item[0], item[2]))
    assert notes == [
        (48, 90, BEAT, 2 * BEAT),
        (60, 100, 0.0, BEAT),
        (60, 80, BEAT, 2 * BEAT),
    ]


def test_multiple_tracks_each_get_sorted_events_and_tail():
    pm = pretty_midi.PrettyMIDI(resolution=RESOLUTION, initial_tempo=TEMPO)
    melodic = pretty_midi.Instrument(program=40)
    melodic.notes = [pretty_midi.Note(100, 60, 0.0, BEAT)]
    melodic.control_changes = [
        pretty_midi.ControlChange(number=64, value=127, time=0.0)]
    drums = pretty_midi.Instrument(program=42, is_drum=True)
    drums.notes = [pretty_midi.Note(110, 36, 0.0, BEAT / 2)]
    pm.instruments.extend([melodic, drums])

    midi = _write_midi(pm)
    assert len(midi.tracks) == 3

    # Melodic track: control change before the note-on at tick 0.
    assert _signatures(midi.tracks[1]) == [
        (0, 'program_change', 40, 0),
        (0, 'control_change', 64, 127, 0),
        (0, 'note_on', 60, 100, 0),
        (RESOLUTION, 'note_on', 60, 0, 0),
        (RESOLUTION + 1, 'end_of_track'),
    ]
    # Drum track: channel 9 is forced, end marker one tick past the note-off.
    assert _signatures(midi.tracks[2]) == [
        (0, 'program_change', 42, 9),
        (0, 'note_on', 36, 110, 9),
        (RESOLUTION // 2, 'note_on', 36, 0, 9),
        (RESOLUTION // 2 + 1, 'end_of_track'),
    ]

    parsed = _roundtrip(pm)
    assert parsed.instruments[0].is_drum is False
    assert parsed.instruments[1].is_drum is True
    assert len(parsed.instruments[0].notes) == 1
    assert len(parsed.instruments[1].notes) == 1


def test_empty_instrument_writes_program_change_and_end_marker():
    pm = pretty_midi.PrettyMIDI(resolution=RESOLUTION)
    pm.instruments.append(pretty_midi.Instrument(program=25))

    midi = _write_midi(pm)
    # The written SMF still reserves the track: program change at tick 0 and
    # an end-of-track marker one tick later.
    assert _signatures(midi.tracks[1]) == [
        (0, 'program_change', 25, 0),
        (1, 'end_of_track'),
    ]

    # Reading back yields no channel events and, per the reader contract, no
    # Instrument is materialized from a track that only carried a program
    # change.  Nothing crashes and the timing track round-trips intact.
    parsed = _roundtrip(pm)
    assert parsed.instruments == []
    assert parsed.resolution == RESOLUTION


if __name__ == '__main__':  # pragma: no cover
    pytest.main([__file__, '-v'])
