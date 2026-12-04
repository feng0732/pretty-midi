"""Tests for the optional note-source association on melody reference data.

These tests lock the contract of
:meth:`pretty_midi.PrettyMIDI.get_intervals_and_pitches` with
``include_sources=True``:

* the default call keeps the historical ``(intervals, pitches)`` form,
  ordering and frequency/time meaning;
* association rows are row-aligned with the reference arrays and carry the
  *current* voice/note position;
* each imported note carries the exact original SMF track and start/end
  event coordinates, including equal-pitch overlaps and the one-note-off-
  closes-many-notes pairing that cannot be reconstructed from output;
* reordering voices and editing notes changes the current coordinates /
  reference values but never the original source;
* newly added and unresolvable notes carry explicit markers;
* the reference computation is read-only and provenance survives
  deepcopy-based time adjustment and MIDI write/read round trips.
"""
import json
from pathlib import Path

import mido
import numpy as np
import pytest

import pretty_midi
from pretty_midi import (
    Note, NoteSource, NoteAssociation, PrettyMIDI,
    association_table, bind_evaluation_to_notes,
    ORIGIN_SMF, ORIGIN_NEW, ORIGIN_UNKNOWN,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_MID = REPO_ROOT / 'example.mid'

TPQ = 480
# 120 BPM -> 1 tick = 60 / (120 * 480) = 1/960 s; 48 ticks = 0.05 s.
TICK_SECONDS = 60.0 / (120.0 * TPQ)


def make_midi_file(tmp_path, tracks, filename='song.mid',
                   ticks_per_beat=TPQ, tempo=500000):
    """Write a MIDI file from a list of tracks, each a list of mido events
    whose ``time`` values are delta ticks.  Returns ``(path, mido_file)``."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    timing = mido.MidiTrack()
    timing.append(mido.MetaMessage('set_tempo', time=0, tempo=tempo))
    timing.append(mido.MetaMessage('time_signature', time=0, numerator=4,
                                   denominator=4))
    timing.append(mido.MetaMessage('end_of_track', time=TPQ))
    mid.tracks.append(timing)
    for events in tracks:
        track = mido.MidiTrack()
        for event in events:
            track.append(event)
        mid.tracks.append(track)
    path = tmp_path / filename
    mid.save(str(path))
    return str(path), mid


def note_on(channel, note, velocity, delta):
    return mido.Message('note_on', channel=channel, note=note,
                        velocity=velocity, time=delta)


def note_off(channel, note, delta, velocity=0):
    return mido.Message('note_off', channel=channel, note=note,
                       velocity=velocity, time=delta)


def vel0_note_on(channel, note, delta):
    return mido.Message('note_on', channel=channel, note=note,
                         velocity=0, time=delta)


def track_name(name, delta=0):
    return mido.MetaMessage('track_name', time=delta, name=name)


def program_change(channel, program, delta=0):
    return mido.Message('program_change', channel=channel,
                        program=program, time=delta)


def load_reference(path):
    pm = PrettyMIDI(path)
    intervals, frequencies, associations = \
        pm.get_intervals_and_pitches(include_sources=True)
    return pm, intervals, frequencies, associations


# ---------------------------------------------------------------------------
# Default / legacy contract
# ---------------------------------------------------------------------------

def test_default_call_returns_legacy_two_tuple_and_values():
    pm = PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    pm.instruments.append(inst)
    inst.notes.append(Note(pitch=69, velocity=90, start=0.01, end=0.5))
    inst.notes.append(Note(pitch=57, velocity=90, start=0.51, end=1.0))
    inst.notes.append(Note(pitch=45, velocity=90, start=1.01, end=1.5))
    inst.notes.append(Note(pitch=33, velocity=90, start=1.51, end=2.0))

    result = pm.get_intervals_and_pitches()
    # The unrequested call keeps the historical return form exactly.
    assert isinstance(result, tuple) and len(result) == 2
    intervals, pitches = result
    expected_intervals = np.array(
        [[0.01, 0.5], [0.51, 1.0], [1.01, 1.5], [1.51, 2.0]])
    assert np.allclose(intervals, expected_intervals)
    assert np.allclose(pitches, np.array([440, 220, 110, 55]))
    # Keyword default must be off as well.
    assert len(pm.get_intervals_and_pitches(include_sources=False)) == 2


def test_enriched_arrays_match_default_call(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        track_name('Piano'), program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 0), note_off(0, 64, 48),
    ]])
    pm = PrettyMIDI(path)
    default_iv, default_fq = pm.get_intervals_and_pitches()
    iv, fq, associations = pm.get_intervals_and_pitches(include_sources=True)
    assert np.allclose(iv, default_iv)
    assert np.allclose(fq, default_fq)
    assert len(associations) == len(iv) == len(fq) == 2


def test_empty_song_enriched_is_empty_and_aligned():
    pm = PrettyMIDI()
    iv, fq, associations = pm.get_intervals_and_pitches(include_sources=True)
    assert len(iv) == 0 and len(fq) == 0 and associations == []
    table = association_table(associations)
    assert all(len(col) == 0 for col in table.values())


# ---------------------------------------------------------------------------
# Row alignment and current position
# ---------------------------------------------------------------------------

def test_association_rows_align_with_arrays_and_live_notes(tmp_path):
    path, _ = make_midi_file(tmp_path, [
        [track_name('Piano'), program_change(0, 0),
         note_on(0, 60, 90, 0), note_off(0, 60, 48),
         note_on(0, 64, 90, 48), note_off(0, 64, 48)],
        [track_name('Bass'), program_change(1, 32),
         note_on(1, 36, 80, 0), note_off(1, 36, 96)],
    ])
    pm, iv, fq, associations = load_reference(path)

    assert len(pm.instruments) == 2
    assert pm.instruments[0].name == 'Piano'
    assert pm.instruments[1].name == 'Bass'

    for row, (interval, freq, assoc) in enumerate(zip(iv, fq, associations)):
        assert isinstance(assoc, NoteAssociation)
        assert assoc.row == row
        # Current coordinates resolve to the exact live objects.
        assert assoc.instrument is pm.instruments[assoc.instrument_index]
        assert assoc.note is pm.instruments[
            assoc.instrument_index].notes[assoc.note_index]
        # The row values are the current note's interval and reference freq.
        assert np.isclose(interval[0], assoc.note.start)
        assert np.isclose(interval[1], assoc.note.end)
        assert np.isclose(freq, pretty_midi.note_number_to_hz(
            assoc.note.pitch))
        # Mapping/dict access agrees with attributes.
        assert assoc['row'] == row
        assert assoc['instrument_index'] == assoc.instrument_index
        assert assoc['note_index'] == assoc.note_index
        assert assoc.source['track'] == assoc.track


def test_equal_onsets_keep_stable_flattened_order(tmp_path):
    # Two voices start at the same time; the stable sort must preserve
    # instrument order then note order (the legacy sorting contract).
    path, _ = make_midi_file(tmp_path, [
        [program_change(0, 0),
         note_on(0, 60, 90, 0), note_off(0, 60, 48)],
        [program_change(1, 32),
         note_on(1, 48, 90, 0), note_off(1, 48, 48)],
    ])
    pm, iv, fq, associations = load_reference(path)
    pitches = [a.note.pitch for a in associations]
    assert pitches == [60, 48]
    assert [a.instrument_index for a in associations] == [0, 1]


# ---------------------------------------------------------------------------
# Original SMF provenance
# ---------------------------------------------------------------------------

def test_smf_source_coordinates_resolve_to_exact_events(tmp_path):
    events = [
        track_name('Strings'),            # 0
        program_change(0, 48),            # 1
        note_on(0, 72, 88, 0),            # 2 (abs tick 0)
        note_on(0, 74, 88, 48),           # 3 (abs tick 48)
        note_off(0, 72, 48),              # 4 (abs tick 96)
        vel0_note_on(0, 74, 48),          # 5 (abs tick 144)
    ]
    path, _ = make_midi_file(tmp_path, [events])
    pm, iv, fq, associations = load_reference(path)

    assert len(associations) == 2
    first, second = associations

    assert first.origin == ORIGIN_SMF
    assert first.source.track == 1  # track 0 is the timing track
    assert (first.source.start_event, first.source.end_event) == (2, 4)
    assert (second.source.start_event, second.source.end_event) == (3, 5)
    assert first.source.start_event_type == 'note_on'
    assert first.source.end_event_type == 'note_off'
    assert second.source.end_event_type == 'note_on'  # velocity-zero note-on
    assert first.source.channel == 0
    assert first.source.start_tick == 0
    assert first.source.end_tick == 96
    assert np.isclose(first.source.start_time, 0.0)
    assert np.isclose(first.source.end_time, 96 * TICK_SECONDS)
    assert pm._source_file == str(path)
    # The source record itself carries the import file name.
    assert first.source.source_file == str(path)

    # The stored indices point at the exact retained mido events.
    trace_first = pm.trace_note_source(first)
    assert trace_first['resolved'] is True
    assert trace_first['start_event'] is pm.get_smf_event(1, 2)
    assert trace_first['end_event'] is pm.get_smf_event(1, 4)
    assert trace_first['start_event'].type == 'note_on'
    assert trace_first['start_event'].note == 72
    assert trace_first['end_event'].type == 'note_off'
    assert trace_first['end_event'].note == 72

    # Note-level trace works directly from note.source too.
    trace_note = pm.trace_note_source(first.note.source)
    assert trace_note['resolved'] is True
    assert trace_note['end_event'].note == 72


def test_equal_pitch_overlap_and_one_note_off_closes_many(tmp_path):
    # Two same-pitch note-ons at ticks 0 and 24; a single note-off at tick 96
    # closes BOTH.  Output arrays alone cannot tell which start event belongs
    # to which row, and the shared end event must be preserved per row.
    events = [
        program_change(0, 0),                       # 0
        note_on(0, 60, 90, 0),                      # 1 -> tick 0
        note_on(0, 60, 90, 24),                     # 2 -> tick 24
        note_off(0, 60, 72),                        # 3 -> tick 96 (closes both)
    ]
    path, reread = make_midi_file(tmp_path, [events])
    pm, iv, fq, associations = load_reference(path)

    assert len(associations) == 2
    row0, row1 = associations
    # Distinct start events, identical shared end event.
    assert row0.source.start_event == 1
    assert row1.source.start_event == 2
    assert row0.source.end_event == row1.source.end_event == 3
    assert row0.source.start_tick == 0
    assert row1.source.start_tick == 24
    assert row0.source.end_tick == row1.source.end_tick == 96
    # The two Note objects are distinct despite equal pitch/velocity.
    assert row0.note is not row1.note
    # Intervals carry the paired timing.
    assert np.allclose(iv, [
        [0.0, 96 * TICK_SECONDS],
        [24 * TICK_SECONDS, 96 * TICK_SECONDS],
    ])
    # Every row traces to real events in the retained SMF.
    for assoc in associations:
        trace = pm.trace_note_source(assoc)
        assert trace['resolved']
        assert trace['start_event'].note == 60
        assert trace['end_event'].note == 60
    # Cross-check indices against an independent mido re-read of the file.
    disk = mido.MidiFile(path)
    disk_track = disk.tracks[1]
    assert disk_track[1].type == 'note_on' and disk_track[1].note == 60
    assert disk_track[3].type == 'note_off'


def test_mido_object_input_keeps_traceability(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 62, 90, 0), note_off(0, 62, 48),
    ]])
    mid = mido.MidiFile(path)
    pm = PrettyMIDI(mido_object=mid)
    _, _, associations = pm.get_intervals_and_pitches(include_sources=True)
    assert len(associations) == 1
    assert associations[0].is_traceable
    assert pm.trace_note_source(associations[0])['resolved']


def test_trace_missing_smf_and_bad_coordinates():
    pm = PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    pm.instruments.append(inst)
    inst.notes.append(Note(velocity=90, pitch=60, start=0.0, end=0.1))
    assert pm.get_smf_track(0) is None
    assert pm.get_smf_event(0, 0) is None
    _, _, associations = pm.get_intervals_and_pitches(include_sources=True)
    trace = pm.trace_note_source(associations[0])
    assert trace['resolved'] is False
    assert trace['start_event'] is None and trace['end_event'] is None


def test_trace_out_of_range_coordinates_resolve_to_none(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
    ]])
    pm = PrettyMIDI(path)
    source = NoteSource.smf(track=1, start_event=999, end_event=1000)
    trace = pm.trace_note_source(source)
    assert trace['resolved'] is False
    assert trace['start_event'] is None and trace['end_event'] is None
    assert pm.get_smf_event(99, 0) is None


# ---------------------------------------------------------------------------
# Reordering / editing: current position vs original source
# ---------------------------------------------------------------------------

def test_reorder_voices_keeps_origin_but_updates_current_position(tmp_path):
    path, _ = make_midi_file(tmp_path, [
        [track_name('Piano'), program_change(0, 0),
         note_on(0, 60, 90, 0), note_off(0, 60, 48)],
        [track_name('Bass'), program_change(1, 32),
         note_on(1, 36, 80, 0), note_off(1, 36, 96)],
    ])
    pm, _, _, before = load_reference(path)
    before_by_pitch = {a.note.pitch: a for a in before}
    piano_note = before_by_pitch[60].note
    bass_note = before_by_pitch[36].note
    assert before_by_pitch[60].instrument_index == 0
    assert before_by_pitch[36].instrument_index == 1

    # Editor reorders the voices (e.g. moves Bass to the top).
    pm.instruments = [pm.instruments[1], pm.instruments[0]]
    iv, fq, after = pm.get_intervals_and_pitches(include_sources=True)
    after_by_pitch = {a.note.pitch: a for a in after}

    assert after_by_pitch[36].instrument_index == 0
    assert after_by_pitch[60].instrument_index == 1
    # Note objects and their original sources are unchanged.
    assert after_by_pitch[60].note is piano_note
    assert after_by_pitch[36].note is bass_note
    assert after_by_pitch[60].source.track == 1
    assert after_by_pitch[36].source.track == 2
    assert after_by_pitch[60].source.start_event == 2
    assert after_by_pitch[36].source.start_event == 2
    # Row order is onset order with stable flattening; assert per-row values
    # through the association's row index rather than assuming voice order.
    assert [a.row for a in after] == list(range(len(after)))
    iv_by_pitch = {a.note.pitch: iv[a.row] for a in after}
    assert np.allclose(iv_by_pitch[60], [0.0, 0.05])
    assert np.allclose(iv_by_pitch[36], [0.0, 0.1])
    # The old association objects are stale snapshots; fresh call is authoritative.
    assert before_by_pitch[60].instrument_index == 0


def test_edit_note_values_update_reference_but_keep_source(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 48), note_off(0, 64, 48),
    ]])
    pm, iv0, fq0, a0 = load_reference(path)
    target = a0[0].note
    original_source = target.source
    original_coords = (original_source.track, original_source.start_event,
                       original_source.end_event)

    # Editor edits pitch and moves the note later.
    target.pitch = 72
    target.start = 0.5
    target.end = 0.7

    iv1, fq1, a1 = pm.get_intervals_and_pitches(include_sources=True)
    edited = next(a for a in a1 if a.note is target)
    # Reference arrays now reflect the edit (and the note moved to the last row).
    assert edited.row == 1
    assert np.allclose(iv1[1], [0.5, 0.7])
    assert np.isclose(fq1[1], pretty_midi.note_number_to_hz(72))
    assert np.allclose(iv0[0], [0.0, 0.05])  # old arrays untouched snapshots
    # Current note position within its voice is unchanged (no list edit).
    assert edited.instrument_index == 0
    assert edited.note_index == 0
    # Original provenance is preserved exactly.
    assert target.source is original_source
    assert (target.source.track, target.source.start_event,
            target.source.end_event) == original_coords
    trace = pm.trace_note_source(edited)
    assert trace['resolved']
    assert trace['start_event'].note == 60  # original pitch in the SMF event


def test_remove_note_recomputes_current_positions(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 48), note_off(0, 64, 48),
        note_on(0, 67, 90, 96), note_off(0, 67, 48),
    ]])
    pm, _, _, before = load_reference(path)
    assert [a.note_index for a in before] == [0, 1, 2]
    # Delete the middle note from the current voice.
    del pm.instruments[0].notes[1]
    _, _, after = pm.get_intervals_and_pitches(include_sources=True)
    assert [a.note.pitch for a in after] == [60, 67]
    assert [a.note_index for a in after] == [0, 1]
    # Sources still point at the original events (this fixture has no
    # track_name event, so the first note-on is event index 1).
    assert after[0].source.start_event == 1
    assert after[1].source.start_event == 5


# ---------------------------------------------------------------------------
# New / unresolvable markers and read-only guarantee
# ---------------------------------------------------------------------------

def test_new_and_unresolved_notes_have_explicit_markers(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
    ]])
    pm = PrettyMIDI(path)
    voice = pm.instruments[0]

    # A bare Note constructed by editor/user code gets an explicit new marker.
    voice.notes.append(Note(velocity=100, pitch=72, start=0.2, end=0.3))
    # Explicit new marker via the source API.
    voice.notes.append(Note(velocity=70, pitch=74, start=0.3, end=0.4,
                           source=NoteSource.new('editor inserted')))
    # A note whose origin cannot be restored gets an explicit unknown marker.
    voice.notes.append(Note(velocity=60, pitch=76, start=0.4, end=0.5,
                             source=NoteSource.unresolved('source lost')))

    _, _, associations = pm.get_intervals_and_pitches(include_sources=True)
    by_pitch = {a.note.pitch: a for a in associations}

    imported = by_pitch[60]
    added_bare = by_pitch[72]
    added_explicit = by_pitch[74]
    lost = by_pitch[76]

    assert imported.origin == ORIGIN_SMF and imported.is_traceable
    assert added_bare.origin == ORIGIN_NEW
    assert added_bare.is_new and not added_bare.is_traceable
    assert added_bare.track is None and added_bare.start_event is None
    assert added_explicit.origin == ORIGIN_NEW
    assert 'editor inserted' in added_explicit.source.reason
    assert lost.origin == ORIGIN_UNKNOWN
    assert lost.is_unresolved and not lost.is_traceable
    assert lost.source.reason == 'source lost'

    # Every row always has a concrete source record and table columns align.
    assert all(isinstance(a.source, NoteSource) for a in associations)
    table = association_table(associations)
    assert table['origin'] == ['smf', 'new', 'new', 'unknown']
    assert table['track'][:1] == [1]
    assert all(t is None for t in table['track'][1:])


def test_reference_computation_does_not_modify_the_piece(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        track_name('Piano'), program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 48), note_off(0, 64, 48),
    ]])
    pm = PrettyMIDI(path)
    snapshot = [
        (inst.program, inst.name, inst.is_drum,
         [(n.velocity, n.pitch, n.start, n.end, n.source.origin)
          for n in inst.notes])
        for inst in pm.instruments
    ]
    order_before = [id(i) for i in pm.instruments]

    iv1, fq1, a1 = pm.get_intervals_and_pitches(include_sources=True)
    iv2, fq2, _a2 = pm.get_intervals_and_pitches(include_sources=True)
    pm.get_intervals_and_pitches()

    snapshot_after = [
        (inst.program, inst.name, inst.is_drum,
         [(n.velocity, n.pitch, n.start, n.end, n.source.origin)
          for n in inst.notes])
        for inst in pm.instruments
    ]
    assert snapshot == snapshot_after
    assert [id(i) for i in pm.instruments] == order_before
    assert np.allclose(iv1, iv2) and np.allclose(fq1, fq2)
    # Association construction must not attach evaluation attributes.
    assert all(not hasattr(a.note, 'evaluation') for a in a1)


# ---------------------------------------------------------------------------
# Editor write-back helper and tabular/serializable output
# ---------------------------------------------------------------------------

def test_bind_evaluation_results_back_to_current_notes(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 48), note_off(0, 64, 48),
    ]])
    pm, _, _, associations = load_reference(path)
    scores = [0.91, 0.42]

    notes = bind_evaluation_to_notes(associations, scores,
                                     attribute='melody_score')
    assert notes == [a.note for a in associations]
    assert [n.melody_score for n in notes] == scores
    # The helper writes to the live current notes, reachable via the voice.
    assert pm.instruments[0].notes[0].melody_score == 0.91

    with pytest.raises(ValueError):
        bind_evaluation_to_notes(associations, [1.0])


def test_association_table_and_dicts_are_row_aligned_and_json_safe(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        track_name('Piano'), program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
    ]])
    pm, _, _, associations = load_reference(path)
    table = association_table(associations)
    n = len(associations)
    assert all(len(col) == n for col in table.values())
    assert table['row'] == [0]
    assert table['instrument_index'] == [0]
    assert table['note_index'] == [0]
    assert table['start_event'] == [2]
    assert table['end_event'] == [3]

    payload = {
        'intervals': None,  # arrays are not part of the JSON table itself
        'table': table,
        'rows': [a.to_dict() for a in associations],
        'sources': [a.source.to_dict() for a in associations],
    }
    encoded = json.dumps(payload, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded['rows'][0]['source']['track'] == 1
    assert decoded['rows'][0]['instrument_program'] == 0


# ---------------------------------------------------------------------------
# Provenance survives editing pipelines and file round trips
# ---------------------------------------------------------------------------

def test_provenance_survives_adjust_times_deepcopy(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 48), note_off(0, 64, 48),
    ]])
    pm = PrettyMIDI(path)
    pm.adjust_times(np.array([0.0, 1.0]), np.array([0.0, 2.0]))

    _, _, associations = pm.get_intervals_and_pitches(include_sources=True)
    assert len(associations) == 2
    for assoc in associations:
        assert isinstance(assoc.source, NoteSource)
        assert assoc.origin == ORIGIN_SMF
        trace = pm.trace_note_source(assoc)
        assert trace['resolved']
        # Times were stretched by the edit pipeline; source import times stay
        # at the original mapping while current note times moved.
        assert np.isclose(assoc.note.end, assoc.source.end_time * 2)


def test_write_roundtrip_reloads_fresh_sources_and_preserves_music(tmp_path):
    path, _ = make_midi_file(tmp_path, [[
        track_name('Piano'), program_change(0, 0),
        note_on(0, 60, 90, 0), note_off(0, 60, 48),
        note_on(0, 64, 90, 48), note_off(0, 64, 48),
    ]])
    pm = PrettyMIDI(path)
    # Add an editor note before writing; sources must not affect output.
    pm.instruments[0].notes.append(
        Note(velocity=70, pitch=67, start=0.2, end=0.3))
    out_path = tmp_path / 'roundtrip.mid'
    pm.write(str(out_path))

    reloaded = PrettyMIDI(str(out_path))
    iv, fq, associations = reloaded.get_intervals_and_pitches(
        include_sources=True)
    assert len(associations) == 3
    # Every note in the re-written file is imported from the NEW smf, so all
    # rows carry traceable sources into the round-trip file.
    assert all(a.origin == ORIGIN_SMF for a in associations)
    assert all(a.is_traceable for a in associations)
    pitches = sorted(a.note.pitch for a in associations)
    assert pitches == [60, 64, 67]
    # The retained source object belongs to the reloaded file.
    trace = reloaded.trace_note_source(associations[0])
    assert trace['resolved']
    assert reloaded._source_file == str(out_path)


# ---------------------------------------------------------------------------
# Real repository example file
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not EXAMPLE_MID.exists(),
                    reason='example.mid not present in checkout')
def test_example_mid_real_file_row_associations():
    pm = PrettyMIDI(str(EXAMPLE_MID))
    iv, fq, associations = pm.get_intervals_and_pitches(include_sources=True)
    assert len(associations) == len(iv) == len(fq) > 0
    default_iv, default_fq = pm.get_intervals_and_pitches()
    assert np.allclose(iv, default_iv)
    assert np.allclose(fq, default_fq)
    for row, assoc in enumerate(associations):
        assert assoc.row == row
        assert assoc.note is pm.instruments[assoc.instrument_index].notes[
            assoc.note_index]
        if assoc.origin == ORIGIN_SMF:
            assert pm.trace_note_source(assoc)['resolved']


def test_public_api_exports():
    # The association feature is part of the public pretty_midi namespace.
    assert pretty_midi.NoteSource is NoteSource
    assert pretty_midi.NoteAssociation is NoteAssociation
    assert pretty_midi.association_table is association_table
    assert pretty_midi.bind_evaluation_to_notes is bind_evaluation_to_notes
    assert pretty_midi.ORIGIN_SMF == 'smf'
    assert pretty_midi.ORIGIN_NEW == 'new'
    assert pretty_midi.ORIGIN_UNKNOWN == 'unknown'
    # Note accepts the optional source keyword and defaults to a new marker.
    note = Note(velocity=1, pitch=60, start=0.0, end=0.1)
    assert isinstance(note.source, NoteSource)
    assert note.source.origin == ORIGIN_NEW
    # The legacy constructor shape still works positionally.
    note2 = Note(100, 72, 1.0, 2.0)
    assert (note2.velocity, note2.pitch, note2.start, note2.end) == (
        100, 72, 1.0, 2.0)
