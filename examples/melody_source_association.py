#!/usr/bin/env python
"""Demonstrate optional note-source association for melody reference data.

The melody evaluation entry point
``PrettyMIDI.get_intervals_and_pitches`` turns a multi-voice MIDI file into
onset-sorted ``(intervals, frequencies)`` reference data.  Passing
``include_sources=True`` adds a row-aligned list of ``NoteAssociation``
records which link every reference row to:

* the note's *current* voice position (index in ``PrettyMIDI.instruments``)
  and note position (index in ``instrument.notes``) -- these change when the
  editor reorders voices or edits notes;
* the note's *original* SMF provenance (track index and the exact
  note-on / note-off event indices captured at import) -- these stay attached
  to the note and remain traceable through ``PrettyMIDI.trace_note_source``.

Newly added notes and notes whose origin cannot be restored carry explicit
``new`` / ``unknown`` markers.  The default call (without
``include_sources``) is unchanged and returns only ``(intervals, pitches)``.

This script builds a small two-voice SMF in a temporary directory (including
equal-pitch overlap and one note-off closing two note-ons), runs the full
workflow, performs editor-style reorder/edit/add operations, and checks the
invariants.  Run with the project environment::

    python examples/melody_source_association.py
"""
from __future__ import print_function

import os
import sys
import tempfile
from pathlib import Path

# Allow running directly from a checkout whose editable install points at a
# preparation copy; always import the package next to this script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import mido
import numpy as np

import pretty_midi


TPQ = 480
TICK_SECONDS = 60.0 / (120.0 * TPQ)


def build_demo_midi(path):
    """Build a two-track song with a tricky paired-note section."""
    mid = mido.MidiFile(ticks_per_beat=TPQ)

    timing = mido.MidiTrack()
    timing.append(mido.MetaMessage('set_tempo', time=0, tempo=500000))
    timing.append(mido.MetaMessage('time_signature', time=0,
                                    numerator=4, denominator=4))
    timing.append(mido.MetaMessage('end_of_track', time=TPQ))
    mid.tracks.append(timing)

    # Track 1: "Strings" -- two overlapping equal-pitch note-ons (events 2
    # and 3) are both closed by the single note-off at event 4.
    strings = mido.MidiTrack()
    strings.append(mido.MetaMessage('track_name', time=0, name='Strings'))
    strings.append(mido.Message('program_change', channel=0, program=48,
                                time=0))
    strings.append(mido.Message('note_on', channel=0, note=72, velocity=88,
                                time=0))      # event 2, tick 0
    strings.append(mido.Message('note_on', channel=0, note=72, velocity=88,
                                time=24))     # event 3, tick 24
    strings.append(mido.Message('note_off', channel=0, note=72, velocity=0,
                                time=72))     # event 4, tick 96 closes both
    strings.append(mido.MetaMessage('end_of_track', time=1))
    mid.tracks.append(strings)

    # Track 2: "Bass" on channel 1.
    bass = mido.MidiTrack()
    bass.append(mido.MetaMessage('track_name', time=0, name='Bass'))
    bass.append(mido.Message('program_change', channel=1, program=32,
                             time=0))
    bass.append(mido.Message('note_on', channel=1, note=36, velocity=80,
                             time=0))
    bass.append(mido.Message('note_off', channel=1, note=36, velocity=0,
                             time=96))
    bass.append(mido.MetaMessage('end_of_track', time=1))
    mid.tracks.append(bass)

    mid.save(path)


def print_reference_table(pm, intervals, frequencies, associations, title):
    print('\n=== {} ==='.format(title))
    header = ('row', 'cur_voice', 'cur_note', 'pitch', 'interval(s)',
              'freq(Hz)', 'origin', 'smf_track', 'on_ev', 'off_ev')
    print('{:>3} {:>9} {:>8} {:>5} {:>15} {:>9} {:>7} {:>9} {:>5} {:>6}'
          .format(*header))
    for row, (iv, fq, assoc) in enumerate(zip(
            intervals, frequencies, associations)):
        print('{:>3} {:>9} {:>8} {:>5} {:>15} {:>9.2f} {:>7} {:>9} '
              '{:>5} {:>6}'.format(
                  row, assoc.instrument_index, assoc.note_index,
                  assoc.note.pitch,
                  '[{:.3f}, {:.3f}]'.format(iv[0], iv[1]), fq,
                  assoc.origin, assoc.track if assoc.track is not None
                  else '-',
                  assoc.start_event if assoc.start_event is not None else '-',
                  assoc.end_event if assoc.end_event is not None else '-'))


def main():
    tmp_dir = tempfile.mkdtemp(prefix='pm_source_demo_')
    midi_path = os.path.join(tmp_dir, 'melody_demo.mid')
    build_demo_midi(midi_path)

    pm = pretty_midi.PrettyMIDI(midi_path)

    # 1) Unrequested call: the historical two-return form and ordering.
    intervals, frequencies = pm.get_intervals_and_pitches()
    print('Legacy call returns {} arrays; first intervals:\n{}'.format(
        len((intervals, frequencies)), intervals))
    assert isinstance(intervals, np.ndarray) and isinstance(frequencies,
                                                            np.ndarray)

    # 2) Request source association: row-aligned third return value.
    iv, fq, associations = pm.get_intervals_and_pitches(include_sources=True)
    assert len(associations) == len(iv) == len(fq)
    assert np.allclose(iv, intervals) and np.allclose(fq, frequencies)
    print_reference_table(pm, iv, fq, associations,
                         'Imported reference with sources')

    # 3) Trace the shared note-off provenance of the overlapping pair.
    shared_end = associations[0].source.end_event
    pair = [a for a in associations
            if a.source.end_event == shared_end and a.source.track == 1]
    assert len(pair) == 2, 'one note-off must close both equal-pitch notes'
    for assoc in pair:
        trace = pm.trace_note_source(assoc)
        assert trace['resolved']
        on_event = trace['start_event']
        off_event = trace['end_event']
        print('Trace row {}: track {} events {} ({}) -> {} ({})'.format(
            assoc.row, assoc.track, assoc.start_event,
            '{} note={}'.format(on_event.type, on_event.note),
            assoc.end_event,
            '{} note={}'.format(off_event.type, off_event.note)))

    # 4) Editor operations: reorder voices, edit a note, add a new note.
    pm.instruments = [pm.instruments[1], pm.instruments[0]]  # Bass first
    edited = pair[0].note
    edited.pitch = 79          # G5
    edited.start = 0.5
    edited.end = 0.75
    # Add a brand-new note to the (now second) Strings voice.
    pm.instruments[1].notes.append(
        pretty_midi.Note(velocity=100, pitch=84, start=1.0, end=1.2))

    iv2, fq2, a2 = pm.get_intervals_and_pitches(include_sources=True)
    print_reference_table(pm, iv2, fq2, a2,
                          'After voice reorder, pitch/time edit and add')

    # Current position vs original source are independently readable.
    edited_assoc = next(a for a in a2 if a.note is edited)
    assert edited_assoc.instrument_index == 1  # Strings moved to voice 1
    assert edited_assoc.source.track == 1       # original SMF track unchanged
    assert edited_assoc.source.start_event == pair[0].source.start_event
    added = [a for a in a2 if a.origin == pretty_midi.ORIGIN_NEW]
    assert len(added) == 1 and not added[0].is_traceable
    assert added[0].track is None

    # 5) Mark evaluation scores back onto the current notes (explicit step).
    scores = [0.0] * len(a2)
    pretty_midi.bind_evaluation_to_notes(a2, scores, attribute='score')
    assert all(hasattr(a.note, 'score') for a in a2)

    # 6) The evaluation call never changed the musical data; writing still
    #    works and a reload gets fresh SMF provenance.
    out_path = os.path.join(tmp_dir, 'melody_demo_edited.mid')
    pm.write(out_path)
    reloaded = pretty_midi.PrettyMIDI(out_path)
    _, _, a3 = reloaded.get_intervals_and_pitches(include_sources=True)
    assert all(a.origin == pretty_midi.ORIGIN_SMF for a in a3)

    print('\nAll demonstration invariants passed.')
    print('Demo MIDI directory: {}'.format(tmp_dir))


if __name__ == '__main__':
    main()
