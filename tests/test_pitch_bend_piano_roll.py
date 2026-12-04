"""Contract tests for how pitch bends participate in piano-roll generation.

The expectations in this module are derived independently of
``Instrument.get_piano_roll`` internals.  They follow only two documented
contracts:

* A MIDI pitch bend (an integer in ``[-8192, 8191]``) is a continuous offset
  in semitones.  Under the General MIDI +/-2 semitone range, the offset is
  ``2.0 * bend / 8192.0`` (see ``pretty_midi.pitch_bend_to_semitones``).  A
  note whose bent pitch falls between two MIDI note numbers is represented
  by splitting the note's velocity between the neighbouring rows in
  proportion to the distance to the exact bent pitch.  Rows outside
  ``[0, 127]`` are not representable and therefore receive no weight.
* A piano-roll column samples the performance over an interval.  With
  ``fs`` and no ``times``, column ``k`` covers ``[k/fs, (k+1)/fs)``; with an
  explicit ``times`` array, output column ``n`` is the mean of the fine
  columns in ``[round(times[n]*fs), round(times[n+1]*fs))`` (the last
  requested time is only a boundary).

Every test below therefore checks the emitted piano roll against an
expectation built from those contracts, plus explicit hand-computed
assertions for the important cases so that a regression is easy to read.
"""

import math

import numpy as np
import pytest

import pretty_midi

FS = 100
VELOCITY = 100
SEMITONE_RANGE = 2.0
MIDI_BEND_SCALE = 8192.0


def _semitones(bend_value):
    """Bend offset in semitones from the General MIDI bend contract."""
    return SEMITONE_RANGE * bend_value / MIDI_BEND_SCALE


def _row_shares(pitch, semitones):
    """Velocity shares (row, fraction) for ``pitch`` bent by ``semitones``.

    Only rows inside the representable range ``[0, 127]`` are emitted; the
    fraction that lands outside that range is discarded.
    """
    exact = pitch + semitones
    lower = int(math.floor(exact))
    fraction = exact - lower
    shares = []
    if 0 <= lower < 128:
        shares.append((lower, 1.0 - fraction))
    if fraction > 0 and 0 <= lower + 1 < 128:
        shares.append((lower + 1, fraction))
    return shares


def _bend_in_effect_at_column(bends, column, fs=FS):
    """Semitone offset applied to a note whose fine column is ``column``.

    A bend takes effect at the column that contains its timestamp,
    ``floor(time * fs)``, and persists until the next bend.
    """
    offset = 0.0
    for bend in sorted(bends, key=lambda b: b.time):
        if int(float(bend.time) * fs) <= column:
            offset = _semitones(bend.pitch)
    return offset


def _raw_piano_roll(note, bends, fs=FS):
    """Fine-grained piano roll implied by the note and its bends."""
    end_time = max([note.end] + [float(b.time) for b in bends])
    roll = np.zeros((128, int(fs * end_time)))
    first = int(note.start * fs)
    last = int(note.end * fs)
    for column in range(first, last):
        shares = _row_shares(note.pitch,
                             _bend_in_effect_at_column(bends, column, fs))
        for row, fraction in shares:
            roll[row, column] += note.velocity * fraction
    return roll


def _piano_roll_at_times(note, bends, fs=FS, times=None):
    """Expected piano roll, sampling the fine columns as documented."""
    if times is None:
        return _raw_piano_roll(note, bends, fs)
    times = np.asarray(times, dtype=float)
    end_time = max([note.end] + [float(b.time) for b in bends])
    if times.size and times[-1] > end_time:
        end_time = times[-1]
    raw = _raw_piano_roll(note, bends, fs)
    width = int(fs * end_time)
    if raw.shape[1] < width:
        padded = np.zeros((128, width))
        padded[:, :raw.shape[1]] = raw
        raw = padded
    indices = np.round(times * fs).astype(int)
    roll = np.zeros((128, times.shape[0]))
    for n, (start, end) in enumerate(zip(indices[:-1], indices[1:])):
        if start < raw.shape[1]:
            if start == end:
                end = start + 1
            roll[:, n] = raw[:, start:end].mean(axis=1)
    return roll


def _instrument(note, bends):
    instrument = pretty_midi.Instrument(0)
    instrument.notes = [note]
    instrument.pitch_bends = list(bends)
    return instrument


def _nonzero_rows(roll):
    return {int(row): roll[row] for row in np.nonzero(np.any(roll, axis=1))[0]}


def test_integer_positive_bend_moves_note_for_remaining_duration():
    """A +1 semitone bend moves the note up one row for the rest of the note,
    keeping the emitted weight equal to the velocity and the duration equal
    to the note's sampling span."""
    note = pretty_midi.Note(VELOCITY, 60, 0.2, 0.8)
    bends = [pretty_midi.PitchBend(4096, 0.4)]  # +1 semitone
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    # 0.0-0.8 s at 100 Hz is 80 columns; the note sounds from column 20,
    # with 20 columns before the bend and 60 after it.
    expected = np.zeros((128, 80))
    expected[60, 20:40] = VELOCITY
    expected[61, 40:80] = VELOCITY
    np.testing.assert_allclose(roll, expected)

    # Distribution matches the bent pitch, and weights track velocity.
    rows = _nonzero_rows(roll)
    assert set(rows) == {60, 61}
    assert np.count_nonzero(rows[60]) == 20
    assert np.count_nonzero(rows[61]) == 40
    assert np.all(rows[60][rows[60] > 0] == VELOCITY)
    assert np.all(rows[61][rows[61] > 0] == VELOCITY)
    # Each active column carries exactly one note velocity.
    assert np.all(roll[:, 20:80].sum(axis=0) == VELOCITY)
    assert roll.sum() == VELOCITY * 60


def test_integer_negative_bend_moves_note_down():
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    bends = [pretty_midi.PitchBend(-8192, 0.3)]  # -2 semitones
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 50))
    expected[60, 10:30] = VELOCITY
    expected[58, 30:50] = VELOCITY
    np.testing.assert_allclose(roll, expected)


def test_fractional_bend_splits_velocity_by_distance_to_bent_pitch():
    """Rows adjacent to an exact fractional bend word the velocity in
    proportion to how close the bent pitch lies to each row."""
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    # 1.25 semitones above 60 is 61.25: 0.75 on row 61, 0.25 on row 62.
    bends = [pretty_midi.PitchBend(5120, 0.3)]
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 50))
    expected[60, 10:30] = VELOCITY
    expected[61, 30:50] = 0.75 * VELOCITY
    expected[62, 30:50] = 0.25 * VELOCITY
    np.testing.assert_allclose(roll, expected)
    # The shares sum back to the full velocity on every bent column.
    assert np.all(roll[:, 30:50].sum(axis=0) == VELOCITY)


def test_fractional_negative_bend_splits_velocity_by_distance_to_bent_pitch():
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    # -1.25 semitones below 60 is 58.75: 0.25 on row 58, 0.75 on row 59.
    bends = [pretty_midi.PitchBend(-5120, 0.3)]
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 50))
    expected[60, 10:30] = VELOCITY
    expected[58, 30:50] = 0.25 * VELOCITY
    expected[59, 30:50] = 0.75 * VELOCITY
    np.testing.assert_allclose(roll, expected)


def test_fractional_bend_over_integer_offset_still_conserves_velocity():
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    # +1.75 semitones: 0.25 on row 61, 0.75 on row 62. 7168 is the
    # corresponding valid bend value within [-8192, 8191].
    bends = [pretty_midi.PitchBend(7168, 0.3)]
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 50))
    expected[60, 10:30] = VELOCITY
    expected[61, 30:50] = 0.25 * VELOCITY
    expected[62, 30:50] = 0.75 * VELOCITY
    np.testing.assert_allclose(roll, expected)
    assert np.all(roll[:, 30:50].sum(axis=0) == VELOCITY)


@pytest.mark.parametrize('pitch,bend_value,bent_shares', [
    # Half a semitone above the top row: the part of the weight that fits
    # on row 127 is 0.5; the 0.5 that would need row 128 is discarded.
    (127, 2048, {127: 0.5}),
    # Half a semitone below the bottom row: 0.5 remains on row 0.
    (0, -2048, {0: 0.5}),
    # A +2 semitone bend from row 126 targets row 128, which is entirely
    # outside the representable range, so the bent segment emits nothing.
    (126, 8192, {}),
    # A -2 semitone bend from row 1 targets row -1, likewise unrepresentable.
    (1, -8192, {}),
])
def test_bend_weights_are_restricted_to_representable_pitch_rows(
        pitch, bend_value, bent_shares):
    """Only the portion of a bent pitch that falls in ``[0, 127]`` is
    representable, so weights on other rows have a clear, bounded meaning
    (velocity times the fraction lying on that representable row).  The
    pre-bend segment keeps the note's original pitch."""
    note = pretty_midi.Note(VELOCITY, pitch, 0.1, 0.5)
    bends = [pretty_midi.PitchBend(bend_value, 0.3)]
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 50))
    # Before the bend, the note sounds at its written pitch for 100%.
    expected[pitch, 10:30] = VELOCITY
    # After the bend, the in-range shares word the velocity.
    for row, share in bent_shares.items():
        expected[row, 30:50] = share * VELOCITY
    np.testing.assert_allclose(roll, expected)

    # No row outside the 128-row representation can be produced.
    assert roll.shape == (128, 50)
    rows = _nonzero_rows(roll)
    assert set(rows) == {pitch} | set(bent_shares)
    # The discarded share is exactly the part outside the range.
    in_range = sum(bent_shares.values())
    assert np.all(roll[:, 30:50].sum(axis=0) == pytest.approx(
        in_range * VELOCITY))


def test_bend_before_onset_applies_to_the_whole_note():
    note = pretty_midi.Note(VELOCITY, 60, 0.2, 0.6)
    bends = [pretty_midi.PitchBend(8192, 0.0)]  # +2 semitones before the note
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 60))
    expected[62, 20:60] = VELOCITY
    np.testing.assert_allclose(roll, expected)


def test_bend_after_note_release_does_not_extend_sounding_duration():
    """A bend timestamp later than the note's release must not manufacture
    sound; it only extends the empty tail of the piano roll."""
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    bends = [pretty_midi.PitchBend(8192, 0.7)]
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    assert roll.shape == (128, 70)
    expected = np.zeros((128, 70))
    expected[60, 10:50] = VELOCITY
    np.testing.assert_allclose(roll, expected)
    # Nothing sounds between the note-off and the trailing bend event.
    assert np.all(roll[:, 50:] == 0)


def test_piecewise_bend_timeline_gives_each_segment_its_own_pitch():
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    bends = [pretty_midi.PitchBend(4096, 0.2),   # +1 semitone
             pretty_midi.PitchBend(0, 0.3),      # back to concert pitch
             pretty_midi.PitchBend(-4096, 0.4)]  # -1 semitone
    roll = _instrument(note, bends).get_piano_roll(fs=FS)

    expected = np.zeros((128, 50))
    expected[60, 10:20] = VELOCITY  # before any bend
    expected[61, 20:30] = VELOCITY  # +1 semitone
    expected[60, 30:40] = VELOCITY  # bend value 0
    expected[59, 40:50] = VELOCITY  # -1 semitone
    np.testing.assert_allclose(roll, expected)
    # The total weight equals velocity times the sounding duration; each
    # segment contributes exactly its sampled duration.
    assert roll.sum() == VELOCITY * 40
    assert np.all(roll[:, 10:50].sum(axis=0) == VELOCITY)
    # Each bend segment stays confined to its own row range.
    assert np.all(roll[61, 10:20] == 0)
    assert np.all(roll[59, 10:39] == 0)


@pytest.mark.parametrize('pitch,start,end,bends', [
    (60, 0.2, 0.8, [pretty_midi.PitchBend(4096, 0.4)]),
    (60, 0.1, 0.5, [pretty_midi.PitchBend(-8192, 0.3)]),
    (60, 0.1, 0.5, [pretty_midi.PitchBend(5120, 0.3)]),
    (60, 0.2, 0.8, [pretty_midi.PitchBend(5120, 0.4)]),
    (127, 0.1, 0.5, [pretty_midi.PitchBend(2048, 0.3)]),
    (0, 0.1, 0.5, [pretty_midi.PitchBend(-2048, 0.3)]),
    (1, 0.1, 0.5, [pretty_midi.PitchBend(-8192, 0.3)]),
    (126, 0.1, 0.5, [pretty_midi.PitchBend(8192, 0.3)]),
    (60, 0.2, 0.6, [pretty_midi.PitchBend(8192, 0.0)]),
    (60, 0.1, 0.5, [pretty_midi.PitchBend(8192, 0.7)]),
    (60, 0.1, 0.5, [pretty_midi.PitchBend(4096, 0.2),
                   pretty_midi.PitchBend(0, 0.3),
                   pretty_midi.PitchBend(-4096, 0.4)]),
    # A bend timestamp that does not land on the sampling grid still takes
    # effect in the column that contains it.
    (60, 0.1, 0.5, [pretty_midi.PitchBend(5120, 0.355)]),
])
def test_piano_roll_matches_independent_bend_contract(
        pitch, start, end, bends):
    """The default (``times=None``) piano roll equals the fine-grained
    contract oracle built solely from MIDI bend semantics and note-on/off
    sampling."""
    note = pretty_midi.Note(VELOCITY, pitch, start, end)
    roll = _instrument(note, bends).get_piano_roll(fs=FS)
    np.testing.assert_allclose(roll, _raw_piano_roll(note, bends, FS))


def test_aggregate_piano_roll_preserves_single_instrument_pitch_bend():
    """A performance's bent pitch means the same thing in a single-instrument
    roll and in the full-song aggregate: the aggregate is exactly the sum
    over instruments, so subtracting the other part recovers the solo part."""
    solo_note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    solo_bends = [pretty_midi.PitchBend(8192, 0.3)]  # solo -> row 62
    solo = _instrument(solo_note, solo_bends)

    other_note = pretty_midi.Note(VELOCITY, 70, 0.1, 0.5)
    other_bends = [pretty_midi.PitchBend(-8192, 0.3)]  # other -> row 68
    other = _instrument(other_note, other_bends)

    single_song = pretty_midi.PrettyMIDI()
    single_song.instruments = [solo]
    full_song = pretty_midi.PrettyMIDI()
    full_song.instruments = [solo, other]

    solo_roll = solo.get_piano_roll(fs=FS)
    other_roll = other.get_piano_roll(fs=FS)
    single_roll = single_song.get_piano_roll(fs=FS)
    aggregate_roll = full_song.get_piano_roll(fs=FS)

    np.testing.assert_allclose(single_roll, solo_roll)
    np.testing.assert_allclose(aggregate_roll, solo_roll + other_roll)
    # The solo performance keeps its pitch meaning inside the aggregate.
    np.testing.assert_allclose(aggregate_roll - other_roll, single_roll)
    assert aggregate_roll[62, 30:50].min() > 0  # solo's bent pitch
    assert aggregate_roll[68, 30:50].min() > 0  # other's bent pitch
    assert np.all(aggregate_roll[60, 30:50] == 0)
    assert np.all(aggregate_roll[70, 30:50] == 0)


def test_aggregate_chroma_agrees_with_instrument_chroma():
    """The folded pitch map of the whole song is the sum of the folded
    instrument maps, so a bend changes pitch class consistently."""
    solo_note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    solo_bends = [pretty_midi.PitchBend(5120, 0.3)]  # 61.25 -> pc 1 (and pc 2)
    solo = _instrument(solo_note, solo_bends)
    other_note = pretty_midi.Note(VELOCITY, 48, 0.3, 0.5)
    other = _instrument(other_note, [])

    song = pretty_midi.PrettyMIDI()
    song.instruments = [solo, other]
    np.testing.assert_allclose(
        song.get_chroma(fs=FS),
        solo.get_chroma(fs=FS) + other.get_chroma(fs=FS))
    # After the bend, pitch 61.25 contributes 0.75 of its velocity to
    # pitch class 1 and 0.25 to pitch class 2.
    assert np.allclose(solo.get_chroma(fs=FS)[1, 30:50], 0.75 * VELOCITY)
    assert np.allclose(solo.get_chroma(fs=FS)[2, 30:50], 0.25 * VELOCITY)
    # The unbent note contributes its original pitch class throughout.
    assert np.allclose(other.get_chroma(fs=FS)[0, 30:50], VELOCITY)


def test_custom_times_still_sample_the_original_performance_interval():
    """Selecting an arbitrary time grid does not change which part of the
    performance a column represents: columns are means over the sampled
    interval and only reflect the bend active within that interval."""
    note = pretty_midi.Note(VELOCITY, 60, 0.2, 0.8)
    bends = [pretty_midi.PitchBend(4096, 0.4)]
    instrument = _instrument(note, bends)

    times = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    roll = instrument.get_piano_roll(fs=FS, times=times)

    # Column 0 covers [0.1, 0.3): half the interval is before the onset,
    # so the note's weight is halved.  Column 1 covers [0.3, 0.5):
    # half at pitch 60, half at pitch 61.  Column 2 covers only the bent
    # sustain.  Column 3 covers the note's final release.  Column 4 begins
    # after the performance ends.
    expected = np.zeros((128, times.shape[0]))
    expected[60] = [0.5 * VELOCITY, 0.5 * VELOCITY, 0, 0, 0]
    expected[61] = [0, 0.5 * VELOCITY, VELOCITY, 0.5 * VELOCITY, 0]
    np.testing.assert_allclose(roll, expected)
    np.testing.assert_allclose(roll, _piano_roll_at_times(note, bends, FS,
                                                          times))


@pytest.mark.parametrize('times', [
    np.array([0.2, 0.4, 0.6, 0.8]),
    np.array([0.1, 0.3, 0.5, 0.7, 0.9]),
    np.linspace(0.0, 0.6, 7),
    np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
])
@pytest.mark.parametrize('bends', [
    [pretty_midi.PitchBend(8192, 0.3)],
    [pretty_midi.PitchBend(5120, 0.3)],
    [pretty_midi.PitchBend(-5120, 0.3)],
    [pretty_midi.PitchBend(4096, 0.2), pretty_midi.PitchBend(0, 0.3),
     pretty_midi.PitchBend(-4096, 0.4)],
])
def test_custom_times_match_the_sampled_bend_contract(times, bends):
    """Across different caller-chosen time grids, each output column equals
    the contract-derived mean over its original synthesized interval."""
    note = pretty_midi.Note(VELOCITY, 60, 0.1, 0.5)
    roll = _instrument(note, bends).get_piano_roll(fs=FS, times=times)
    np.testing.assert_allclose(
        roll, _piano_roll_at_times(note, bends, FS, times))


@pytest.mark.parametrize('fs', [100, 200, 400])
def test_explicit_times_preserve_pitch_meaning_across_sampling_rates(fs):
    """Re-sampling the same performance at a different fine rate yields
    the same pitch meaning at the caller's chosen times, because each
    output interval maps onto the same valid portion of the performance."""
    note = pretty_midi.Note(VELOCITY, 60, 0.2, 0.8)
    bends = [pretty_midi.PitchBend(5120, 0.4)]
    times = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    roll = _instrument(note, bends).get_piano_roll(fs=fs, times=times)
    expected = _piano_roll_at_times(note, bends, fs, times)
    np.testing.assert_allclose(roll, expected)
    # The result is unchanged by sampling rate: the same contract-derived
    # expectation holds at the fixed 100 Hz reference rate too.
    np.testing.assert_allclose(
        roll, _piano_roll_at_times(note, bends, FS, times))


def test_partial_time_window_selects_only_the_covered_performance():
    """When the caller samples only part of the performance, columns map
    onto that covered sub-interval and the rest of the note stays unemitted."""
    note = pretty_midi.Note(VELOCITY, 60, 0.2, 0.8)
    bends = [pretty_midi.PitchBend(4096, 0.4)]
    times = np.array([0.4, 0.5, 0.6])
    roll = _instrument(note, bends).get_piano_roll(fs=FS, times=times)

    expected = np.zeros((128, times.shape[0]))
    # [0.4, 0.5) and [0.5, 0.6) both lie after the bend, before the release.
    expected[61, 0:2] = VELOCITY
    np.testing.assert_allclose(roll, expected)
    # The pre-bend portion (columns before 0.4 s) is not sampled.
    assert np.all(roll[60] == 0)
