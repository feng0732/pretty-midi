"""Unit tests for pitch-bend handling in the offline additive synthesis
chain, :meth:`pretty_midi.Instrument.synthesize` and
:meth:`pretty_midi.PrettyMIDI.synthesize`.

The expected waveforms are derived from the synthesis contract itself rather
than from the implementation.  The existing contract maps every pitch bend
to a piecewise-constant frequency multiplier

    m(t) = 2 ** (semitones / 12),  semitones = 2 * pitch_bend / 8192

on the sample intervals between consecutive bend events (with an implicit
zero bend at the instrument end time).  A note that is already sounding
must keep accumulating the phase of its *time-varying* fundamental, so the
phase argument handed to the waveshape is the frequency integral

    phi[n] = (2*pi*f0/fs) * sum_{k=0}^{n-1} m[k],   phi[0] = 0.

The remaining contract is unchanged: one exponential envelope per note over
its whole ``[start, end)`` sample span, multiplied by velocity and tapered
by the 0.1 s linear fade-out (or a full linear fade for shorter notes),
notes are additively summed into the instrument buffer at the samples
``int(fs*start):int(fs*end)``, and ``PrettyMIDI.synthesize`` sums the
instrument buffers and either peak-normalizes or divides by
``n_instruments * 2**15``.

These tests compare the complete time-domain waveform (and, through a
recording waveshape, the exact phase array) against the independently
computed reference.  Generating audio or matching a peak/RMS value is not
treated as evidence of correctness.
"""

import numpy as np
import pytest

import pretty_midi
from pretty_midi.containers import Note, PitchBend
from pretty_midi.utilities import note_number_to_hz, pitch_bend_to_semitones


def harmonic_wave(phase):
    """A non-sinusoidal periodic waveshape, so the phase contract is checked
    for a waveshape beyond ``np.sin``/``np.cos``."""
    return (np.sin(phase)
            + 0.5 * np.sin(2.0 * phase)
            + 0.25 * np.sin(3.0 * phase))


def make_instrument(notes, bends=(), program=0, is_drum=False):
    """Build an instrument from ``(velocity, pitch, start, end)`` notes and
    ``(pitch_bend_value, time)`` bend events."""
    instrument = pretty_midi.Instrument(program, is_drum=is_drum)
    for velocity, pitch, start, end in notes:
        instrument.notes.append(Note(velocity, pitch, start, end))
    for bend_value, bend_time in bends:
        instrument.pitch_bends.append(PitchBend(bend_value, bend_time))
    return instrument


def bend_multiplier(instrument, fs):
    """Independent re-derivation of the contract's per-sample bend map."""
    end_time = instrument.get_end_time()
    multiplier = np.ones(int(fs * (end_time + 1.0)))
    ordered_bends = sorted(instrument.pitch_bends,
                           key=lambda bend: bend.time)
    terminal_bend = PitchBend(0, end_time)
    for start_bend, end_bend in zip(
            ordered_bends, ordered_bends[1:] + [terminal_bend]):
        first = int(start_bend.time * fs)
        last = int(end_bend.time * fs)
        semitones = pitch_bend_to_semitones(start_bend.pitch)
        multiplier[first:last] = (2.0 ** (1.0 / 12.0)) ** semitones
    return multiplier


def integrated_phase(note, multiplier, fs):
    """Phase obtained by integrating the note's instantaneous frequency."""
    first = int(fs * note.start)
    last = int(fs * note.end)
    frequency = note_number_to_hz(note.pitch)
    # phi[n] = angular step accumulated over samples [0, n); phi[0] == 0.
    accumulated = np.cumsum(multiplier[first:last])
    phase = np.concatenate(([0.0], accumulated[:-1]))
    return (2.0 * np.pi * frequency / fs) * phase


def contract_envelope(n_samples, fs, velocity):
    """The single per-note envelope from the synthesis contract."""
    fade_out = np.linspace(1.0, 0.0, int(0.1 * fs))
    envelope = np.exp(-np.arange(n_samples) / (1.0 * fs))
    if n_samples > fade_out.shape[0]:
        envelope[-fade_out.shape[0]:] *= fade_out
    else:
        envelope *= np.linspace(1.0, 0.0, n_samples)
    return envelope * velocity


def expected_instrument_waveform(instrument, fs, wave=np.sin):
    """Reference rendering of an instrument from frequency integration and
    the documented envelope/placement/mixing contract."""
    output = np.zeros(int(fs * (instrument.get_end_time() + 1.0)))
    if instrument.is_drum:
        return output
    multiplier = bend_multiplier(instrument, fs)
    for note in instrument.notes:
        first = int(fs * note.start)
        last = int(fs * note.end)
        phase = integrated_phase(note, multiplier, fs)
        envelope = contract_envelope(last - first, fs, note.velocity)
        output[first:last] += envelope * wave(phase)
    return output


def expected_midi_waveform(midi, fs, wave=np.sin, normalize=True):
    """Reference rendering of ``PrettyMIDI.synthesize`` mixing rules."""
    waveforms = [expected_instrument_waveform(instrument, fs, wave)
                 for instrument in midi.instruments]
    length = max(waveform.shape[0] for waveform in waveforms)
    mixed = np.zeros(length)
    for waveform in waveforms:
        mixed[:waveform.shape[0]] += waveform
    if normalize:
        peak = np.abs(mixed).max()
        if peak > 0:
            mixed /= peak
    else:
        mixed /= len(midi.instruments) * 2 ** 15
    return mixed


class PhaseRecorder(object):
    """Waveshape callable that records every phase array it receives."""

    def __init__(self, wave=np.sin):
        self.wave = wave
        self.phases = []

    def __call__(self, phase):
        self.phases.append(np.asarray(phase).copy())
        return self.wave(phase)


# (fs, bends[(value, time)], notes[(velocity, pitch, start, end)])
BEND_SCENARIOS = [
    pytest.param(8000, [(4096, 0.5)],
                 [(100, 69, 0.0, 1.0)], id='mid-note-up'),
    pytest.param(8000, [(-4096, 0.5)],
                 [(100, 69, 0.0, 1.0)], id='mid-note-down'),
    pytest.param(44100, [(8191, 0.3)],
                 [(100, 60, 0.0, 1.0)], id='full-range-up'),
    pytest.param(44100, [(-8192, 0.3)],
                 [(100, 60, 0.0, 1.0)], id='full-range-down'),
    pytest.param(22050, [(2048, 0.25), (-8192, 0.6)],
                 [(80, 72, 0.0, 1.0)], id='two-bends-alternating'),
    pytest.param(44100, [(1234, 0.123456), (-567, 0.765432)],
                 [(110, 72, 0.05, 0.9)], id='fractional-bend-times'),
    pytest.param(8000, [(4096, 0.0)],
                 [(100, 69, 0.0, 1.0)], id='bend-at-note-start'),
    pytest.param(8000, [(4096, 1.0)],
                 [(100, 69, 0.0, 1.0)], id='bend-at-note-end'),
    pytest.param(8000, [(4096, 0.1)],
                 [(100, 60, 0.5, 1.0)], id='bend-before-note-start'),
    pytest.param(1000, [(4096, 0.02)],
                 [(127, 84, 0.0, 0.05)], id='short-note-full-fade'),
    pytest.param(44100, [(4096, 0.2), (-2048, 0.5)],
                 [(100, 60, 0.0, 1.0),
                  (90, 64, 0.1, 0.8),
                  (110, 67, 0.3, 1.2)], id='overlapping-notes'),
    pytest.param(1000, [(4096, 0.1)],
                 [(0, 60, 0.0, 0.2)], id='zero-velocity'),
    pytest.param(800, [(8191, 0.1), (-8192, 0.3), (1000, 0.6)],
                 [(64, 48, 0.0, 1.0),
                  (64, 55, 0.2, 0.9)], id='coarse-fs-many-bends'),
    pytest.param(44100, [],
                 [(100, 60, 0.0, 0.5)], id='unbent-baseline'),
]

WAVESHAPES = [
    pytest.param(np.sin, id='sin'),
    pytest.param(np.cos, id='cos'),
    pytest.param(harmonic_wave, id='harmonic'),
]


@pytest.mark.parametrize('wave', WAVESHAPES)
@pytest.mark.parametrize('fs,bends,notes', BEND_SCENARIOS)
def test_bent_waveform_matches_frequency_integral(fs, bends, notes, wave):
    """The whole rendered waveform must equal the integrated-phase reference
    for every bend pattern and waveshape, sample for sample."""
    instrument = make_instrument(notes, bends)
    actual = instrument.synthesize(fs=fs, wave=wave)
    expected = expected_instrument_waveform(instrument, fs, wave)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected,
                               rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize('fs,bend_time,bend_value,pitch', [
    (8000, 0.5, 4096, 69),
    (8000, 0.5, -4096, 69),
    (44100, 0.3, -8192, 60),
    (22050, 0.25, 2048, 72),
])
def test_recorded_phase_is_continuous_frequency_integral(
        fs, bend_time, bend_value, pitch):
    """The phase array the waveshape receives is the accumulated frequency
    integral and its per-sample steps equal the local angular frequency."""
    instrument = make_instrument([(1, pitch, 0.0, 1.0)],
                                 [(bend_value, bend_time)])
    recorder = PhaseRecorder()
    instrument.synthesize(fs=fs, wave=recorder)

    assert len(recorder.phases) == 1
    phase = recorder.phases[0]
    note = instrument.notes[0]
    multiplier = bend_multiplier(instrument, fs)
    expected_phase = integrated_phase(note, multiplier, fs)

    assert phase.shape == expected_phase.shape
    assert phase[0] == 0.0
    np.testing.assert_allclose(phase, expected_phase,
                               rtol=1e-10, atol=1e-7)

    first = int(fs * note.start)
    last = int(fs * note.end)
    local_multiplier = multiplier[first:last]
    angular_step = (2.0 * np.pi * note_number_to_hz(pitch) / fs
                    * local_multiplier[:-1])
    np.testing.assert_allclose(np.diff(phase), angular_step,
                               rtol=1e-9, atol=1e-8)


def test_phase_at_bend_continues_accumulated_phase():
    """At a bend instant the oscillator keeps the phase accumulated so far:
    no reset to zero and no switch to ``new_frequency * elapsed_time``."""
    fs = 8000
    bend_time = 0.5
    bend_value = 4096  # exactly +1 semitone under the +/-2 range mapping
    pitch = 69         # A4, 440 Hz
    instrument = make_instrument([(1, pitch, 0.0, 1.0)],
                                 [(bend_value, bend_time)])
    recorder = PhaseRecorder()
    instrument.synthesize(fs=fs, wave=recorder)
    phase = recorder.phases[0]

    bend_sample = int(bend_time * fs)
    base_angular = 2.0 * np.pi * note_number_to_hz(pitch) / fs
    new_multiplier = (2.0 ** (1.0 / 12.0)
                      ) ** pitch_bend_to_semitones(bend_value)

    # Phase at the bend sample is the integral of the old frequency over
    # the preceding bend_sample intervals.
    np.testing.assert_allclose(
        phase[bend_sample], base_angular * bend_sample,
        rtol=1e-10, atol=1e-7)
    # The step leading into the boundary still uses the old pitch...
    np.testing.assert_allclose(
        phase[bend_sample] - phase[bend_sample - 1], base_angular,
        rtol=1e-9, atol=1e-9)
    # ...and the step leaving it already uses the bent pitch.
    np.testing.assert_allclose(
        phase[bend_sample + 1] - phase[bend_sample],
        base_angular * new_multiplier, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize('bend_value,expected_ratio', [
    (4096, 2.0 ** (1.0 / 12.0)),
    (-4096, 2.0 ** (-1.0 / 12.0)),
    (8191, 2.0 ** (pitch_bend_to_semitones(8191) / 12.0)),
])
def test_bend_changes_the_sounding_pitch(bend_value, expected_ratio):
    """The accumulated phase slope after a bend tracks the bent frequency;
    a bend must actually change the pitch of the ongoing note."""
    fs = 8000
    pitch = 69
    bend_sample = int(0.5 * fs)
    instrument = make_instrument([(1, pitch, 0.0, 1.0)],
                                 [(bend_value, 0.5)])
    recorder = PhaseRecorder()
    instrument.synthesize(fs=fs, wave=recorder)
    steps = np.diff(recorder.phases[0])

    base_step = 2.0 * np.pi * note_number_to_hz(pitch) / fs
    pre_slope = np.median(steps[500:bend_sample - 500])
    post_slope = np.median(steps[bend_sample + 500:bend_sample + 2000])

    np.testing.assert_allclose(pre_slope, base_step, rtol=1e-10)
    np.testing.assert_allclose(post_slope, base_step * expected_ratio,
                               rtol=1e-10)
    if bend_value > 0:
        assert post_slope > pre_slope
    else:
        assert post_slope < pre_slope


def test_bend_keeps_pre_bend_waveform_and_diverges_afterward():
    """The samples before the bend are the same performance as without a
    bend, while the post-bend complete waveform is the integrated bend
    reference (not merely a different peak)."""
    fs = 8000
    bend_time = 0.5
    bend_sample = int(bend_time * fs)
    bent = make_instrument([(100, 69, 0.0, 1.0)], [(4096, bend_time)])
    straight = make_instrument([(100, 69, 0.0, 1.0)])

    bent_audio = bent.synthesize(fs=fs, wave=np.sin)
    straight_audio = straight.synthesize(fs=fs, wave=np.sin)

    # Identical sample-by-sample up to (but not including) the bend sample;
    # the boundary sample agrees to floating-point phase rounding.
    np.testing.assert_array_equal(bent_audio[:bend_sample],
                                 straight_audio[:bend_sample])
    np.testing.assert_allclose(bent_audio[bend_sample],
                               straight_audio[bend_sample], atol=1e-12)
    # After the bend the full waveform meaningfully departs from the
    # unbent performance...
    assert not np.allclose(bent_audio[bend_sample + 1:],
                           straight_audio[bend_sample + 1:], atol=1e-10)
    # ...and matches the independent integral reference exactly in meaning.
    np.testing.assert_allclose(
        bent_audio, expected_instrument_waveform(bent, fs, np.sin),
        rtol=1e-7, atol=1e-6)


@pytest.mark.parametrize('velocity', [1, 64, 127])
@pytest.mark.parametrize('fs,duration,bends', [
    (8000, 1.0, [(4096, 0.5)]),
    (44100, 0.3, [(-2048, 0.1), (4096, 0.25)]),
    (1000, 0.05, [(4096, 0.02)]),
])
def test_envelope_is_one_continuous_performance(velocity, fs, duration,
                                                bends):
    """A bend must not restart or reshape the envelope: one contract envelope
    spans the whole note, with velocity scaling and the end fade."""
    instrument = make_instrument([(velocity, 60, 0.0, duration)], bends)
    # A constant waveshape makes the output equal the envelope itself.
    audio = instrument.synthesize(
        fs=fs, wave=lambda phase: np.ones_like(phase))

    first = 0
    last = int(fs * duration)
    segment = audio[first:last]
    expected_envelope = contract_envelope(last - first, fs, velocity)
    np.testing.assert_allclose(segment, expected_envelope,
                               rtol=1e-12, atol=1e-12)
    # Attack peak is the velocity-scaled first envelope sample.
    assert segment[0] == float(velocity)

    fade_length = int(0.1 * fs)
    if last - first > fade_length:
        # Before the final fade-out the envelope is the single exponential;
        # its log decrement is exactly -1/fs, including across bend times.
        stable = segment[:last - first - fade_length]
        log_steps = np.diff(np.log(stable))
        np.testing.assert_allclose(log_steps, -1.0 / fs,
                                   rtol=1e-9, atol=1e-12)


def test_note_start_and_end_sample_times_are_unchanged():
    """Bend handling must not move note on/off boundaries or the buffer
    length; the phase array length stays the [start, end) sample count."""
    fs = 4000
    start, end, velocity, pitch = 0.25, 0.75, 100, 60
    instrument = make_instrument([(velocity, pitch, start, end)],
                                 [(4096, 0.5)])

    audio = instrument.synthesize(
        fs=fs, wave=lambda phase: np.ones_like(phase))
    first = int(fs * start)
    last = int(fs * end)
    assert (first, last) == (1000, 3000)
    assert audio.shape[0] == int(fs * (end + 1.0)) == 7000

    np.testing.assert_array_equal(audio[:first], np.zeros(first))
    np.testing.assert_array_equal(audio[last:],
                                  np.zeros(audio.shape[0] - last))
    assert audio[first] == float(velocity)

    recorder = PhaseRecorder()
    instrument.synthesize(fs=fs, wave=recorder)
    assert recorder.phases[0].shape == (last - first,)


def test_overlapping_notes_are_mixed_additively():
    """At instrument level overlapping notes keep summing their own
    envelope'd waveforms at absolute sample positions."""
    fs = 4000
    note_a = [(100, 60, 0.0, 0.6)]
    note_b = [(80, 67, 0.2, 0.8)]
    combined = make_instrument(note_a + note_b)
    only_a = make_instrument(note_a)
    only_b = make_instrument(note_b)

    mixed = combined.synthesize(fs=fs, wave=np.sin)
    separate_a = only_a.synthesize(fs=fs, wave=np.sin)
    separate_b = only_b.synthesize(fs=fs, wave=np.sin)

    expected = np.zeros(mixed.shape)
    expected[:separate_a.shape[0]] += separate_a
    expected[:separate_b.shape[0]] += separate_b
    np.testing.assert_allclose(mixed, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('normalize', [True, False])
def test_midi_synthesize_mixes_instruments_with_existing_convention(
        normalize):
    """The top-level mixer must sum instrument waveforms and apply the
    existing peak-normalization / 16-bit-per-instrument scaling."""
    fs = 4000
    midi = pretty_midi.PrettyMIDI()
    midi.instruments = [
        make_instrument([(100, 60, 0.0, 0.8)], [(4096, 0.3)]),
        make_instrument([(90, 64, 0.1, 0.9)], [(-2048, 0.5)]),
    ]

    actual = midi.synthesize(fs=fs, wave=np.sin, normalize=normalize)
    expected = expected_midi_waveform(midi, fs, np.sin, normalize)

    assert actual.shape == expected.shape == (7600,)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-6)
    if normalize:
        np.testing.assert_allclose(np.abs(actual).max(), 1.0,
                                   rtol=1e-12, atol=0.0)
    else:
        # Explicitly lock the non-normalized scale: summed mix divided by
        # the number of instruments times the 16-bit full scale.
        waveforms = [expected_instrument_waveform(instrument, fs, np.sin)
                     for instrument in midi.instruments]
        raw_mix = np.zeros(max(waveform.shape[0] for waveform in waveforms))
        for waveform in waveforms:
            raw_mix[:waveform.shape[0]] += waveform
        np.testing.assert_allclose(
            actual, raw_mix / (len(midi.instruments) * 2 ** 15),
            rtol=1e-7, atol=1e-6)


def test_midi_synthesize_defaults_use_sine_and_peak_normalization():
    midi = pretty_midi.PrettyMIDI()
    midi.instruments = [
        make_instrument([(100, 60, 0.0, 0.5)], [(4096, 0.25)]),
    ]
    actual = midi.synthesize(fs=8000)
    expected = expected_midi_waveform(midi, 8000, np.sin, normalize=True)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(np.abs(actual).max(), 1.0, rtol=1e-12)


def test_drum_instrument_with_bends_stays_silent():
    fs = 1000
    drum = make_instrument([(100, 36, 0.0, 0.2)], [(4096, 0.1)],
                           is_drum=True)
    audio = drum.synthesize(fs=fs)
    assert audio.shape == (int(fs * (drum.get_end_time() + 1.0)),)
    np.testing.assert_array_equal(audio, np.zeros_like(audio))


def test_integral_phase_agrees_with_hand_computed_accumulation():
    """Anchor the reference itself with a tiny case evaluated by an explicit
    sample-by-sample accumulation (no cumsum helper)."""
    fs = 4400
    pitch = 69  # 440 Hz -> one 0.2*pi angular step per unbent sample
    bend_time = 0.005
    bend_value = 4096  # +1 semitone
    start, end = 0.0, 0.02
    bend_sample = int(bend_time * fs)   # 22
    n_samples = int(end * fs)           # 88
    base_step = 2.0 * np.pi * note_number_to_hz(pitch) / fs
    bent_ratio = 2.0 ** (pitch_bend_to_semitones(bend_value) / 12.0)

    multipliers = ([1.0] * bend_sample
                   + [bent_ratio] * (n_samples - bend_sample))
    hand_phase = np.zeros(n_samples)
    for index in range(1, n_samples):
        hand_phase[index] = (hand_phase[index - 1]
                             + base_step * multipliers[index - 1])

    instrument = make_instrument([(1, pitch, start, end)],
                                 [(bend_value, bend_time)])
    recorder = PhaseRecorder()
    instrument.synthesize(fs=fs, wave=recorder)
    np.testing.assert_allclose(recorder.phases[0], hand_phase,
                               rtol=1e-12, atol=1e-10)
    # Exact anchor values at the continuity boundary.
    assert hand_phase[bend_sample] == pytest.approx(
        base_step * bend_sample, rel=1e-12)
    assert hand_phase[bend_sample + 1] == pytest.approx(
        base_step * (bend_sample + bent_ratio), rel=1e-12)
