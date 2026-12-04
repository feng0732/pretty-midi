"""These classes simply hold MIDI data in a convenient form.

"""
from __future__ import print_function

from .utilities import (key_number_to_key_name, KeySignatureInfo,
                        KEY_NUMBER_TO_SMF_KEY_NAME,
                        key_number_to_mode_accidentals)


class Note(object):
    """A note event.

    Parameters
    ----------
    velocity : int
        Note velocity.
    pitch : int
        Note pitch, as a MIDI note number.
    start : float
        Note on time, absolute, in seconds.
    end : float
        Note off time, absolute, in seconds.

    """

    def __init__(self, velocity, pitch, start, end):
        if end < start:
            raise ValueError("Note end time must be greater than start time")
        
        self.velocity = velocity
        self.pitch = pitch
        self.start = start
        self.end = end

    def get_duration(self):
        """Get the duration of the note in seconds."""
        return self.end - self.start

    @property
    def duration(self):
        return self.get_duration()

    def __repr__(self):
        return 'Note(start={:f}, end={:f}, pitch={}, velocity={})'.format(
            self.start, self.end, self.pitch, self.velocity)


class PitchBend(object):
    """A pitch bend event.

    Parameters
    ----------
    pitch : int
        MIDI pitch bend amount, in the range ``[-8192, 8191]``.
    time : float
        Time where the pitch bend occurs.

    """

    def __init__(self, pitch, time):
        self.pitch = pitch
        self.time = time

    def __repr__(self):
        return 'PitchBend(pitch={:d}, time={:f})'.format(self.pitch, self.time)


class ControlChange(object):
    """A control change event.

    Parameters
    ----------
    number : int
        The control change number, in ``[0, 127]``.
    value : int
        The value of the control change, in ``[0, 127]``.
    time : float
        Time where the control change occurs.

    """

    def __init__(self, number, value, time):
        self.number = number
        self.value = value
        self.time = time

    def __repr__(self):
        return ('ControlChange(number={:d}, value={:d}, '
                'time={:f})'.format(self.number, self.value, self.time))


class TimeSignature(object):
    """Container for a Time Signature event, which contains the time signature
    numerator, denominator and the event time in seconds.

    Attributes
    ----------
    numerator : int
        Numerator of time signature.
    denominator : int
        Denominator of time signature.
    time : float
        Time of event in seconds.

    Examples
    --------
    Instantiate a TimeSignature object with 6/8 time signature at 3.14 seconds:

    >>> ts = TimeSignature(6, 8, 3.14)
    >>> print(ts)
    6/8 at 3.14 seconds

    """

    def __init__(self, numerator, denominator, time):
        if not (isinstance(numerator, int) and numerator > 0):
            raise ValueError(
                '{} is not a valid `numerator` type or value'.format(
                    numerator))
        if not (isinstance(denominator, int) and denominator > 0):
            raise ValueError(
                '{} is not a valid `denominator` type or value'.format(
                    denominator))
        if not (isinstance(time, (int, float)) and time >= 0):
            raise ValueError(
                '{} is not a valid `time` type or value'.format(time))

        self.numerator = numerator
        self.denominator = denominator
        self.time = time

    def __repr__(self):
        return "TimeSignature(numerator={}, denominator={}, time={})".format(
            self.numerator, self.denominator, self.time)

    def __str__(self):
        return '{}/{} at {:.2f} seconds'.format(
            self.numerator, self.denominator, self.time)


class KeySignature(object):
    """Contains the key signature and the event time in seconds.
    Only supports major and minor keys.

    Attributes
    ----------
    key_number : int
        Key number according to ``[0, 11]`` Major, ``[12, 23]`` minor.
        For example, 0 is C Major, 12 is C minor.
    time : float
        Time of event in seconds.
    num_accidentals : int or None
        Signed sharp/flat count retained from the source SMF key-signature
        event (positive for sharps, negative for flats).  ``None`` when the
        object was constructed directly in code or the retained spelling no
        longer matches an edited ``key_number``.
    mode : int
        Mode of the event: 0 for major, 1 for minor.  For objects loaded
        from an SMF file this is the raw mode byte; otherwise it is derived
        from ``key_number``.
    input_key_name : str or None
        mido-style key name of the source SMF event (e.g. ``'Cb'`` or
        ``'G#m'``), when provenance was retained.

    Examples
    --------
    Instantiate a C# minor KeySignature object at 3.14 seconds:

    >>> ks = KeySignature(13, 3.14)
    >>> print(ks)
    C# minor at 3.14 seconds

    Use :meth:`info` for the full cross-reference between mode, accidental
    count, internal key number, display name and the representation that
    will be written back to SMF:

    >>> info = ks.info()
    >>> info.key_number
    13
    >>> info.write_key_name
    'C#m'
    """

    def __init__(self, key_number, time, num_accidentals=None, mode=None,
                 input_key_name=None):
        if not all((isinstance(key_number, int),
                    key_number >= 0,
                    key_number < 24)):
            raise ValueError(
                '{} is not a valid `key_number` type or value'.format(
                    key_number))
        if not (isinstance(time, (int, float)) and time >= 0):
            raise ValueError(
                '{} is not a valid `time` type or value'.format(time))

        self.key_number = key_number
        self.time = time
        # Retain the concrete SMF spelling of the imported event so the
        # key-signature cross-reference can distinguish input information
        # from the canonical write-back representation.  These optional
        # arguments do not change the historical (key_number, time) behavior.
        self.num_accidentals = num_accidentals
        self.mode = key_number // 12 if mode is None else mode
        self.input_key_name = input_key_name

    @property
    def key_name(self):
        """Human-readable display name using the legacy pretty_midi naming
        convention, e.g. ``'C# minor'`` or ``'Gb Major'``."""
        return key_number_to_key_name(self.key_number)

    @property
    def sharps_flats(self):
        """Signed sharp/flat count retained from the source SMF event.

        This is an alias for :attr:`num_accidentals` using the SMF spec's
        "sharps/flats" terminology; it is ``None`` when no input provenance
        was retained.
        """
        return self.num_accidentals

    @property
    def mode_name(self):
        """``'major'`` for key numbers 0..11, ``'minor'`` for 12..23."""
        return 'major' if self.key_number < 12 else 'minor'

    @property
    def smf_key_name(self):
        """The mido-style key name that :meth:`pretty_midi.PrettyMIDI.write`
        will use for this ``key_number`` (the canonical write-back spelling)."""
        return KEY_NUMBER_TO_SMF_KEY_NAME[self.key_number]

    @property
    def write_num_accidentals(self):
        """Signed accidental count of the canonical SMF representation that
        :meth:`pretty_midi.PrettyMIDI.write` emits for this key."""
        _, num_accidentals = key_number_to_mode_accidentals(self.key_number)
        return num_accidentals

    def info(self):
        """Return a :class:`~pretty_midi.utilities.KeySignatureInfo`
        cross-reference record for this event.

        The record associates major/minor mode, the signed sharp/flat
        count, the internal key number and the display name, and separately
        reports the spelling retained from the input event (if any) and the
        canonical SMF representation used on write-back.
        """
        return KeySignatureInfo.from_key_signature(self)

    @property
    def reference(self):
        """Alias for :meth:`info`: the structured key-signature
        cross-reference record for this event."""
        return self.info()

    @property
    def mapping(self):
        """Plain-dictionary view of the :meth:`info` cross-reference record,
        including the event time."""
        return self.to_dict()

    def describe(self):
        """Return a one-line explanation of this key event.

        The write-back clause is derived from the same canonical table used
        by :meth:`pretty_midi.PrettyMIDI.write`, so the explanation matches
        the exported SMF representation.  The event time is appended.
        """
        return '{} at {:.2f} seconds'.format(self.info().describe(), self.time)

    def to_dict(self):
        """Return the cross-reference record as a dictionary, including the
        event time."""
        result = self.info().to_dict()
        result['time'] = self.time
        return result

    def is_enharmonic(self, other):
        """Return True if ``other`` is the same tonal key.

        Comparison uses the internal key number, so enharmonic spellings
        (e.g. Cb major and B major) are considered equal and will not be
        reported as key changes.  ``other`` may be another
        :class:`KeySignature`, a :class:`KeySignatureInfo`, a key number or
        any value accepted by
        :func:`pretty_midi.utilities.key_signature_info`.
        """
        return self.info().is_enharmonic_with(other)

    def __repr__(self):
        return "KeySignature(key_number={}, time={})".format(
            self.key_number, self.time)

    def __str__(self):
        return '{} at {:.2f} seconds'.format(
            key_number_to_key_name(self.key_number), self.time)


class Lyric(object):
    """Timestamped lyric text.

    Attributes
    ----------
    text : str
        The text of the lyric.
    time : float
        The time in seconds of the lyric.
    """

    def __init__(self, text, time):
        self.text = text
        self.time = time

    def __repr__(self):
        return 'Lyric(text="{}", time={})'.format(
            self.text.replace('"', r'\"'), self.time)

    def __str__(self):
        return '"{}" at {:.2f} seconds'.format(self.text, self.time)

class Text(object):
    """Timestamped text event.

    Attributes
    ----------
    text : str
        The text.
    time : float
        The time it occurs in seconds.
    """

    def __init__(self, text, time):
        self.text = text
        self.time = time

    def __repr__(self):
        return 'Text(text="{}", time={})'.format(
            self.text.replace('"', r'\"'), self.time)

    def __str__(self):
        return '"{}" at {:.2f} seconds'.format(self.text, self.time)
