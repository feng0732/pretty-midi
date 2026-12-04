"""Utilty functions for converting between MIDI data and human-readable/usable
values

"""

import numpy as np
import re

from .constants import DRUM_MAP, INSTRUMENT_MAP, INSTRUMENT_CLASSES


def key_number_to_key_name(key_number):
    """Convert a key number to a key string.

    Parameters
    ----------
    key_number : int
        Uses pitch classes to represent major and minor keys.
        For minor keys, adds a 12 offset.
        For example, C major is 0 and C minor is 12.

    Returns
    -------
    key_name : str
        Key name in the format ``'(root) (mode)'``, e.g. ``'Gb minor'``.
        Gives preference for keys with flats, with the exception of F#, G# and
        C# minor.
    """

    if not isinstance(key_number, int):
        raise ValueError('`key_number` is not int!')
    if not ((key_number >= 0) and (key_number < 24)):
        raise ValueError('`key_number` is larger than 24')

    # preference to keys with flats
    keys = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb',
            'G', 'Ab', 'A', 'Bb', 'B']

    # circle around 12 pitch classes
    key_idx = key_number % 12
    mode = key_number // 12

    # check if mode is major or minor
    if mode == 0:
        return keys[key_idx] + ' Major'
    elif mode == 1:
        # preference to C#, F# and G# minor
        if key_idx in [1, 6, 8]:
            return keys[key_idx-1] + '# minor'
        else:
            return keys[key_idx] + ' minor'


def key_name_to_key_number(key_string):
    """Convert a key name string to key number.

    Parameters
    ----------
    key_string : str
        Format is ``'(root) (mode)'``, where:
          * ``(root)`` is one of ABCDEFG or abcdefg.  A lowercase root
            indicates a minor key when no mode string is specified.  Optionally
            a # for sharp or b for flat can be specified.

          * ``(mode)`` is optionally specified either as one of 'M', 'Maj',
            'Major', 'maj', or 'major' for major or 'm', 'Min', 'Minor', 'min',
            'minor' for minor.  If no mode is specified and the root is
            uppercase, the mode is assumed to be major; if the root is
            lowercase, the mode is assumed to be minor.

    Returns
    -------
    key_number : int
        Integer representing the key and its mode.  Integers from 0 to 11
        represent major keys from C to B; 12 to 23 represent minor keys from C
        to B.
    """
    # Create lists of possible mode names (major or minor)
    major_strs = ['M', 'Maj', 'Major', 'maj', 'major']
    minor_strs = ['m', 'Min', 'Minor', 'min', 'minor']
    # Construct regular expression for matching key
    pattern = re.compile(
        # Start with any of A-G, a-g
        '^(?P<key>[ABCDEFGabcdefg])'
        # Next, look for #, b, or nothing
        '(?P<flatsharp>[#b]?)'
        # Allow for a space between key and mode
        ' ?'
        # Next, look for any of the mode strings
        '(?P<mode>(?:(?:' +
        # Next, look for any of the major or minor mode strings
        ')|(?:'.join(major_strs + minor_strs) + '))?)$')
    # Match provided key string
    result = re.match(pattern, key_string)
    if result is None:
        raise ValueError('Supplied key {} is not valid.'.format(key_string))
    # Convert result to dictionary
    result = result.groupdict()

    # Map from key string to pitch class number
    key_number = {'c': 0, 'd': 2, 'e': 4, 'f': 5,
                  'g': 7, 'a': 9, 'b': 11}[result['key'].lower()]
    # Increment or decrement pitch class if a flat or sharp was specified
    if result['flatsharp']:
        if result['flatsharp'] == '#':
            key_number += 1
        elif result['flatsharp'] == 'b':
            key_number -= 1
    # Circle around 12 pitch classes
    key_number = key_number % 12
    # Offset if mode is minor, or the key name is lowercase
    if result['mode'] in minor_strs or (result['key'].islower() and
                                        result['mode'] not in major_strs):
        key_number += 12

    return key_number


def mode_accidentals_to_key_number(mode, num_accidentals):
    """Convert a given number of accidentals and mode to a key number.

    Parameters
    ----------
    mode : int
        0 is major, 1 is minor.
    num_accidentals : int
        Positive number is used for sharps, negative number is used for flats.

    Returns
    -------
    key_number : int
        Integer representing the key and its mode.
    """

    if not (isinstance(num_accidentals, int) and
            num_accidentals > -8 and
            num_accidentals < 8):
        raise ValueError('Number of accidentals {} is not valid'.format(
            num_accidentals))
    if mode not in (0, 1):
        raise ValueError('Mode {} is not recognizable, must be 0 or 1'.format(
            mode))

    sharp_keys = 'CGDAEBF'
    flat_keys = 'FBEADGC'

    # check if key signature has sharps or flats
    if num_accidentals >= 0:
        num_sharps = num_accidentals // 6
        key = sharp_keys[num_accidentals % 7] + '#' * int(num_sharps)
    else:
        if num_accidentals == -1:
            key = 'F'
        else:
            key = flat_keys[(-1 * num_accidentals - 1) % 7] + 'b'

    # find major key number
    key += ' Major'

    # use routine to convert from string notation to number notation
    key_number = key_name_to_key_number(key)

    # if minor, offset
    if mode == 1:
        key_number = 12 + ((key_number - 3) % 12)

    return key_number


def key_number_to_mode_accidentals(key_number):
    """Converts a key number to number of accidentals and mode.

    Parameters
    ----------
    key_number : int
        Key number as used in ``pretty_midi``.

    Returns
    -------
    mode : int
        0 for major, 1 for minor.
    num_accidentals : int
        Number of accidentals.
        Positive is for sharps and negative is for flats.
    """

    if not ((isinstance(key_number, int) and
             key_number >= 0 and
             key_number < 24)):
        raise ValueError('Key number {} is not a must be an int between 0 and '
                         '24'.format(key_number))

    pc_to_num_accidentals_major = {0: 0, 1: -5, 2: 2, 3: -3, 4: 4, 5: -1, 6: 6,
                                   7: 1, 8: -4, 9: 3, 10: -2, 11: 5}
    mode = key_number // 12

    if mode == 0:
        num_accidentals = pc_to_num_accidentals_major[key_number]
        return mode, num_accidentals
    elif mode == 1:
        key_number = (key_number + 3) % 12
        num_accidentals = pc_to_num_accidentals_major[key_number]
        return mode, num_accidentals
    else:
        return None


# ---------------------------------------------------------------------------
# Key signature cross-reference
# ---------------------------------------------------------------------------
#
# An SMF key-signature meta event (FF 59 02) stores a pair
# ``(num_accidentals, mode)``: a signed count of sharps (positive) or flats
# (negative), and a mode byte (0 = major, 1 = minor).  pretty_midi instead
# represents a key with a single internal ``key_number`` in ``[0, 23]``
# (0..11 major by tonic pitch class C..B, 12..23 minor C..B).  The internal
# number identifies the tonal center unambiguously in twelve-tone equal
# temperament -- so enharmonic spellings such as Cb major and B major share
# a key number -- but it cannot retain the original sharp/flat spelling of
# the imported event.
#
# The tables, classes and functions in this section cross-reference all four
# ways of naming a key (major/minor mode, signed sharp/flat count, internal
# key number and display name) and keep the representation retained from the
# input separate from the canonical SMF representation used when writing
# back.

#: Canonical mido-style key name emitted by ``PrettyMIDI.write`` for each
#: internal key number.  The list index is the key number (0..11 are the
#: major keys C..B and 12..23 are the minor keys C..B).  This is the single
#: source of truth for the write-back representation; it is intentionally the
#: same spelling table that ``PrettyMIDI.write`` has always used, so MIDI
#: output produced without the new cross-reference feature is unchanged.
KEY_NUMBER_TO_SMF_KEY_NAME = [
    'C', 'Db', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B',
    'Cm', 'C#m', 'Dm', 'D#m', 'Em', 'Fm', 'F#m', 'Gm', 'G#m', 'Am',
    'Bbm', 'Bm']

#: The 30 standard SMF key-signature events, mapped from the raw event pair
#: ``(num_accidentals, mode)`` to the mido-style key name used to decode and
#: encode the meta event.  ``num_accidentals`` is the signed byte stored in
#: the event (positive = number of sharps, negative = number of flats); the
#: standard SMF range is -7..+7.  This mirrors mido's own key signature
#: decoding table.
SMF_KEY_SIGNATURE_NAMES = {
    (-7, 0): 'Cb',
    (-6, 0): 'Gb',
    (-5, 0): 'Db',
    (-4, 0): 'Ab',
    (-3, 0): 'Eb',
    (-2, 0): 'Bb',
    (-1, 0): 'F',
    (0, 0): 'C',
    (1, 0): 'G',
    (2, 0): 'D',
    (3, 0): 'A',
    (4, 0): 'E',
    (5, 0): 'B',
    (6, 0): 'F#',
    (7, 0): 'C#',
    (-7, 1): 'Abm',
    (-6, 1): 'Ebm',
    (-5, 1): 'Bbm',
    (-4, 1): 'Fm',
    (-3, 1): 'Cm',
    (-2, 1): 'Gm',
    (-1, 1): 'Dm',
    (0, 1): 'Am',
    (1, 1): 'Em',
    (2, 1): 'Bm',
    (3, 1): 'F#m',
    (4, 1): 'C#m',
    (5, 1): 'G#m',
    (6, 1): 'D#m',
    (7, 1): 'A#m',
}

#: Inverse of :data:`SMF_KEY_SIGNATURE_NAMES`, mapping an mido-style key
#: name (e.g. ``'Db'`` or ``'G#m'``) to its raw SMF pair
#: ``(num_accidentals, mode)``.
SMF_KEY_NAME_TO_ACCIDENTALS_MODE = {
    key_name: pair for pair, key_name in SMF_KEY_SIGNATURE_NAMES.items()}


def accidentals_description(num_accidentals):
    """Return a human-readable phrase for a signed accidental count.

    Parameters
    ----------
    num_accidentals : int
        Signed number of accidentals: positive for sharps, negative for
        flats, zero for no accidentals.

    Returns
    -------
    description : str
        Phrase such as ``'7 flats'``, ``'1 sharp'`` or
        ``'no accidentals'``.
    """
    if num_accidentals == 0:
        return 'no accidentals'
    if num_accidentals > 0:
        return '{} sharp{}'.format(
            num_accidentals, 's' if num_accidentals != 1 else '')
    num_flats = -num_accidentals
    return '{} flat{}'.format(num_flats, 's' if num_flats != 1 else '')


def _validate_key_number(key_number):
    if not isinstance(key_number, int) or isinstance(key_number, bool):
        raise ValueError('`key_number` is not an int!')
    if not (0 <= key_number < 24):
        raise ValueError('`key_number` must be between 0 and 23')


def _validate_accidentals_mode(num_accidentals, mode):
    if not (isinstance(num_accidentals, int) and
            not isinstance(num_accidentals, bool) and
            -7 <= num_accidentals <= 7):
        raise ValueError(
            'Number of accidentals {} is not valid; expected a signed int '
            'between -7 (7 flats) and 7 (7 sharps).'.format(num_accidentals))
    if mode not in (0, 1):
        raise ValueError('Mode {} is not recognizable, must be 0 (major) '
                         'or 1 (minor).'.format(mode))


class KeySignatureRepresentation(object):
    """A concrete key-signature spelling as carried by an SMF event.

    A representation is the triple of values that fully describes a
    ``key_signature`` meta event in a Standard MIDI File: the signed number
    of sharps/flats, the mode byte and the corresponding mido key name.

    Parameters
    ----------
    num_accidentals : int
        Signed accidental count: positive for sharps, negative for flats
        (standard SMF values range from -7 to 7).
    mode : int
        0 for major, 1 for minor.
    key_name : str, optional
        mido-style key name for the pair (e.g. ``'Db'``, ``'G#m'``).  It is
        inferred from :data:`SMF_KEY_SIGNATURE_NAMES` when omitted.

    Attributes
    ----------
    num_accidentals : int
        Signed accidental count.
    mode : int
        0 for major, 1 for minor.
    key_name : str
        mido-style key name passed to ``mido.MetaMessage('key_signature')``.
    """

    __slots__ = ('num_accidentals', 'mode', 'key_name')

    def __init__(self, num_accidentals, mode, key_name=None):
        _validate_accidentals_mode(num_accidentals, mode)
        pair = (num_accidentals, mode)
        if key_name is None:
            try:
                key_name = SMF_KEY_SIGNATURE_NAMES[pair]
            except KeyError:  # pragma: no cover - guarded by validation
                raise ValueError(
                    'No standard SMF key name for {}'.format(pair))
        self.num_accidentals = num_accidentals
        self.mode = mode
        self.key_name = key_name

    @property
    def mode_name(self):
        """``'major'`` when ``mode`` is 0, otherwise ``'minor'``."""
        return 'major' if self.mode == 0 else 'minor'

    @property
    def full_name(self):
        """Human-readable key name with the mode word spelled out once.

        Major mido names have no mode suffix (e.g. ``'Db'`` ->
        ``'Db major'``); minor mido names already carry a trailing ``m``
        (e.g. ``'G#m'`` -> ``'G# minor'``), which is expanded rather than
        duplicated as ``'G#m minor'``.
        """
        if self.mode == 1 and self.key_name.endswith('m'):
            return self.key_name[:-1] + ' minor'
        return self.key_name + ' ' + self.mode_name

    @property
    def accidental_count(self):
        """Absolute number of sharps or flats."""
        return abs(self.num_accidentals)

    @property
    def accidental_kind(self):
        """``'sharp'``, ``'flat'`` or ``'natural'``."""
        if self.num_accidentals > 0:
            return 'sharp'
        if self.num_accidentals < 0:
            return 'flat'
        return 'natural'

    @property
    def is_sharp(self):
        """True when the spelling uses sharps."""
        return self.num_accidentals > 0

    @property
    def is_flat(self):
        """True when the spelling uses flats."""
        return self.num_accidentals < 0

    def to_tuple(self):
        """Return the raw SMF pair ``(num_accidentals, mode)``."""
        return (self.num_accidentals, self.mode)

    def to_dict(self):
        """Return a plain dictionary with all representation fields."""
        return {
            'num_accidentals': self.num_accidentals,
            'mode': self.mode,
            'mode_name': self.mode_name,
            'key_name': self.key_name,
            'accidental_count': self.accidental_count,
            'accidental_kind': self.accidental_kind,
        }

    def __eq__(self, other):
        if isinstance(other, KeySignatureRepresentation):
            return self.to_tuple() == other.to_tuple()
        if isinstance(other, tuple) and len(other) == 2:
            return self.to_tuple() == other
        return NotImplemented

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    def __hash__(self):
        return hash(self.to_tuple())

    def __repr__(self):
        return ('KeySignatureRepresentation(num_accidentals={}, mode={}, '
                'key_name={!r})').format(
                    self.num_accidentals, self.mode, self.key_name)

    def __str__(self):
        return '{} ({})'.format(
            self.full_name,
            accidentals_description(self.num_accidentals))


class KeySignatureInfo(object):
    """Cross-reference record for a single key-signature event.

    A ``KeySignatureInfo`` ties together the four names used for a key:

    * the mode (major/minor, as ``mode`` / ``mode_name``),
    * the signed sharp/flat count (``num_accidentals`` and friends),
    * the internal pretty_midi key number (``key_number``, 0..23), and
    * the human-readable display name (``display_name``, produced by
      :func:`key_number_to_key_name`).

    It also keeps the two SMF spellings separate:

    * :attr:`input_representation` is the exact ``(num_accidentals, mode,
      key_name)`` carried by the event when it was imported from a file.  It
      is ``None`` for :class:`pretty_midi.KeySignature` objects constructed
      directly in code (or whose provenance no longer matches an edited
      key number).
    * :attr:`write_representation` is the canonical SMF spelling that
      ``PrettyMIDI.write`` actually emits for the event's ``key_number``.
      It is always present and is derived from the same
      :data:`KEY_NUMBER_TO_SMF_KEY_NAME` table used by the writer, so the
      reported write-back representation is guaranteed to match the exported
      bytes.

    Two events with the same ``key_number`` are the same tonal key in
    twelve-tone equal temperament even when their SMF spellings are
    enharmonic equivalents (e.g. Cb major and B major).  Use
    :meth:`is_same_tonal_key` / :meth:`is_enharmonic_with` or
    :func:`compare_key_signatures` to detect key changes without false
    positives from spelling differences.

    Parameters
    ----------
    key_number : int
        Internal pretty_midi key number in ``[0, 23]``.
    input_num_accidentals : int, optional
        Signed accidental count retained from the source SMF event.
    input_mode : int, optional
        Mode byte (0 major / 1 minor) retained from the source event.
    input_key_name : str, optional
        mido-style key name retained from the source event.
    num_accidentals, mode : int, optional
        Convenience aliases for ``input_num_accidentals`` / ``input_mode``
        when constructing a record directly from an SMF event pair.
    """

    #: Flat field names accessible through ``info['field']``.
    _FIELD_ALIASES = {
        'key_name': 'display_name',
        'name': 'display_name',
        'sharps': 'num_sharps',
        'flats': 'num_flats',
    }

    def __init__(self, key_number, input_num_accidentals=None,
                 input_mode=None, input_key_name=None,
                 num_accidentals=None, mode=None):
        # Accept the shorter prompt/style keyword names as aliases for the
        # retained input representation.
        if input_num_accidentals is None and num_accidentals is not None:
            input_num_accidentals = num_accidentals
        if input_mode is None and mode is not None:
            input_mode = mode
        _validate_key_number(key_number)
        self.key_number = key_number
        #: 0 for major, 1 for minor, derived from the key number.
        self.mode = key_number // 12
        #: Pitch class (0..11) of the tonic.
        self.tonic_pitch_class = key_number % 12
        #: Human-readable name using the legacy pretty_midi convention,
        #: e.g. ``'Gb Major'`` or ``'C# minor'``.
        self.display_name = key_number_to_key_name(key_number)

        # The canonical representation the writer produces.  This is the
        # exact same mapping the PrettyMIDI.write key-signature loop uses.
        write_key_name = KEY_NUMBER_TO_SMF_KEY_NAME[key_number]
        write_sf, write_mode = SMF_KEY_NAME_TO_ACCIDENTALS_MODE[write_key_name]
        self.write_representation = KeySignatureRepresentation(
            write_sf, write_mode, write_key_name)

        # The representation retained from the imported event, if any.  A
        # key name alone is enough to recover the raw SMF pair via the
        # standard table (mido has already decoded the event this way).
        if input_num_accidentals is None and input_key_name is not None:
            retained = SMF_KEY_NAME_TO_ACCIDENTALS_MODE.get(input_key_name)
            if retained is not None:
                input_num_accidentals, input_mode = retained
        if input_num_accidentals is None:
            self.input_representation = None
        else:
            if input_mode is None:
                input_mode = self.mode
            self.input_representation = KeySignatureRepresentation(
                input_num_accidentals, input_mode, input_key_name)

    @classmethod
    def from_key_signature(cls, key_signature):
        """Build a record from a :class:`pretty_midi.KeySignature` event.

        Any provenance attributes (``num_accidentals``, ``mode``,
        ``input_key_name``) captured while loading an SMF file are retained.
        If the key number was edited after loading so the retained spelling
        no longer describes the current key, the stale provenance is
        dropped rather than reported as the current input representation.
        """
        key_number = key_signature.key_number
        num_accidentals = getattr(key_signature, 'num_accidentals', None)
        mode = getattr(key_signature, 'mode', None)
        input_key_name = getattr(key_signature, 'input_key_name', None)
        if num_accidentals is not None:
            provenance_mode = mode if mode is not None else key_number // 12
            try:
                provenance_key_number = mode_accidentals_to_key_number(
                    provenance_mode, num_accidentals)
            except ValueError:
                provenance_key_number = None
            if provenance_key_number != key_number:
                num_accidentals = None
                mode = None
                input_key_name = None
        return cls(key_number,
                   input_num_accidentals=num_accidentals,
                   input_mode=mode,
                   input_key_name=input_key_name)

    @classmethod
    def from_smf_event(cls, num_accidentals, mode):
        """Build a catalog record for a raw SMF key-signature event pair."""
        key_number = mode_accidentals_to_key_number(mode, num_accidentals)
        return cls(key_number,
                   input_num_accidentals=num_accidentals,
                   input_mode=mode)

    @property
    def mode_name(self):
        """``'major'`` or ``'minor'``."""
        return 'major' if self.mode == 0 else 'minor'

    @property
    def is_major(self):
        """True for a major key."""
        return self.mode == 0

    @property
    def is_minor(self):
        """True for a minor key."""
        return self.mode == 1

    # -- Input (retained from the source file) convenience fields ----------
    @property
    def input_num_accidentals(self):
        """Signed accidental count of the imported event, or ``None``."""
        if self.input_representation is None:
            return None
        return self.input_representation.num_accidentals

    @property
    def input_mode(self):
        """Mode byte of the imported event, or ``None``."""
        if self.input_representation is None:
            return None
        return self.input_representation.mode

    @property
    def input_key_name(self):
        """mido-style key name of the imported event, or ``None``."""
        if self.input_representation is None:
            return None
        return self.input_representation.key_name

    # -- Write-back (canonical) convenience fields -------------------------
    @property
    def write_num_accidentals(self):
        """Signed accidental count that will be written to SMF."""
        return self.write_representation.num_accidentals

    @property
    def write_mode(self):
        """Mode byte that will be written to SMF."""
        return self.write_representation.mode

    @property
    def write_key_name(self):
        """mido-style key name that the writer will use."""
        return self.write_representation.key_name

    # -- Primary accidental fields (input when retained, else canonical) ---
    @property
    def num_accidentals(self):
        """Signed accidental count of the event's own spelling.

        This is the count retained from the imported SMF event when the
        record has input provenance; otherwise it is the canonical
        write-back count for the internal key number.
        """
        if self.input_representation is not None:
            return self.input_representation.num_accidentals
        return self.write_representation.num_accidentals

    @property
    def accidental_count(self):
        """Absolute number of sharps/flats in the primary spelling."""
        return abs(self.num_accidentals)

    @property
    def accidental_kind(self):
        """``'sharp'``, ``'flat'`` or ``'natural'`` for the primary spelling."""
        return self._representation_for_primary().accidental_kind

    @property
    def num_sharps(self):
        """Number of sharps in the primary spelling (0 for flat keys)."""
        return max(0, self.num_accidentals)

    @property
    def num_flats(self):
        """Number of flats in the primary spelling (0 for sharp keys)."""
        return max(0, -self.num_accidentals)

    @property
    def spelling_changed(self):
        """True if the retained input spelling differs from the write-back
        canonical spelling (an enharmonic respelling of the same key)."""
        return (self.input_representation is not None and
                self.input_representation.to_tuple() !=
                self.write_representation.to_tuple())

    def _representation_for_primary(self):
        if self.input_representation is not None:
            return self.input_representation
        return self.write_representation

    def same_tonal_key(self, other):
        """Return True if ``other`` denotes the same tonal key.

        Comparison is based on the internal key number, so enharmonic
        spellings (e.g. Cb major / B major) compare equal even when their
        SMF accidental counts differ.  ``other`` may be a
        :class:`KeySignatureInfo`, a :class:`pretty_midi.KeySignature`,
        an internal key number, or a ``(num_accidentals, mode)`` pair.
        """
        return key_signature_info(other).key_number == self.key_number

    # Convenience alias emphasizing the enharmonic-equivalence use case.
    def is_enharmonic_with(self, other):
        """Return True if ``other`` is the same tonal key (enharmonic
        equivalent in equal temperament).

        See :meth:`same_tonal_key`.
        """
        return self.same_tonal_key(other)

    def describe(self):
        """Return a one-line human-readable explanation of this event.

        The write-back part is derived from the same canonical table used
        by :meth:`pretty_midi.PrettyMIDI.write`, so the statement about the
        exported SMF representation always matches the actual output.
        """
        write = self.write_representation
        write_spelling = '{} ({})'.format(
            write.full_name,
            accidentals_description(write.num_accidentals))
        write_detail = 'key_signature(num_accidentals={}, mode={})'.format(
            write.num_accidentals, write.mode)
        if self.input_representation is None:
            return (
                'Internal key_number {} is {}; the canonical representation '
                'written back to SMF is {} ({}).').format(
                    self.key_number, self.display_name,
                    write_spelling, write_detail)
        incoming = self.input_representation
        input_spelling = '{} ({})'.format(
            incoming.full_name,
            accidentals_description(incoming.num_accidentals))
        if self.spelling_changed:
            return (
                'Imported key signature {} is an enharmonic spelling of '
                'internal key_number {} (display name {!r}); the write-back '
                'uses the canonical representation {} ({}).').format(
                    input_spelling, self.key_number, self.display_name,
                    write_spelling, write_detail)
        return (
            'Imported key signature {} corresponds to internal key_number '
            '{} (display name {!r}); it is written back to SMF as {} '
            '({}, unchanged).').format(
                input_spelling, self.key_number, self.display_name,
                write_spelling, write_detail)

    def to_dict(self):
        """Return a plain dictionary with the full cross-reference."""
        return {
            'key_number': self.key_number,
            'mode': self.mode,
            'mode_name': self.mode_name,
            'tonic_pitch_class': self.tonic_pitch_class,
            'display_name': self.display_name,
            'num_accidentals': self.num_accidentals,
            'accidental_count': self.accidental_count,
            'accidental_kind': self.accidental_kind,
            'num_sharps': self.num_sharps,
            'num_flats': self.num_flats,
            'input_representation': (
                None if self.input_representation is None
                else self.input_representation.to_dict()),
            'write_representation': self.write_representation.to_dict(),
            'input_num_accidentals': self.input_num_accidentals,
            'input_mode': self.input_mode,
            'input_key_name': self.input_key_name,
            'write_num_accidentals': self.write_num_accidentals,
            'write_mode': self.write_mode,
            'write_key_name': self.write_key_name,
            'spelling_changed': self.spelling_changed,
        }

    def __getitem__(self, key):
        key = self._FIELD_ALIASES.get(key, key)
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key)

    def __contains__(self, key):
        key = self._FIELD_ALIASES.get(key, key)
        return hasattr(self, key)

    def get(self, key, default=None):
        """Mapping-style access with a default."""
        try:
            return self[key]
        except KeyError:
            return default

    def __repr__(self):
        return 'KeySignatureInfo(key_number={}, display_name={!r}, ' \
               'input={}, write={})'.format(
                   self.key_number, self.display_name,
                   repr(self.input_representation),
                   repr(self.write_representation))

    def __str__(self):
        return self.describe()


class KeySignatureChange(object):
    """Result of comparing two key-signature events.

    The comparison verdict is based on the internal key number, i.e. on
    tonal identity.  Enharmonic respellings (same key number, different SMF
    accidental spelling) are therefore reported as ``kind='enharmonic'``
    with :attr:`changed` set to ``False`` -- they are not key changes.

    Attributes
    ----------
    previous, current : KeySignatureInfo
        Cross-reference records for the earlier and later event.
    kind : str
        One of ``'key_change'`` (different key number), ``'enharmonic'``
        (same key number but a different retained SMF spelling) or
        ``'same'`` (same key number and same known spelling).
    changed : bool
        True only when the tonal key actually changes (different key number).
    enharmonic : bool
        True when the two events are enharmonic spellings of the same key.
    """

    __slots__ = ('previous', 'current', 'kind', 'changed', 'enharmonic')

    def __init__(self, previous, current):
        self.previous = key_signature_info(previous)
        self.current = key_signature_info(current)
        if self.previous.key_number != self.current.key_number:
            self.kind = 'key_change'
            self.changed = True
            self.enharmonic = False
        else:
            self.changed = False
            prev_rep = self.previous.input_representation
            curr_rep = self.current.input_representation
            if (prev_rep is not None and curr_rep is not None and
                    prev_rep.to_tuple() != curr_rep.to_tuple()):
                self.kind = 'enharmonic'
                self.enharmonic = True
            else:
                self.kind = 'same'
                self.enharmonic = False

    @property
    def is_key_change(self):
        """True if the comparison reports a genuine tonal key change."""
        return self.changed

    @property
    def is_enharmonic_change(self):
        """True if the comparison is an enharmonic spelling difference."""
        return self.enharmonic

    def describe(self):
        """Return a human-readable verdict, consistent with the records."""
        if self.kind == 'key_change':
            return 'Key change: {} -> {}'.format(
                self.previous.describe(), self.current.describe())
        if self.kind == 'enharmonic':
            prev_name = self.previous._representation_for_primary().full_name
            curr_name = self.current._representation_for_primary().full_name
            return (
                'No key change: {prev} and {curr} are enharmonic spellings '
                'of the same tonal key (key_number {kn}); the SMF '
                'accidental representation changes but the pitch content '
                'does not.').format(
                    prev=prev_name, curr=curr_name,
                    kn=self.previous.key_number)
        return 'Key unchanged: {}'.format(self.current.describe())

    def __repr__(self):
        return 'KeySignatureChange(kind={!r}, previous={!r}, current={!r})' \
            .format(self.kind, self.previous, self.current)

    def __str__(self):
        return self.describe()


def key_signature_info(key_signature=None, key_number=None,
                       num_accidentals=None, mode=None, key_name=None):
    """Resolve any key-signature description to a :class:`KeySignatureInfo`.

    This is the main entry point for the key-signature cross-reference.
    It accepts, flexibly:

    * a :class:`pretty_midi.KeySignature` event (positional or as
      ``key_signature=``), preserving any imported SMF provenance;
    * a :class:`KeySignatureInfo` (returned unchanged);
    * an internal ``key_number`` in ``[0, 23]``;
    * a raw SMF pair via ``num_accidentals`` and ``mode``;
    * an mido/pretty_midi key name string via ``key_name`` (e.g.
      ``'Cb'`` or ``'Gb Major'``);
    * a bare ``(num_accidentals, mode)`` tuple or key name string passed as
      the first positional argument.

    Returns
    -------
    info : KeySignatureInfo
        The cross-reference record associating mode, accidental count,
        internal key number, display name and the input/write-back SMF
        representations.
    """
    if key_signature is not None:
        if isinstance(key_signature, KeySignatureInfo):
            return key_signature
        if isinstance(key_signature, bool):
            raise ValueError('`key_signature` must not be a bool')
        if isinstance(key_signature, int):
            return KeySignatureInfo(key_signature)
        if isinstance(key_signature, tuple):
            if len(key_signature) != 2:
                raise ValueError(
                    'A key signature tuple must be (num_accidentals, mode)')
            return KeySignatureInfo.from_smf_event(*key_signature)
        if isinstance(key_signature, str):
            return key_signature_info(key_name=key_signature)
        if hasattr(key_signature, 'key_number'):
            return KeySignatureInfo.from_key_signature(key_signature)
        raise TypeError(
            'Cannot build KeySignatureInfo from {!r}'.format(key_signature))

    if key_number is not None:
        return KeySignatureInfo(
            key_number,
            input_num_accidentals=num_accidentals,
            input_mode=mode)

    if num_accidentals is not None:
        if mode is None:
            raise ValueError(
                '`mode` (0 major, 1 minor) is required when '
                '`num_accidentals` is supplied')
        return KeySignatureInfo.from_smf_event(num_accidentals, mode)

    if key_name is not None:
        # Prefer the exact standard SMF spelling so the imported
        # representation (including extreme spellings like Cb/C#) is
        # retained instead of being collapsed through key_number alone.
        retained_pair = SMF_KEY_NAME_TO_ACCIDENTALS_MODE.get(key_name)
        if retained_pair is not None:
            retained_sf, retained_mode = retained_pair
            return KeySignatureInfo.from_smf_event(
                retained_sf, retained_mode)
        resolved_key_number = key_name_to_key_number(key_name)
        return KeySignatureInfo(resolved_key_number)

    raise ValueError(
        'Provide a KeySignature, key_number, (num_accidentals, mode) or '
        'key_name to build a KeySignatureInfo')


#: Alias for :func:`key_signature_info` emphasizing the reference lookup.
get_key_signature_info = key_signature_info

#: Descriptive alias for :func:`key_signature_info` (the per-event
#: key-signature cross-reference entry point).
key_signature_reference = key_signature_info


def describe_key_signature(key_signature):
    """Return the human-readable cross-reference explanation for a key event.

    Parameters
    ----------
    key_signature : KeySignature, KeySignatureInfo, int, tuple or str
        Any key signature description accepted by :func:`key_signature_info`.

    Returns
    -------
    description : str
        A one-line explanation associating the input spelling, internal key
        number, display name and the canonical SMF write-back representation.
    """
    return key_signature_info(key_signature).describe()


def key_signature_catalog():
    """Build the full key-signature cross-reference catalog.

    Returns one :class:`KeySignatureInfo` for each of the 30 standard SMF
    key-signature events (15 major and 15 minor spellings from 7 flats to
    7 sharps), ordered by mode (major first) and signed accidental count.
    Every record links the raw input pair to its internal key number,
    display name and canonical write-back representation.

    Returns
    -------
    catalog : list of KeySignatureInfo
        The 30 cross-reference records.
    """
    return [KeySignatureInfo.from_smf_event(num_accidentals, mode)
            for (num_accidentals, mode) in
            sorted(SMF_KEY_SIGNATURE_NAMES, key=lambda pair: (pair[1],
                                                             pair[0]))]


#: Module-level catalog: the 30 :class:`KeySignatureInfo` records returned by
#: :func:`key_signature_catalog`.
KEY_SIGNATURE_CATALOG = key_signature_catalog()

#: Catalog lookup keyed by raw SMF pair ``(num_accidentals, mode)``.
KEY_SIGNATURE_INFO_BY_SMF = {
    info.input_representation.to_tuple(): info
    for info in KEY_SIGNATURE_CATALOG}

#: Canonical record for each internal key number (input provenance unset;
#: the write representation is the canonical SMF spelling).
KEY_SIGNATURE_INFO_BY_KEY_NUMBER = {
    key_number: KeySignatureInfo(key_number) for key_number in range(24)}

#: Alias for :data:`KEY_SIGNATURE_CATALOG`, the full 30-event cross-reference
#: table.
KEY_SIGNATURE_TABLE = KEY_SIGNATURE_CATALOG


def compare_key_signatures(previous, current):
    """Compare two key-signature events for tonal changes.

    Enharmonic equivalents (same internal key number, e.g. Cb major and B
    major) are treated as the same key and do not produce a key change.

    Parameters
    ----------
    previous, current : KeySignature, KeySignatureInfo, int, tuple or str
        The earlier and later key signature, in any form accepted by
        :func:`key_signature_info`.

    Returns
    -------
    change : KeySignatureChange
        The comparison result with ``kind`` in
        ``{'key_change', 'enharmonic', 'same'}``.
    """
    return KeySignatureChange(previous, current)


def key_signatures_are_enharmonic(previous, current):
    """Return True if two key signatures are enharmonic equivalents.

    This is equivalent to comparing their internal key numbers; see
    :meth:`KeySignatureInfo.is_enharmonic_with`.
    """
    return (key_signature_info(previous).key_number ==
            key_signature_info(current).key_number)


def key_signature_change_report(key_signature_changes):
    """Compare consecutive events in a ``key_signature_changes`` list.

    Parameters
    ----------
    key_signature_changes : sequence of KeySignature
        Key signature events in chronological order (as stored on a
        :class:`pretty_midi.PrettyMIDI` object).

    Returns
    -------
    report : list of KeySignatureChange
        One comparison per adjacent pair of events.  Enharmonic respellings
        are reported as ``'enharmonic'`` with ``changed=False``.
    """
    return [compare_key_signatures(previous, current)
            for previous, current in zip(key_signature_changes,
                                         key_signature_changes[1:])]


def key_signature_mapping(key_signature=None):
    """Return plain-data key-signature cross-reference(s).

    With no argument, return the full mapping for all 24 internal key
    numbers: a dict keyed by internal ``key_number`` (0..11 major C..B,
    12..23 minor C..B), where each value is a dictionary associating the
    mode, the canonical signed sharp/flat count used on write-back, the
    internal key number and the legacy display name, together with the
    exact SMF key name emitted by the writer.

    With a ``key_signature`` argument (a :class:`pretty_midi.KeySignature`,
    :class:`KeySignatureInfo`, key number, ``(num_accidentals, mode)`` pair
    or key name string), return the plain dictionary cross-reference for
    that single event, including its retained input representation and its
    canonical write-back representation.

    This is a convenience view over :class:`KeySignatureInfo` for editors
    or other consumers that prefer plain dictionaries.

    Returns
    -------
    mapping : dict
        ``{key_number: info.to_dict()}`` for all 24 key numbers when called
        without an argument, otherwise ``KeySignatureInfo.to_dict()``.
    """
    if key_signature is not None:
        return key_signature_info(key_signature).to_dict()
    return {key_number: KEY_SIGNATURE_INFO_BY_KEY_NUMBER[key_number].to_dict()
            for key_number in range(24)}


#: Plain-data version of :func:`key_signature_mapping`, keyed by key number.
KEY_SIGNATURE_MAPPING = key_signature_mapping()


def qpm_to_bpm(quarter_note_tempo, numerator, denominator):
    """Converts from quarter notes per minute to beats per minute.

    Parameters
    ----------
    quarter_note_tempo : float
        Quarter note tempo.
    numerator : int
        Numerator of time signature.
    denominator : int
        Denominator of time signature.

    Returns
    -------
    bpm : float
        Tempo in beats per minute.
    """

    if not (isinstance(quarter_note_tempo, (int, float)) and
            quarter_note_tempo > 0):
        raise ValueError(
            'Quarter notes per minute must be an int or float '
            'greater than 0, but {} was supplied'.format(quarter_note_tempo))
    if not (isinstance(numerator, int) and numerator > 0):
        raise ValueError(
            'Time signature numerator must be an int greater than 0, but {} '
            'was supplied.'.format(numerator))
    if not (isinstance(denominator, int) and denominator > 0):
        raise ValueError(
            'Time signature denominator must be an int greater than 0, but {} '
            'was supplied.'.format(denominator))

    # denominator is whole, half, quarter, eighth, sixteenth or 32nd note
    if denominator in [1, 2, 4, 8, 16, 32]:
        # simple triple
        if numerator == 3:
            return quarter_note_tempo * denominator / 4.0
        # compound meter 6/8*n, 9/8*n, 12/8*n...
        elif numerator % 3 == 0:
            return quarter_note_tempo / 3.0 * denominator / 4.0
        # strongly assume two eighths equal a beat
        else:
            return quarter_note_tempo * denominator / 4.0
    else:
        return quarter_note_tempo


def note_number_to_hz(note_number):
    """Convert a (fractional) MIDI note number to its frequency in Hz.

    Parameters
    ----------
    note_number : float
        MIDI note number, can be fractional.

    Returns
    -------
    note_frequency : float
        Frequency of the note in Hz.

    """
    # MIDI note numbers are defined as the number of semitones relative to C0
    # in a 440 Hz tuning
    return 440.0*(2.0**((note_number - 69)/12.0))


def hz_to_note_number(frequency):
    """Convert a frequency in Hz to a (fractional) note number.

    Parameters
    ----------
    frequency : float
        Frequency of the note in Hz.

    Returns
    -------
    note_number : float
        MIDI note number, can be fractional.

    """
    # MIDI note numbers are defined as the number of semitones relative to C0
    # in a 440 Hz tuning
    return 12*(np.log2(frequency) - np.log2(440.0)) + 69


def note_name_to_number(note_name):
    """Converts a note name in the format
    ``'(note)(accidental)(octave number)'`` (e.g. ``'C#4'``) to MIDI note
    number.

    ``'(note)'`` is required, and is case-insensitive.

    ``'(accidental)'`` should be ``''`` for natural, ``'#'`` for sharp and
    ``'!'`` or ``'b'`` for flat.

    If ``'(octave)'`` is ``''``, octave 0 is assumed.

    Parameters
    ----------
    note_name : str
        A note name, as described above.

    Returns
    -------
    note_number : int
        MIDI note number corresponding to the provided note name.

    Notes
    -----
        Thanks to Brian McFee.

    """

    # Map note name to the semitone
    pitch_map = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
    # Relative change in semitone denoted by each accidental
    acc_map = {'#': 1, '': 0, 'b': -1, '!': -1}

    # Reg exp will raise an error when the note name is not valid
    try:
        # Extract pitch, octave, and accidental from the supplied note name
        match = re.match(r'^(?P<n>[A-Ga-g])(?P<off>[#b!]?)(?P<oct>[+-]?\d+)$',
                         note_name)

        pitch = match.group('n').upper()
        offset = acc_map[match.group('off')]
        octave = int(match.group('oct'))
    except:
        raise ValueError('Improper note format: {}'.format(note_name))

    # Convert from the extrated ints to a full note number
    return 12*(octave + 1) + pitch_map[pitch] + offset


def note_number_to_name(note_number):
    """Convert a MIDI note number to its name, in the format
    ``'(note)(accidental)(octave number)'`` (e.g. ``'C#4'``).

    Parameters
    ----------
    note_number : int
        MIDI note number.  If not an int, it will be rounded.

    Returns
    -------
    note_name : str
        Name of the supplied MIDI note number.

    Notes
    -----
        Thanks to Brian McFee.

    """

    # Note names within one octave
    semis = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

    # Ensure the note is an int
    note_number = int(np.round(note_number))

    # Get the semitone and the octave, and concatenate to create the name
    return semis[note_number % 12] + str(note_number//12 - 1)


def note_number_to_drum_name(note_number):
    """Converts a MIDI note number in a percussion instrument to the
    corresponding drum name, according to the General MIDI standard.

    Any MIDI note number outside of the valid range (note 35-81, zero-indexed)
    will result in an empty string.

    Parameters
    ----------
    note_number : int
        MIDI note number.  If not an int, it will be rounded.

    Returns
    -------
    drum_name : str
        Name of the drum for this note for a percussion instrument.

    Notes
    -----
        See http://www.midi.org/techspecs/gm1sound.php

    """

    # Ensure note is an int
    note_number = int(np.round(note_number))
    # General MIDI only defines drum names for notes 35-81
    if note_number < 35 or note_number > 81:
        return ''
    else:
        # Our DRUM_MAP starts from index 0; drum names start from 35
        return DRUM_MAP[note_number - 35]


def __normalize_str(name):
    """Removes all non-alphanumeric characters from a string and converts
    it to lowercase.

    """
    return ''.join(ch for ch in name if ch.isalnum()).lower()


def drum_name_to_note_number(drum_name):
    """Converts a drum name to the corresponding MIDI note number for a
    percussion instrument.  Conversion is case, whitespace, and
    non-alphanumeric character insensitive.

    Parameters
    ----------
    drum_name : str
        Name of a drum which exists in the general MIDI standard.
        If the drum is not found, a ValueError is raised.

    Returns
    -------
    note_number : int
        The MIDI note number corresponding to this drum.

    Notes
    -----
        See http://www.midi.org/techspecs/gm1sound.php

    """

    normalized_drum_name = __normalize_str(drum_name)
    # Create a list of the entries DRUM_MAP, normalized, to search over
    normalized_drum_names = [__normalize_str(name) for name in DRUM_MAP]

    # If the normalized drum name is not found, complain
    try:
        note_index = normalized_drum_names.index(normalized_drum_name)
    except:
        raise ValueError('{} is not a valid General MIDI drum '
                         'name.'.format(drum_name))

    # If an index was found, it will be 0-based; add 35 to get the note number
    return note_index + 35


def program_to_instrument_name(program_number):
    """Converts a MIDI program number to the corresponding General MIDI
    instrument name.

    Parameters
    ----------
    program_number : int
        MIDI program number, between 0 and 127.

    Returns
    -------
    instrument_name : str
        Name of the instrument corresponding to this program number.

    Notes
    -----
        See http://www.midi.org/techspecs/gm1sound.php

    """

    # Check that the supplied program is in the valid range
    if program_number < 0 or program_number > 127:
        raise ValueError('Invalid program number {}, should be between 0 and'
                         ' 127'.format(program_number))
    # Just grab the name from the instrument mapping list
    return INSTRUMENT_MAP[program_number]


def instrument_name_to_program(instrument_name):
    """Converts an instrument name to the corresponding General MIDI program
    number.  Conversion is case, whitespace, and non-alphanumeric character
    insensitive.

    Parameters
    ----------
    instrument_name : str
        Name of an instrument which exists in the general MIDI standard.
        If the instrument is not found, a ValueError is raised.

    Returns
    -------
    program_number : int
        The MIDI program number corresponding to this instrument.

    Notes
    -----
        See http://www.midi.org/techspecs/gm1sound.php

    """

    normalized_inst_name = __normalize_str(instrument_name)
    # Create a list of the entries INSTRUMENT_MAP, normalized, to search over
    normalized_inst_names = [__normalize_str(name) for name in
                             INSTRUMENT_MAP]

    # If the normalized drum name is not found, complain
    try:
        program_number = normalized_inst_names.index(normalized_inst_name)
    except:
        raise ValueError('{} is not a valid General MIDI instrument '
                         'name.'.format(instrument_name))

    # Return the index (program number) if a match was found
    return program_number


def program_to_instrument_class(program_number):
    """Converts a MIDI program number to the corresponding General MIDI
    instrument class.

    Parameters
    ----------
    program_number : int
        MIDI program number, between 0 and 127.

    Returns
    -------
    instrument_class : str
        Name of the instrument class corresponding to this program number.

    Notes
    -----
        See http://www.midi.org/techspecs/gm1sound.php

    """

    # Check that the supplied program is in the valid range
    if program_number < 0 or program_number > 127:
        raise ValueError('Invalid program number {}, should be between 0 and'
                         ' 127'.format(program_number))
    # Just grab the name from the instrument mapping list
    return INSTRUMENT_CLASSES[int(program_number)//8]


def pitch_bend_to_semitones(pitch_bend, semitone_range=2.):
    """Convert a MIDI pitch bend value (in the range ``[-8192, 8191]``) to the
    bend amount in semitones.

    Parameters
    ----------
    pitch_bend : int
        MIDI pitch bend amount, in ``[-8192, 8191]``.
    semitone_range : float
        Convert to +/- this semitone range.  Default is 2., which is the
        General MIDI standard +/-2 semitone range.

    Returns
    -------
    semitones : float
        Number of semitones corresponding to this pitch bend amount.

    """

    return semitone_range*pitch_bend/8192.0


def semitones_to_pitch_bend(semitones, semitone_range=2.):
    """Convert a semitone value to the corresponding MIDI pitch bend integer.

    Parameters
    ----------
    semitones : float
        Number of semitones for the pitch bend.
    semitone_range : float
        Convert to +/- this semitone range.  Default is 2., which is the
        General MIDI standard +/-2 semitone range.

    Returns
    -------
    pitch_bend : int
        MIDI pitch bend amount, in ``[-8192, 8191]``.

    """
    return int(8192*(semitones/semitone_range))
