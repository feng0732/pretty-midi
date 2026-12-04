"""Tests for the key-signature cross-reference feature.

These tests cover the mapping between SMF key-signature events
(``(num_accidentals, mode)``), pretty_midi internal key numbers, major/minor
mode and display names, the distinction between the representation retained
from the input and the canonical representation written back to SMF, and
enharmonic-safe key-change detection.
"""

import io

import mido
import pytest

import pretty_midi
from pretty_midi.utilities import (
    KEY_NUMBER_TO_SMF_KEY_NAME,
    SMF_KEY_SIGNATURE_NAMES,
    SMF_KEY_NAME_TO_ACCIDENTALS_MODE,
    KeySignatureInfo,
    KeySignatureRepresentation,
    key_signature_catalog,
    key_signature_info,
    key_signature_mapping,
    compare_key_signatures,
    key_signatures_are_enharmonic,
    key_signature_change_report,
    accidentals_description,
)


# All 30 standard SMF key-signature spellings, ordered as in the spec table.
ALL_SMF_PAIRS = sorted(SMF_KEY_SIGNATURE_NAMES, key=lambda p: (p[1], p[0]))

# The six events whose canonical write-back spelling differs from the raw
# imported spelling (extreme circle-of-fifths spellings and the F#/Gb tie).
REPRESENTATION_CHANGES = {
    (-7, 0): (11, (5, 0)),    # Cb major   -> B major
    (-6, 0): (6, (6, 0)),     # Gb major  -> F# major
    (7, 0): (1, (-5, 0)),     # C# major  -> Db major
    (-7, 1): (20, (5, 1)),    # Ab minor  -> G# minor
    (-6, 1): (15, (6, 1)),    # Eb minor  -> D# minor
    (7, 1): (22, (-5, 1)),    # A# minor  -> Bb minor
}


def make_key_signature_midi(key_names, ticks_per_beat=480):
    """Build an in-memory SMF with one key_signature event per key name."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    for i, name in enumerate(key_names):
        track.append(mido.MetaMessage(
            'key_signature', time=0 if i == 0 else ticks_per_beat,
            key=name))
    mid.tracks.append(track)
    buffer = io.BytesIO()
    mid.save(file=buffer)
    buffer.seek(0)
    return buffer


def read_written_key_pairs(pm):
    """Write a PrettyMIDI object and return the raw SMF key pairs."""
    buffer = io.BytesIO()
    pm.write(buffer)
    buffer.seek(0)
    written = mido.MidiFile(file=buffer)
    pairs = []
    for track in written.tracks:
        for event in track:
            if event.type == 'key_signature':
                pairs.append(SMF_KEY_NAME_TO_ACCIDENTALS_MODE[event.key])
    return pairs


def test_catalog_covers_all_standard_smf_events():
    catalog = key_signature_catalog()
    assert len(catalog) == 30
    assert {info.input_representation.to_tuple() for info in catalog} == \
        set(ALL_SMF_PAIRS)
    # Every internal key number 0..23 has a canonical record.
    assert sorted(pretty_midi.KEY_SIGNATURE_INFO_BY_KEY_NUMBER) == list(range(24))
    mapping = key_signature_mapping()
    assert sorted(mapping) == list(range(24))
    for key_number, record in mapping.items():
        assert record['key_number'] == key_number
        assert record['write_key_name'] == KEY_NUMBER_TO_SMF_KEY_NAME[key_number]


@pytest.mark.parametrize('pair', ALL_SMF_PAIRS)
def test_catalog_record_fields(pair):
    num_accidentals, mode = pair
    info = KeySignatureInfo.from_smf_event(num_accidentals, mode)
    expected_key_number = pretty_midi.mode_accidentals_to_key_number(
        mode, num_accidentals)
    assert info.key_number == expected_key_number
    assert info.mode == mode
    assert info.mode_name == ('major' if mode == 0 else 'minor')
    assert info.tonic_pitch_class == expected_key_number % 12
    assert info.display_name == \
        pretty_midi.key_number_to_key_name(expected_key_number)
    # The write representation is always the canonical table spelling and
    # agrees with key_number_to_mode_accidentals.
    canonical_mode, canonical_sf = \
        pretty_midi.key_number_to_mode_accidentals(expected_key_number)
    assert info.write_representation.to_tuple() == \
        (canonical_sf, canonical_mode)
    assert info.write_key_name == KEY_NUMBER_TO_SMF_KEY_NAME[expected_key_number]
    # The input representation retains the exact raw event pair.
    assert info.input_representation.to_tuple() == pair
    assert info.input_key_name == SMF_KEY_SIGNATURE_NAMES[pair]
    # Mapping access and to_dict agree with attributes.
    assert info['key_number'] == info.key_number
    assert info['display_name'] == info.display_name
    assert info.to_dict()['write_representation']['key_name'] == \
        info.write_key_name


@pytest.mark.parametrize('pair,expected', list(REPRESENTATION_CHANGES.items()))
def test_extreme_spellings_report_canonical_writeback(pair, expected):
    expected_key_number, write_pair = expected
    info = KeySignatureInfo.from_smf_event(*pair)
    assert info.key_number == expected_key_number
    assert info.spelling_changed is True
    assert info.write_representation.to_tuple() == write_pair
    # The explanation must name the actual write-back spelling (rendered
    # with the mode word spelled out) and its signed accidental count.
    description = info.describe()
    assert info.write_representation.full_name in description
    assert str(write_pair[0]) in description
    assert 'num_accidentals={}'.format(write_pair[0]) in description
    assert 'mode={}'.format(write_pair[1]) in description


@pytest.mark.parametrize('pair', ALL_SMF_PAIRS)
def test_import_export_report_matches_actual_smf_bytes(pair):
    key_name = SMF_KEY_SIGNATURE_NAMES[pair]
    midi_file = make_key_signature_midi([key_name])
    pm = pretty_midi.PrettyMIDI(midi_file)
    assert len(pm.key_signature_changes) == 1
    ks = pm.key_signature_changes[0]
    # The loader retains the raw input spelling and mode.
    assert ks.key_number == pretty_midi.key_name_to_key_number(key_name)
    assert ks.num_accidentals == pair[0]
    assert ks.sharps_flats == pair[0]
    assert ks.mode == pair[1]
    assert ks.input_key_name == key_name

    info = ks.info()
    assert info.input_representation.to_tuple() == pair

    # The representation reported for write-back must equal the bytes that
    # PrettyMIDI.write actually produces.
    actual_pairs = read_written_key_pairs(pm)
    assert actual_pairs == [info.write_representation.to_tuple()]


def test_all_thirty_events_roundtrip_report_consistency():
    names = [SMF_KEY_SIGNATURE_NAMES[pair] for pair in ALL_SMF_PAIRS]
    pm = pretty_midi.PrettyMIDI(make_key_signature_midi(names))
    assert len(pm.key_signature_changes) == 30
    infos = pm.key_signature_reference()
    actual_pairs = read_written_key_pairs(pm)
    for ks, info, actual_pair in zip(
            pm.key_signature_changes, infos, actual_pairs):
        assert info.write_representation.to_tuple() == actual_pair
        # The container-level explanation always surfaces the exact
        # canonical write-back spelling and event time.
        assert info.write_representation.full_name in ks.describe()
        assert 'at ' in ks.describe()
        # Minor names must not be rendered with a duplicated mode marker
        # (e.g. "Am minor" is forbidden; "A minor" is used).
        assert 'm minor' not in info.describe()


def test_enharmonic_successions_are_not_key_changes():
    # Six pairs of enharmonic spellings, each collapsing to one key number.
    sequence = ['Cb', 'B', 'Gb', 'F#', 'C#', 'Db',
                'Abm', 'G#m', 'Ebm', 'D#m', 'A#m', 'Bbm']
    pm = pretty_midi.PrettyMIDI(make_key_signature_midi(sequence))
    report = pm.key_signature_changes_report()
    assert len(report) == 11
    # Within each enharmonic pair: same key number, no tonal change.
    for index in (0, 2, 4, 6, 8, 10):
        change = report[index]
        assert change.changed is False
        assert change.is_key_change is False
        assert change.kind == 'enharmonic'
        assert change.enharmonic is True
        assert change.previous.key_number == change.current.key_number
        assert change.previous.key_number == \
            pm.key_signature_changes[index].key_number
    # Between different tonal centers: genuine key changes.
    for index in (1, 3, 5, 7, 9):
        change = report[index]
        assert change.changed is True
        assert change.kind == 'key_change'
        assert change.enharmonic is False


def test_compare_helpers_accept_multiple_input_forms():
    cb = pretty_midi.KeySignature(11, 0.0, num_accidentals=-7, mode=0,
                                  input_key_name='Cb')
    b = pretty_midi.KeySignature(11, 1.0, num_accidentals=5, mode=0,
                                input_key_name='B')
    assert key_signatures_are_enharmonic(cb, b)
    assert key_signatures_are_enharmonic('Cb', 'B')
    assert key_signatures_are_enharmonic((-7, 0), (5, 0))
    assert key_signatures_are_enharmonic(11, 11)
    assert not key_signatures_are_enharmonic(11, 0)
    change = compare_key_signatures(cb, b)
    assert change.kind == 'enharmonic'
    assert 'No key change' in change.describe()
    same = compare_key_signatures(b, b)
    assert same.kind == 'same' and same.changed is False
    with pytest.raises(ValueError):
        key_signature_info()


def test_programmatic_key_signature_has_canonical_only():
    ks = pretty_midi.KeySignature(6, 2.5)
    # Legacy behavior of the core fields and string is unchanged.
    assert ks.key_number == 6
    assert ks.time == 2.5
    assert str(ks) == 'Gb Major at 2.50 seconds'
    assert repr(ks) == 'KeySignature(key_number=6, time=2.5)'
    # No input provenance for code-constructed events.
    assert ks.num_accidentals is None
    assert ks.sharps_flats is None
    info = ks.info()
    assert isinstance(info, KeySignatureInfo)
    assert info.input_representation is None
    # key_number 6 is the F#/Gb tie: the writer canonically uses F# (6 sharps).
    assert info.display_name == 'Gb Major'
    assert info.write_key_name == 'F#'
    assert info.write_num_accidentals == 6
    assert ks.smf_key_name == 'F#'
    assert ks.write_num_accidentals == 6
    assert 'F# major (6 sharps)' in ks.describe()
    # to_dict includes time for the container convenience method.
    record = ks.to_dict()
    assert record['time'] == 2.5
    assert record['key_number'] == 6


def test_key_signature_str_legacy_examples_unchanged():
    assert str(pretty_midi.KeySignature(13, 3.14)) == \
        'C# minor at 3.14 seconds'
    assert pretty_midi.KeySignature(0, 0.0).key_name == 'C Major'
    assert pretty_midi.KeySignature(12, 0.0).mode_name == 'minor'


def test_editing_key_number_invalidates_stale_provenance():
    pm = pretty_midi.PrettyMIDI(make_key_signature_midi(['Cb']))
    ks = pm.key_signature_changes[0]
    assert ks.info().input_num_accidentals == -7
    # Simulate an editor changing the tonal key after import.
    ks.key_number = 0
    info = ks.info()
    assert info.key_number == 0
    assert info.input_representation is None
    assert info.write_key_name == 'C'
    assert info.spelling_changed is False


def test_representation_value_object():
    rep = KeySignatureRepresentation(-7, 0)
    assert rep.key_name == 'Cb'
    assert rep.mode_name == 'major'
    assert rep.full_name == 'Cb major'
    assert str(rep) == 'Cb major (7 flats)'
    assert rep.accidental_count == 7
    assert rep.accidental_kind == 'flat'
    assert rep.is_flat and not rep.is_sharp
    assert rep.to_tuple() == (-7, 0)
    assert rep == (-7, 0)
    assert rep == KeySignatureRepresentation(-7, 0)
    assert hash(rep) == hash(KeySignatureRepresentation(-7, 0))
    # Minor mido names carry a trailing 'm'; full_name expands it once.
    assert KeySignatureRepresentation(-7, 1).full_name == 'Ab minor'
    assert str(KeySignatureRepresentation(0, 1)) == 'A minor (no accidentals)'
    assert KeySignatureRepresentation(6, 1).full_name == 'D# minor'
    assert accidentals_description(0) == 'no accidentals'
    assert accidentals_description(1) == '1 sharp'
    assert accidentals_description(3) == '3 sharps'
    assert accidentals_description(-2) == '2 flats'
    with pytest.raises(ValueError):
        KeySignatureRepresentation(8, 0)
    with pytest.raises(ValueError):
        KeySignatureRepresentation(0, 2)


def test_change_report_on_plain_list():
    changes = key_signature_change_report([
        pretty_midi.KeySignature(0, 0.0),
        pretty_midi.KeySignature(0, 1.0),
        pretty_midi.KeySignature(7, 2.0),
    ])
    assert [c.kind for c in changes] == ['same', 'key_change']


def test_container_aliases_and_mapping_per_event():
    ks = pretty_midi.KeySignature(
        11, 0.0, num_accidentals=-7, mode=0, input_key_name='Cb')
    assert ks.reference.key_number == 11
    assert ks.mapping == ks.to_dict()
    assert ks.mapping['input_num_accidentals'] == -7
    # key_signature_mapping can also resolve a single event to plain data.
    single = key_signature_mapping(ks)
    assert single['key_number'] == 11
    assert single['write_key_name'] == 'B'
    assert pretty_midi.key_signature_reference(ks).key_number == 11
    assert 'Cb major' in pretty_midi.describe_key_signature(ks)


def test_new_feature_does_not_change_legacy_name_conversions():
    # The existing conversion functions keep their exact historical behavior.
    assert pretty_midi.key_number_to_key_name(0) == 'C Major'
    assert pretty_midi.key_number_to_key_name(6) == 'Gb Major'
    assert pretty_midi.key_number_to_key_name(13) == 'C# minor'
    assert pretty_midi.key_name_to_key_number('Cb') == 11
    assert pretty_midi.key_name_to_key_number('A#m') == 22
    assert pretty_midi.mode_accidentals_to_key_number(0, -7) == 11
    assert pretty_midi.mode_accidentals_to_key_number(1, 7) == 22
    assert pretty_midi.key_number_to_mode_accidentals(11) == (0, 5)
    assert pretty_midi.key_number_to_mode_accidentals(22) == (1, -5)
