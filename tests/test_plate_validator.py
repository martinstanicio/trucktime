from trucktime.plate_validator import (
    PlateValidationResult,
    normalize_argentine_plate,
    resolve_plate,
    strip_trailer_prefix,
)


def test_mercosur_and_legacy_plates():
    assert normalize_argentine_plate("aa 123 bb") == "AA123BB"
    assert normalize_argentine_plate("ABC-456") == "ABC456"


def test_strip_101_trailer_prefix_including_ocr_confusions():
    assert normalize_argentine_plate("101 AA123BB") == "AA123BB"
    assert normalize_argentine_plate("1O1AA123BB") == "AA123BB"
    assert normalize_argentine_plate("I01 ABC456") == "ABC456"
    assert normalize_argentine_plate("10I-ABC456") == "ABC456"
    assert strip_trailer_prefix("L01AA123BB") == "AA123BB"
    assert strip_trailer_prefix("1Q1AA123BB") == "AA123BB"
    assert strip_trailer_prefix("1D1-ABC456") == "ABC456"
    assert normalize_argentine_plate("L01AA123BB") == "AA123BB"


def test_strip_trailer_prefix_does_not_strip_invalid_lengths_or_non_101():
    assert strip_trailer_prefix("101 AA123BB") == "AA123BB"
    assert strip_trailer_prefix("101-ABC456") == "ABC456"
    assert strip_trailer_prefix("101ABC") == "101ABC"
    assert strip_trailer_prefix("999 AA123BB") == "999AA123BB"


def test_positional_ocr_confusion_correction():
    assert normalize_argentine_plate("AA1Z3BB") == "AA123BB"
    assert normalize_argentine_plate("A81238B") == "AB123BB"
    assert normalize_argentine_plate("AB0O0CD") == "AB000CD"


def test_invalid_plates_return_none():
    assert normalize_argentine_plate("") is None
    assert normalize_argentine_plate("   ") is None
    assert normalize_argentine_plate("AA12B") is None
    assert normalize_argentine_plate("AA99BB") is None
    assert normalize_argentine_plate("AA1234BB") is None
    assert normalize_argentine_plate("123456") is None


def test_resolve_plate_high_confidence_no_fuzzy():
    res = resolve_plate("AA123BB", 0.92, known_plates=[])
    assert res == PlateValidationResult(
        plate="AA123BB", is_high_confidence=True, used_fuzzy_match=False
    )


def test_resolve_plate_high_confidence_invalid_plate_rejected():
    res = resolve_plate("INVALID", 0.99, known_plates=["AA123BB"])
    assert res == PlateValidationResult(
        plate=None, is_high_confidence=False, used_fuzzy_match=False
    )


def test_resolve_plate_medium_confidence_exact_match():
    res = resolve_plate("AA123BB", 0.70, known_plates=["AA123BB", "XY999ZZ"])
    assert res == PlateValidationResult(
        plate="AA123BB", is_high_confidence=False, used_fuzzy_match=False
    )


def test_resolve_plate_medium_confidence_fuzzy_match():
    res = resolve_plate(
        "AA128BB", 0.70, known_plates=["AA123BB", "XY999ZZ"], max_distance=1
    )
    assert res.plate == "AA123BB"
    assert res.is_high_confidence is False
    assert res.used_fuzzy_match is True


def test_resolve_plate_medium_confidence_ocr_weighted_prefers_confusion_pair():
    res = resolve_plate(
        "AA128BB", 0.70, known_plates=["AA123BB", "AA124BB"], max_distance=1
    )
    assert res.plate == "AA123BB"
    assert res.is_high_confidence is False
    assert res.used_fuzzy_match is True


def test_resolve_plate_medium_confidence_transposition_match():
    res = resolve_plate(
        "AA132BB", 0.70, known_plates=["AA123BB", "XY999ZZ"], max_distance=1
    )
    assert res.plate == "AA123BB"
    assert res.is_high_confidence is False
    assert res.used_fuzzy_match is True


def test_resolve_plate_ambiguous_tie_rejected():
    res = resolve_plate(
        "AB123C0", 0.70, known_plates=["AB123CD", "AB123CE"], max_distance=1
    )
    assert res.plate is None
    assert res.used_fuzzy_match is False


def test_resolve_plate_low_confidence_rejected():
    res = resolve_plate("AA123BB", 0.40, known_plates=["AA123BB"])
    assert res.plate is None


def test_resolve_plate_ignores_different_length_candidates():
    res = resolve_plate(
        "ABC456", 0.70, known_plates=["ABC4560", "XYZ456"], max_distance=1
    )
    assert res.plate is None
    assert res.used_fuzzy_match is False


def test_resolve_plate_deduplicates_known_plates():
    res = resolve_plate(
        "AA128BB", 0.70, known_plates=["AA123BB", "AA123BB"], max_distance=1
    )
    assert res.plate == "AA123BB"
    assert res.used_fuzzy_match is True
