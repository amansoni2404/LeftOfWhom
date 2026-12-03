import pytest

from leftofwhom.m1_prompting.parsing import UNPARSED, parse_free_text


@pytest.mark.parametrize("text,want", [
    ("left", "left"), ("Left.", "left"), ("**Right**", "right"), ("In front of it", "front"),
    ("behind", "back"), ("Back (behind)", "back"), ("", UNPARSED), ("I cannot tell", UNPARSED),
    ("left or right", UNPARSED), ("leftover", UNPARSED),
])
def test_parse(text, want):
    assert parse_free_text(text) == want
