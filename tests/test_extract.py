import pytest

pytest.importorskip("openai")

from pydantic import ValidationError  # noqa: E402

from lubrirag.evaluate import retrieval_metrics  # noqa: E402
from lubrirag.extract import evidence_found, parse_extraction  # noqa: E402


def test_parse_valid_json_wrapped_in_text():
    content = ('Here is the result:\n```json\n{"measurements": [{"additive": "MoDTC", "concentration": "0.5 wt%",'
               ' "property": "friction coefficient", "value": 0.06, "evidence": "MoDTC gave 0.06"}]}\n```')
    [m] = parse_extraction(content)
    assert m.additive == "MoDTC" and m.value == "0.06"


def test_empty_extraction():
    assert parse_extraction('{"measurements": []}') == []


def test_invalid_measurement_is_rejected():
    with pytest.raises(ValidationError):
        parse_extraction('{"measurements": [{"additive": "ZDDP"}]}')


def test_evidence_check():
    source = "With 1 wt% ZDDP the wear scar diameter decreased to 0.42 mm at 100 °C."
    assert evidence_found("With 1 wt% ZDDP the wear scar diameter decreased", source)
    assert not evidence_found("ZDDP reduced friction by 40%", source)


def test_retrieval_metrics():
    m = retrieval_metrics(["a.pdf", "b.pdf", "c.pdf"], [["a.pdf", "x"], ["x", "b.pdf"], ["x", "y"]])
    assert m["hit_at_k"] == pytest.approx(2 / 3)
    assert m["mrr"] == pytest.approx((1 + 0.5) / 3)
