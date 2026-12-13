"""qualification_terms: used by the level step (parse_level) to read degrees and years."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualification_terms import degree_grounded, minimum_years, year_mentions  # noqa: E402


def test_year_and_degree_evidence_excludes_maxima_and_recognizes_spelling():
    text = "Bachelor's degree and two to four years of experience; up to 5 years in tooling"
    assert minimum_years(text) == [2.0]
    assert [(mention.value, mention.upper_bound) for mention in year_mentions(text)] == [
        (2.0, False), (5.0, True)]
    assert degree_grounded("bachelor", text)
    assert not degree_grounded("master", text)
    assert degree_grounded("master", "MBA or graduate degree")
    assert degree_grounded("phd", "Doctorate in computer science")
    assert degree_grounded("any", "")
    assert minimum_years("v2 years of history; 3 years of experience") == [3.0]
