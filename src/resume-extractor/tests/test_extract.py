"""Run: cd src/resume-extractor && pytest -q"""

import copy
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(REPO / "schemas"), str(REPO / "shared")]

from build import LayoutError, build_profile, contains  # noqa: E402
from models import ResumeProfile  # noqa: E402
from preprocess import number_lines, read_text, redact  # noqa: E402

RAW = read_text(HERE / "example_resume.txt")
LINES = number_lines(RAW)
LAYOUT = json.loads((HERE / "example_llm_layout.json").read_text(encoding="utf-8"))


def run(layout):
    return build_profile(layout, LINES, "t", "test")


def find(profile, ev_id):
    return next(e for e in profile["evidence"] if e["id"] == ev_id)


def test_clean_layout_builds_valid_profile():
    profile, rep = run(LAYOUT)
    ResumeProfile.model_validate(profile)
    assert rep.dropped == [] and rep.warnings == []
    assert [e["id"] for e in profile["evidence"]] == ["E1.1", "E1.2", "E2.1", "P1.1", "P1.2"]


def test_all_text_is_verbatim_from_resume():
    profile, _ = run(LAYOUT)
    texts = [e["source_text"] for e in profile["evidence"]] + [e["source_text"] for e in profile["education"]]
    for t in texts:
        assert t in RAW


def test_raw_skill_preserved():
    profile, _ = run(LAYOUT)
    assert {"raw": "sklearn"} in find(profile, "E2.1")["skills"]


def test_skill_not_in_line_is_dropped():
    bad = copy.deepcopy(LAYOUT)
    bad["projects"][0]["bullets"][0]["skills"].append("Docker")    # not written in L14
    bad["experience"][0]["bullets"][0]["skills"].append("Spark")   # only in the skills section, not in L8
    profile, rep = run(bad)
    names = [s["raw"] for s in find(profile, "P1.1")["skills"] + find(profile, "E1.1")["skills"]]
    assert "Docker" not in names and "Spark" not in names
    assert len(rep.dropped) == 2


def test_unstated_employment_type_and_duration_are_dropped():
    bad = copy.deepcopy(LAYOUT)
    bad["experience"][1]["employment_type"] = "full_time"   # L10 says Intern, not full-time
    bad["experience"][1]["stated_duration_years"] = 0.25    # computed, not stated
    profile, rep = run(bad)
    # the wrong claim is dropped, then code reads the true type from the header ("Intern")
    assert profile["experience"][1]["employment_type"] == "internship"
    assert profile["experience"][1]["stated_duration_years"] is None
    assert len(rep.dropped) == 2


def test_invented_title_is_dropped():
    bad = copy.deepcopy(LAYOUT)
    bad["experience"][0]["title"] = "Senior Data Engineer"
    profile, rep = run(bad)
    assert profile["experience"][0]["title"] is None and rep.dropped


@pytest.mark.parametrize("mutate", [
    lambda layout: layout["projects"][0]["bullets"].append({"line": "L99", "skills": []}),   # line does not exist
    lambda layout: layout["projects"][0]["bullets"].append({"line": "L8", "skills": []}),    # line used twice
])
def test_bad_line_refs_raise_for_retry(mutate):
    bad = copy.deepcopy(LAYOUT)
    mutate(bad)
    with pytest.raises(LayoutError):
        run(bad)


def test_unaccounted_line_is_warned():
    bad = copy.deepcopy(LAYOUT)
    bad["projects"][0]["bullets"].pop()   # L15 now belongs nowhere
    _, rep = run(bad)
    assert any("L15" in w for w in rep.warnings)


def test_redaction_keeps_dates():
    out = redact("a@b.com | (555) 123-4567 | linkedin.com/in/x | 2019-2023")
    assert "a@b.com" not in out and "555" not in out and "linkedin" not in out
    assert "2019-2023" in out
    for phone in ["(617) 555-0142", "+1 (212) 555-0199", "555.123.4567"]:
        assert redact(phone) == "[PHONE]"
    for dates in ["2022.06 - 2024.08", "2021.01 - 2022.05", "Sep 2019 - May 2023"]:
        assert redact(dates) == dates


def test_single_letter_skill_needs_whole_word():
    assert contains("Experience with Python or R.", "R")
    assert not contains("Wrote Rust services", "R")


def test_llm_path_retries_after_bad_layout(monkeypatch, tmp_path):
    """Fake the API: first answer cites a line that does not exist, second answer is fine."""
    import extract
    import llm

    bad = copy.deepcopy(LAYOUT)
    bad["projects"][0]["bullets"].append({"line": "L99", "skills": []})
    answers = [bad, LAYOUT]
    calls = []

    def fake_call(messages, model):
        calls.append(messages)
        return answers[len(calls) - 1]

    monkeypatch.setattr(llm, "call_json", fake_call)
    monkeypatch.setenv("OPENAI_MODEL", "fake-model")
    monkeypatch.setattr(sys, "argv", ["extract.py", str(HERE / "example_resume.txt"),
                                      "--out", str(tmp_path)])
    assert extract.main() == 0
    assert len(calls) == 2 and "L99" in calls[1][-1]["content"]
    ResumeProfile.model_validate(json.loads((tmp_path / "resume_profile.json").read_text(encoding="utf-8")))


# ---------- v0.2 behaviour ----------

from build import find_dates, find_duration_years, find_employment_type, is_heading  # noqa: E402
from preprocess import Line  # noqa: E402


def test_left_out_content_line_is_an_error_in_strict_mode():
    bad = copy.deepcopy(LAYOUT)
    bad["projects"][0]["bullets"].pop()   # L15 belongs nowhere
    with pytest.raises(LayoutError) as e:
        build_profile(bad, LINES, "t", "test", strict=True)
    assert any("L15" in msg for msg in e.value.errors)


def test_headings_may_be_left_out():
    lay = copy.deepcopy(LAYOUT)
    lay["ignored_lines"] = [i for i in lay["ignored_lines"] if i["reason"] != "heading"]
    _, rep = build_profile(lay, LINES, "t", "test", strict=True)
    assert rep.warnings == []
    assert is_heading(Line("L1", "Professional Experience", False))
    assert not is_heading(Line("L1", "Contoso Health", False))


def test_wrapped_bullet_and_multiline_header():
    raw = ("Contoso Health\nData Scientist\nJul 2025 – Present\n"
           "- Built a risk model with scikit-learn and calibrated it\n  with isotonic regression in Python.\n")
    lines = number_lines(raw)
    layout = {"experience": [{"header_lines": ["L1", "L2", "L3"], "title": "Data Scientist",
                              "organization": "Contoso Health", "start_date": None, "end_date": None,
                              "bullets": [{"lines": ["L4", "L5"], "skills": ["scikit-learn", "Python"]}]}]}
    profile, rep = build_profile(layout, lines, "t", "test", strict=True)
    ev = profile["evidence"][0]
    assert ev["source_text"].endswith("with isotonic regression in Python.")
    assert {s["raw"] for s in ev["skills"]} == {"scikit-learn", "Python"}
    assert profile["experience"][0]["start_date"] == "Jul 2025"      # filled from the header by code
    assert profile["experience"][0]["end_date"] == "Present"


def test_repair_split_bullets_before_assigning_evidence_ids():
    raw = ("Analytics project\n•Built a data pipeline in Python and\n"
           "  SQL for\n  40 stores\n\uf0b7\ntrained a new model.")
    lines = number_lines(raw)
    bullets = [{"line": "L2", "skills": ["Python"]}, {"lines": ["L3"], "skills": ["SQL", "R"]},
               {"line": "L4"}, {"line": "L5"}]
    layout = {"projects": [{"header_lines": ["L1"], "bullets": bullets}]}
    profile, rep = build_profile(layout, lines, "t", "test", strict=True)
    ResumeProfile.model_validate(profile)
    assert [(e["id"], e["source_text"]) for e in profile["evidence"]] == [
        ("P1.1", "Built a data pipeline in Python and SQL for 40 stores"),
        ("P1.2", "trained a new model."),
    ]
    assert find(profile, "P1.1")["skills"] == [{"raw": "Python"}, {"raw": "SQL"}]
    assert len(rep.dropped) == 1 and "skill 'R'" in rep.dropped[0]
    assert bullets[0]["skills"] == ["Python"]


def test_never_rejoin_across_a_break_a_sentence_or_another_entry():
    raw = "• Built models\n\nreviewed results\n• Wrote docs.\nshared notes\n• Ran tests\non the app"
    lines = number_lines(raw)
    layout = {"experience": [{"bullets": [{"line": line.id} for line in lines[:-1]]},
                             {"bullets": [{"line": lines[-1].id}]}]}
    profile, _ = build_profile(layout, lines, "t", "test", strict=True)
    assert [e["source_text"] for e in profile["evidence"]] == [line.text for line in lines]


def test_pdf_wraps_are_kept_together_even_when_the_model_splits_them(monkeypatch, tmp_path):
    import extract
    import llm
    import pymupdf

    path = tmp_path / "resume.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Tutor\nI Held review sessions through\nthe final project\n"
                         "I Led weekly study groups and guided\nacademic transitions.\nI taught math.")
        pdf.save(path)

    def split_every_line(messages, model):
        assert "L2 [bullet]: Held review sessions through" in messages[-1]["content"]
        return {"experience": [{"header_lines": ["L1"], "bullets": [
            {"line": f"L{i}"} for i in range(2, 7)
        ]}]}

    monkeypatch.setattr(llm, "call_json", split_every_line)
    monkeypatch.setenv("OPENAI_MODEL", "fake-model")
    monkeypatch.setattr(sys, "argv", ["extract.py", str(path), "--out", str(tmp_path)])
    assert extract.main() == 0
    profile = json.loads((tmp_path / "resume_profile.json").read_text(encoding="utf-8"))
    assert [e["source_text"] for e in profile["evidence"]] == [
        "Held review sessions through the final project",
        "Led weekly study groups and guided academic transitions.",
        "I taught math.",
    ]
    assert number_lines("I Held office hours", pdf=True)[0].text == "I Held office hours"
    assert not any(line.is_bullet for line in number_lines("I Held office hours\nI Led meetings"))


@pytest.mark.parametrize("text,want", [
    ("A.B. in Government; Second Major in Economics with a Minor in Statistics", "Government; Economics"),
    ("B.A. in English; Second Major in Economics Aug 2022 - May 2026", "English; Economics"),
    ("B.S. in Business; Double Major International Relations", "Business"),
    ("B.A. in Economics, double majoring in Mathematics and Computer Science", "Economics; Mathematics and Computer Science"),
])
def test_additional_major_stops_at_minor_date_and_line(text, want):
    lines = number_lines(text + "\nRelevant Coursework - Statistics, Machine Learning\n")
    primary = want.split(";")[0]
    layout = {"education": [{"lines": ["L1"], "degree": "bachelor", "field": primary}],
              "ignored_lines": [{"line": "L2", "reason": "coursework"}]}
    assert build_profile(layout, lines, "t", "test", strict=True)[0]["education"][0]["field"] == want


def test_additional_major_is_part_of_the_field():
    lines = number_lines("Bachelor of Science in Physics; Additional Major in Statistics     May 2025\n")
    layout = {"education": [{"lines": ["L1"], "degree": "bachelor", "field": "Physics", "end_date": "May 2025"}]}
    profile, _ = build_profile(layout, lines, "t", "test", strict=True)
    assert profile["education"][0]["field"] == "Physics; Statistics"


@pytest.mark.parametrize("text,expected", [
    ("Data Analyst Intern | Jun 2025 - Aug 2025", ("Jun 2025", "Aug 2025")),
    ("DATA ENGINEER | FOURTH COFFEE | 2022.06 - 2024.08", ("2022.06", "2024.08")),
    ("Data Science Intern, Beta Corp | Summer 2022", ("Summer 2022", None)),
    ("Ph.D. Candidate, Example University, 2021 - present", ("2021", "present")),
    ("Contoso Health", (None, None)),
])
def test_find_dates(text, expected):
    assert find_dates(text) == expected


def test_duration_and_employment_type_from_header():
    assert find_duration_years("Contract, 6 months (2023)") == [0.5]
    assert find_duration_years("Full-time, 1 year (2023-2024)") == [1.0]
    assert find_duration_years("Research Assistant (part-time, 10 hrs/week)") == []
    assert find_employment_type("Graduate Research Assistant, Example Lab") == "research"
    assert find_employment_type("Research Assistant (part-time, 10 hrs/week)") == "part_time"
    assert find_employment_type("Data Science Contractor, Proseware | Contract") == "contract"
    assert find_employment_type("Analyst, International Bank") is None   # 'intern' inside a word
