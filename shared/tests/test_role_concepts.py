import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from role_concepts import CORE, MINOR, STANDARD, concepts_of, importance, role_of  # noqa: E402


def test_concepts_merge_spellings_and_skip_degree_lines():
    assert concepts_of("Experience designing A/B tests") == {"experimentation"}
    assert "experimentation" in concepts_of("Causal inference and uplift modeling")
    assert "statistics" in concepts_of("Strong background in probability and hypothesis testing")
    assert concepts_of("Master's degree in Statistics or Computer Science") == set()


def test_importance_depends_on_the_role():
    git = "Familiarity with Git or another version control system"
    assert importance(git, "DE") == CORE                     # DE postings ask for it 2.5x more than average
    assert importance(git, "DS-product") == MINOR            # a shallow word, not core for product DS
    assert importance("Build Tableau dashboards for leadership", "DE") == MINOR
    assert importance("Experience with Python", "MLE") == STANDARD
    assert importance("Strong proficiency in Excel", None) == CORE     # depth word: core for any role
    assert importance("Trained a deep learning model", None) == STANDARD   # "deep learning" is not a depth word


def test_data_scientist_postings_split_by_content_and_title():
    product = [{"priority": "required", "source_quote": "Design and analyze A/B experiments; statistics"}]
    model = [{"priority": "required", "source_quote": "Build machine learning models and deploy them to production"}]
    assert role_of("DS", "Data Scientist, Product", product) == "DS-product"
    assert role_of("DS", "Data Scientist", model) == "DS-model"
    assert role_of("DS", "Data Scientist", []) == "DS"
    assert role_of("DE", "Data Engineer", model) == "DE"
    assert role_of(None, "Anything", model) is None
