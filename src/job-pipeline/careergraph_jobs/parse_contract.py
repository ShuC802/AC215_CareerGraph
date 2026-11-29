"""Frozen standalone parsing settings and the three-array output contract."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import sys

from .contract import sha256

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "src/jd-parser"), str(ROOT / "shared")]
from candidate_selection import ALIASES, SELECTION_VERSION  # noqa: E402
from classified_parser import ClassifiedJD, INSTRUCTION, VERSION as PARSER_VERSION  # noqa: E402
from qualification_terms import TERMS_VERSION  # noqa: E402
from llm_client import parse_json  # noqa: E402, F401 - load existing .env convention before freezing settings

# Bump PIPELINE_VERSION (or the imported parser/selection/terms versions) whenever a
# change alters parse output. Code edits that do not change output must not
# invalidate every cached parse, so source files are deliberately not hashed.
PIPELINE_VERSION = "prepared-jd-parsing-v3"


@dataclass(frozen=True)
class ParseConfig:
    model: str
    classifier_url: str
    backup_url: str | None = None
    threshold: float = 0.01
    aliases: str = str(ALIASES)
    job_timeout: float = 300
    concurrency: int = 2
    classifier_timeout: float = 30
    llm_timeout: float = 60
    max_attempts: int = 3
    # A failed job has no usable result; a carried-forward job reuses a validated
    # parse of the identical JD, so it is tolerated more. Calibrate on real runs.
    max_failure_rate: float = 0.05
    max_carry_rate: float = 0.2

    def validate(self):
        if not self.model or not self.classifier_url:
            raise ValueError("Parser model and classifier URL are required")
        for value in [self.threshold, self.max_failure_rate, self.max_carry_rate]:
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Threshold and quality rates must be in [0, 1]")
        for value in [self.job_timeout, self.classifier_timeout, self.llm_timeout]:
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Timeouts must be positive and finite")
        if type(self.concurrency) is not int or not 1 <= self.concurrency <= 16:
            raise ValueError("Concurrency must be between 1 and 16")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be between 1 and 5")

    def identity(self) -> dict:
        """Only settings affecting parse semantics belong in the result cache key."""
        return {"pipeline_version": PIPELINE_VERSION, "parser_version": PARSER_VERSION,
                "selection_version": SELECTION_VERSION, "terms_version": TERMS_VERSION,
                "threshold": self.threshold,
                "aliases_sha256": sha256(Path(self.aliases).read_bytes()),
                "prompt_sha256": sha256(INSTRUCTION),
                "llm": {"model": self.model, "base_url": os.getenv("OPENAI_BASE_URL", ""),
                        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
                        "reasoning_effort": os.getenv("LLM_REASONING_EFFORT", ""),
                        "json_mode": os.getenv("LLM_JSON_MODE", "0")}}


def validate_result(job: dict, value) -> ClassifiedJD:
    result = ClassifiedJD.model_validate(value)
    if (result.job_id, result.snapshot_id) != (job["job_id"], job["snapshot_id"]):
        raise ValueError("Parsed output identity does not match the queue job")
    if result.source_sha256 != sha256(job["description_text"]):
        raise ValueError("Parsed output source hash differs from the original JD")
    rows = result.candidate_requirements + result.job_conditions + result.technical_context
    if any(not row.source_quote.strip() or row.source_quote not in job["description_text"] for row in rows):
        raise ValueError("Parsed output contains quotes absent from the original JD")
    for group, category in [(result.candidate_requirements, "candidate_requirement"),
                            (result.job_conditions, "job_condition"), (result.technical_context, "technical_context")]:
        if len({row.id for row in group}) != len(group):
            raise ValueError("Parsed output has duplicate record IDs within an array")
        if any(row.category != category for row in group):
            raise ValueError("Parsed record is in the wrong output array")
    for row in rows:
        if any(not name.strip() or name not in row.source_quote for group in row.skill_groups or [] for name in group):
            raise ValueError("Parsed output has ungrounded skill names")
        if any(path.min_years is not None and (not math.isfinite(path.min_years) or path.min_years < 0)
               for path in row.qualification_any_of or []):
            raise ValueError("Parsed output has invalid experience years")
    return result


def cache_key(job: dict, identity: dict, model: str) -> str:
    key = sha256(json.dumps([job["job_id"], job["content_hash"], identity, model], sort_keys=True))
    return f"derived/jd_parses/v2/{sha256(job['job_id'])[:16]}/{key}.json"


def config_dict(config: ParseConfig) -> dict:
    return asdict(config)
