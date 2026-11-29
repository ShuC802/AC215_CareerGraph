"""Frozen parsing settings and the external step-D adapter interface."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys

from .contract import sha256

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "src/jd-parser"), str(ROOT / "shared")]
from candidate_selection import ALIASES, SELECTION_VERSION  # noqa: E402
from classified_parser import INSTRUCTION, VERSION as PARSER_VERSION  # noqa: E402
from models import JDRequirements  # noqa: E402
from llm_client import parse_json  # noqa: E402, F401 - load existing .env convention before freezing settings

PIPELINE_VERSION = "prepared-jd-parsing-v1"


@dataclass(frozen=True)
class ParseConfig:
    model: str
    adapter: str  # module:function; function(ClassifiedJD) -> JDRequirements
    adapter_version: str
    classifier_url: str
    backup_url: str | None = None
    threshold: float = 0.01
    aliases: str = str(ALIASES)
    job_timeout: float = 300
    concurrency: int = 2
    classifier_timeout: float = 30
    llm_timeout: float = 60
    max_attempts: int = 3
    max_failure_rate: float = 0
    max_carry_rate: float = 0

    def validate(self):
        if not self.adapter or not self.adapter_version:
            raise ValueError("Step D is not configured: supply --adapter and --adapter-version")
        if not self.model or not self.adapter_version or not self.classifier_url:
            raise ValueError("Parser model, adapter version and classifier URL are required")
        if not isinstance(self.adapter, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", self.adapter):
            raise ValueError("Configure step D with --adapter module:function before parsing")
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
        files = [ROOT / "src/jd-parser" / name for name in
                 ["classified_parser.py", "candidate_selection.py", "clause_router.py", "jd_parser.py"]]
        files.extend([Path(__file__), Path(__file__).with_name("parse_worker.py")])
        module = importlib.import_module(self.adapter.split(":")[0])
        if not getattr(module, "__file__", None):
            raise ValueError("Adapter must be a versioned Python source module")
        files.append(Path(module.__file__))
        return {"pipeline_version": PIPELINE_VERSION, "parser_version": PARSER_VERSION,
                "selection_version": SELECTION_VERSION, "threshold": self.threshold,
                "aliases_sha256": sha256(Path(self.aliases).read_bytes()),
                "prompt_sha256": sha256(INSTRUCTION), "code_sha256": [sha256(p.read_bytes()) for p in files],
                "adapter": self.adapter, "adapter_version": self.adapter_version,
                "llm": {"model": self.model, "base_url": os.getenv("OPENAI_BASE_URL", ""),
                        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "8192")),
                        "reasoning_effort": os.getenv("LLM_REASONING_EFFORT", ""),
                        "json_mode": os.getenv("LLM_JSON_MODE", "0")}}


def load_adapter(config: ParseConfig):
    module_name, function_name = config.adapter.split(":")
    module = importlib.import_module(module_name)
    if getattr(module, "ADAPTER_VERSION", None) != config.adapter_version:
        raise ValueError("Configured adapter version differs from module ADAPTER_VERSION")
    function = getattr(module, function_name)
    if not callable(function):
        raise TypeError("Adapter entry point must be callable")
    return function


def validate_result(job: dict, value, *, parser_version: str | None = None) -> JDRequirements:
    result = JDRequirements.model_validate(value)
    if (result.job_id, result.snapshot_id) != (job["job_id"], job["snapshot_id"]):
        raise ValueError("Adapter output identity does not match the queue job")
    if parser_version is not None and result.parser_version != parser_version:
        raise ValueError("Adapter output parser_version must be " + parser_version)
    if result.check_quotes(job["description_text"]):
        raise ValueError("Adapter output contains quotes absent from the original JD")
    if any(not row.source_quote.strip() for row in result.requirements):
        raise ValueError("Adapter output has empty source evidence")
    if len({row.id for row in result.requirements}) != len(result.requirements):
        raise ValueError("Adapter output has duplicate requirement IDs")
    for row in result.requirements:
        if any(not skill.raw.strip() or skill.raw not in row.source_quote for skill in row.skills_any_of or []):
            raise ValueError("Adapter output has ungrounded skill names")
        if any(path.min_years is not None and (not math.isfinite(path.min_years) or path.min_years < 0)
               for path in row.qualification_any_of or []):
            raise ValueError("Adapter output has invalid experience years")
    return result


def cache_key(job: dict, identity: dict, model: str) -> str:
    key = sha256(json.dumps([job["job_id"], job["content_hash"], identity, model], sort_keys=True))
    return f"derived/jd_parses/{sha256(job['job_id'])[:16]}/{key}.json"


def config_dict(config: ParseConfig) -> dict:
    return asdict(config)
