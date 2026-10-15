"""Handle complete, explicit skill lists; return None for everything else."""

import re

from aliases import is_known_skill, normalize_skill
from models import Requirement


def parse_skill_list(description: str) -> list[Requirement] | None:
    headers = {"Required skills:": "required", "Preferred skills:": "preferred"}
    requirements = []
    section = priority = None
    for line in description.splitlines():
        line = line.strip()
        if not line:
            continue
        if line in headers:
            section, priority = line[:-1], headers[line]
            continue
        if section is None or not line.startswith("- "):
            return None
        quote = line[2:].strip()
        if is_known_skill(quote):
            groups = [[quote]]
        else:
            # shortcut: one operator type and whole known names; no mixed grammar.
            pieces = re.split(r"\s+(and|or)\s+", quote, flags=re.I)
            names = pieces[::2]
            operators = {operator.lower() for operator in pieces[1::2]}
            if len(operators) != 1 or not all(is_known_skill(name) for name in names):
                return None
            # Shared quote checks cannot disambiguate overlapping/repeated names yet.
            if any(quote.count(name) != 1 for name in names):
                return None
            groups = [[name] for name in names] if operators == {"and"} else [names]
        for names in groups:
            requirements.append(Requirement(
                id=f"R{len(requirements) + 1}", priority=priority, kind="skill",
                section=section, source_quote=quote,
                skills_any_of=[normalize_skill(name) for name in names],
                qualification_any_of=None, parsed_by="rule", status="resolved",
            ))
    return requirements or None
