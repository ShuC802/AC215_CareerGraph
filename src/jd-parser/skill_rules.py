"""Handle complete, explicit skill lists; return None for everything else."""

import re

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
        if not re.search(r"\s+(?:and|or)\s+", quote, re.I):
            if len(quote.split()) > 4 or any(mark in quote for mark in (",", ";", ".", ":")):
                return None
            groups = [[quote]]
        else:
            # Shortcut for simple explicitly headed lists; richer clauses go to the LLM.
            pieces = re.split(r"\s+(and|or)\s+", quote, flags=re.I)
            names = pieces[::2]
            operators = {operator.lower() for operator in pieces[1::2]}
            if len(operators) != 1 or not all(
                name.strip() and len(name.split()) <= 4 and not any(mark in name for mark in (",", ";", ".", ":"))
                for name in names
            ):
                return None
            # Shared quote checks cannot disambiguate overlapping/repeated names yet.
            if any(quote.count(name) != 1 for name in names):
                return None
            groups = [[name] for name in names] if operators == {"and"} else [names]
        for names in groups:
            requirements.append(Requirement(
                id=f"R{len(requirements) + 1}", priority=priority, kind="skill",
                section=section, source_quote=quote,
                skills_any_of=[{"raw": name} for name in names],
                qualification_any_of=None, parsed_by="rule", status="resolved",
            ))
    return requirements or None
