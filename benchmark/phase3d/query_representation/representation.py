"""Experimental dense representations and offset-based token retention."""
from collections import defaultdict
from dataclasses import dataclass
import re

from core.reaction.retrieval import redact

LIMIT = 256
MODES = ("Q0", "Q1", "Q2", "Q3")
BLOCK = re.compile(r"(?:^|; )(.*?) \[species=([^;\]]+)((?:; (?:ChEBI|KEGG-compound)=[^\]]+)*)\]")
CANON = re.compile(r"(?:^|; )([^ ]+) \[(reactant|product); stoichiometry=([^;]+); canonical=(.+?)\]"
                   r"(?=; [^ ]+ \[(?:reactant|product);|$)")
ARROW = re.compile(r"\s*(<=>|<->|=>|->|⇌|→)\s*")
COEFF = re.compile(r"^([0-9.eE+-]+)\s+(.+)$")


@dataclass
class Piece:
    text: str
    spans: dict


def join(parts, sep=""):
    text, spans = "", defaultdict(list)
    for i, part in enumerate(parts):
        if i:
            text += sep
        for key, items in part.spans.items():
            spans[key].extend((a + len(text), b + len(text)) for a, b in items)
        text += part.text
    return Piece(text, dict(spans))


def atom(text, *keys):
    return Piece(text, {key: [(0, len(text))] for key in keys if text})


def equivalent(left, right):
    return " ".join(left.casefold().split()) == " ".join(right.casefold().split())


def fields(text):
    eq, sep, names = text.partition("\nParticipants:")
    return eq.removeprefix("Equation:").strip(), names.lstrip(" ") if sep else ""


def equation_parts(eq):
    match = ARROW.search(eq)
    if not match:
        return eq, "", [], []
    return "", match[1], eq[:match.start()].split(" + "), eq[match.end():].split(" + ")


def equation_piece(eq):
    _, direction, left, right = equation_parts(eq)
    spans = {}
    match = ARROW.search(eq)
    if not match:
        return atom(eq, "equation:unparsed")
    spans["direction"] = [match.span(1)]
    for side, role, offset in ((left, "reactant", 0), (right, "product", match.end())):
        seen = defaultdict(int)
        for term in filter(None, side):
            coeff = COEFF.match(term)
            sid = coeff[2] if coeff else term
            seen[term] += 1
            ident = f"{role}:{sid}:{term}:{seen[term]}"
            spans[f"role:{ident}"] = [(offset, offset + len(term))]
            spans.setdefault(f"species:{sid}", []).append((offset + len(term) - len(sid), offset + len(term)))
            if coeff:
                spans[f"stoich:{ident}"] = [(offset, offset + len(coeff[1]))]
            offset += len(term) + 3
    return Piece(eq, spans)


def baseline_spans(query, canonical=None):
    eq, text = fields(query.partition("\nCanonical metabolites: ")[0])
    spans = defaultdict(list)
    if eq:
        offset = query.index(eq)
        for key, points in equation_piece(eq).spans.items():
            spans[key].extend((a + offset, b + offset) for a, b in points)
    if text:
        offset = query.index("\nParticipants:") + len("\nParticipants:")
        offset += len(query[offset:]) - len(query[offset:].lstrip(" "))
        for block in BLOCK.finditer(text):
            name, sid, ids = block.groups()
            for idx, key in ((1, f"name:{sid}"), (2, f"species:{sid}")):
                a, b = block.span(idx)
                spans[key].append((a + offset, b + offset))
            for key, value, a in identifier_values(ids):
                loc = offset + block.start(3) + a
                spans[f"{key}:{sid}:{value}"].append((loc, loc + len(value)))
        if not BLOCK.search(text):
            spans["participants:unparsed"].append((offset, offset + len(text)))
    if canonical:
        start = query.index("\nCanonical metabolites: ") + len("\nCanonical metabolites: ")
        for match in CANON.finditer(query[start:]):
            sid, role, coeff, name = match.groups()
            spans[f"canonical:{sid}"].append((start + match.start(4), start + match.end(4)))
    return Piece(query, dict(spans))


def identifier_values(ids):
    for match in re.finditer(r"; (ChEBI|KEGG-compound)=([^;]+)", ids):
        offset = match.start(2)
        for value in match[2].split(","):
            yield match[1], value, offset
            offset += len(value) + 1


def compact_records(participants, canonical):
    records = []
    for match in BLOCK.finditer(participants):
        name, sid, ids = match.groups()
        part = [atom(name, f"name:{sid}", *([f"species:{sid}"] if name == sid else []))]
        if value := canonical.get(sid):
            part.extend((atom(" ("), atom(value, f"canonical:{sid}"), atom(")")))
        fields = [] if name == sid else [join([atom("species="), atom(sid, f"species:{sid}")])]
        for label in ("ChEBI", "KEGG-compound"):
            items = [atom(val, f"{key}:{sid}:{val}") for key, val, _ in identifier_values(ids) if key == label]
            if items:
                fields.append(join([atom(label + "="), join(items, ",")]))
        if fields:
            part.extend((atom(" ["), join(fields, "; "), atom("]")))
        records.append((sid, join(part)))
    return records


def render(eq, records):
    return join([atom("Equation: "), equation_piece(eq)] +
                ([atom("\nParticipants: "), join([p for _, p in records], "; ")] if records else []))


def sided_order(eq, records):
    _, _, left, right = equation_parts(eq)
    def sid(term):
        coeff = COEFF.match(term)
        return coeff[2] if coeff else term

    lhs, rhs = [{sid(term) for term in side} for side in (left, right)]
    queues = [[record for record in records if record[0] in side]
              for side in (lhs, rhs - lhs)]
    for i in range(max(map(len, queues), default=0)):
        for queue in queues:
            if i < len(queue):
                yield queue[i]
    yield from (record for record in records if record[0] not in lhs | rhs)


def fit_budget(eq, records, count, limit=LIMIT):
    # Keep the complete equation when it fits. Otherwise cycle through both
    # sides and append only complete terms that fit with the arrow present.
    if count(render(eq, []).text) > limit:
        unparsed, direction, left, right = equation_parts(eq)
        chosen = [[], []]
        if direction:
            for i in range(max(len(left), len(right))):
                for side, terms in enumerate((left, right)):
                    if i < len(terms) and terms[i]:
                        chosen[side].append(terms[i])
                        trial = f"{' + '.join(chosen[0])} {direction} {' + '.join(chosen[1])}".strip()
                        if count(render(trial, []).text) > limit:
                            chosen[side].pop()
            eq = f"{' + '.join(chosen[0])} {direction} {' + '.join(chosen[1])}".strip()
        else:
            eq = ""
    selected = []
    for record in sided_order(eq, records):
        trial = [*selected, record]
        if count(render(eq, trial).text) <= limit:
            selected = trial
    return render(eq, selected)


def serialize(q0, q1, count):
    base, _, addition = q1.partition("\nCanonical metabolites: ")
    assert base == q0
    canonical = {match[1]: redact(match[4]) for match in CANON.finditer(addition)}
    eq, participants = fields(q0)
    q0p, q1p = baseline_spans(q0), baseline_spans(q1, canonical)
    if not canonical or not BLOCK.search(participants):
        return (q0p, q1p, q1p, q1p), canonical, False
    records = compact_records(participants, canonical)
    if len(records) != participants.count("[species=") or {sid for sid in canonical} - {sid for sid, _ in records}:
        return (q0p, q1p, q1p, q1p), canonical, False
    q2 = render(eq, records)
    if count(q2.text) <= LIMIT:
        return (q0p, q1p, q2, q2), canonical, False
    return (q0p, q1p, q2, fit_budget(eq, records, count)), canonical, True


def span_status(spans, all_offsets, retained_offsets):
    """Classify a field using content tokens touched by its source spans."""
    expected = {pos for a, b in spans for pos in all_offsets if pos[1] > pos[0] and pos[0] < b and pos[1] > a}
    if not expected or not expected & retained_offsets:
        return "lost"
    return "full" if expected <= retained_offsets else "partial"
