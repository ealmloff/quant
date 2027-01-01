"""Open-Vocabulary Structured JSON Extraction Dataset & 7-Metric Held-Out Benchmark.

Trains and rigorously evaluates a compact W2A4 Monarch (+ optional JS <|eval|>) model
on extracting typed JSON objects from messy real-world text (emails, invoices, support
tickets, calendar invites, shipping notices, bookings, and arbitrary freeform prose).

Strict held-out metrics:
  1. JSONValid%         - Output parses cleanly as a JSON object via json.loads
  2. SchemaExact%       - Exact key-set equality with the requested schema
  3. TypeAcc%           - Every value matches its requested JSON type (string/number/boolean/array/null)
  4. FieldF1            - Micro-F1 of exact (key, value) matches across all fields
  5. NullAcc%           - Exact `null` abstention accuracy for fields absent from the text
  6. ExactRecord%       - 100% exact deep-equal JSON object match (valid + schema + types + all values)
  7. UnseenSchemaExact% - ExactRecord% strictly on schemas whose field names were NEVER seen in training
"""

import json
import random
import re
from typing import Any, Callable

import torch

from train_js_eval_demo import SP

_ALPHA_LO = "abcdefghijklmnopqrstuvwxyz"
_ALPHA_UP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_DIGITS = "0123456789"

# Strictly disjoint train vs eval entity pools (zero overlap!)
TRAIN_FIRST = [
    "Alice", "Bob", "Carlos", "Diana", "Ethan", "Fiona", "George", "Hannah",
    "Ivan", "Julia", "Kevin", "Laura", "Marcus", "Nadia", "Oscar", "Priya",
    "Quinn", "Rachel", "Sam", "Tara", "Victor", "Wendy", "Xavier", "Yuki",
    "Zane", "Liam", "Maya", "Noah", "Chloe", "Owen", "Grace", "Leo",
]
TRAIN_LAST = [
    "Smith", "Patel", "Kim", "Garcia", "Chen", "Miller", "Davis", "Wilson",
    "Moore", "Taylor", "Anderson", "Thomas", "Jackson", "White", "Harris", "Martin",
    "Clark", "Lewis", "Walker", "Hall", "Young", "King", "Wright", "Lopez",
]
EVAL_FIRST = [
    "Elena", "Devon", "Soren", "Meera", "Caleb", "Tessa", "Kiran", "Nora",
    "Milo", "Anya", "Rohan", "Clara", "Felix", "Iris", "Hugo", "Sonia",
]
EVAL_LAST = [
    "Brooks", "Vargas", "Sato", "Kowalski", "Nguyen", "Bennett", "Foster", "Reed",
    "Morgan", "Hayes", "Price", "Cooper", "Ward", "Griffin", "Diaz", "Stone",
]

TRAIN_COMPANIES = [
    "Acme Corp", "Northstar", "BluePeak", "DataFlow", "CloudNine", "Redwood",
    "PulseLabs", "Vortex AI", "BrightPath", "CoreStack", "Metricly", "FastGrid",
    "SignalOps", "Skyline", "Vertex", "Quantum", "Harbor", "Summit",
]
EVAL_COMPANIES = [
    "Helios Tech", "Cobalt Systems", "Driftwood", "Kestrel AI", "Meridian",
    "Obsidian Ops", "Solstice", "Pinnacle", "Aether Labs", "Cinder",
]

TRAIN_CITIES = [
    "Austin", "Seattle", "Denver", "Boston", "Chicago", "Miami", "Portland",
    "Atlanta", "Dallas", "Phoenix", "Detroit", "Newark", "Tampa", "Reno",
]
EVAL_CITIES = [
    "Boulder", "Madison", "Savannah", "Tacoma", "Omaha", "Raleigh", "Spokane", "Duluth",
]

TRAIN_ROLES = [
    "Engineer", "PM", "Designer", "CTO", "Analyst", "Lead", "Founder", "Director",
]
EVAL_ROLES = [
    "Architect", "Staff Eng", "VP Sales", "Researcher", "Counsel", "Manager",
]

TRAIN_COMPONENTS = [
    "auth", "billing", "search", "cache", "api", "ui", "sync", "worker", "db", "cli",
]
EVAL_COMPONENTS = [
    "webhooks", "oauth", "indexer", "scheduler", "gateway", "exporter", "parser",
]

TRAIN_CARRIERS = ["UPS", "FedEx", "DHL", "USPS", "OnTrac"]
EVAL_CARRIERS = ["Purolator", "LaserShip", "Aramex", "GLS"]

# Strictly held-out schema key names NEVER generated in training!
UNSEEN_KEY_MAP = {
    "name": "full_name",
    "email": "contact_mail",
    "company": "org_name",
    "role": "job_title",
    "phone": "tel_num",
    "ticket_id": "issue_code",
    "priority": "sev_level",
    "component": "subsystem",
    "urgent": "is_critical",
    "order_id": "shipment_ref",
    "carrier": "courier",
    "tracking": "parcel_no",
    "delivered": "arrived",
    "destination": "ship_city",
    "total": "amount_due",
    "qty": "unit_count",
    "title": "event_name",
    "date": "event_day",
    "online": "is_remote",
    "guest": "traveler",
    "nights": "stay_days",
    "paid": "settled",
}
_UNSEEN_KEY_SET = set(UNSEEN_KEY_MAP.values())
_EVAL_EVENT_TITLES = ["Board Sync", "Infra Audit", "Beta Kickoff", "Release Check", "Security Sync"]


def _load_open_vocab_pools() -> tuple[list[str], list[str]]:
    """Build large real-English training word pools from tokenizer_21m.json,
    strictly disjoint from all held-out eval entities and unseen schema keys."""
    from pathlib import Path
    tok_path = Path("/home/ubuntu/repos/quant/web/fusor-monarch/tokenizer_21m.json")
    forbidden: set[str] = set()
    for grp in (
        EVAL_FIRST, EVAL_LAST, EVAL_COMPANIES, EVAL_CITIES,
        EVAL_ROLES, EVAL_COMPONENTS, EVAL_CARRIERS, _EVAL_EVENT_TITLES,
        list(_UNSEEN_KEY_SET),
    ):
        for item in grp:
            forbidden.add(item.lower())
            for part in re.split(r"[^a-zA-Z0-9]+", item.lower()):
                if part:
                    forbidden.add(part)
    # Also forbid JSON/schema keywords from random keys/values
    forbidden.update({"null", "true", "false", "string", "number", "boolean", "json", "extract", "from"})

    raw = json.loads(tok_path.read_text())["model"]["vocab"]
    lo = sorted({
        k[1:] for k in raw
        if re.fullmatch(r"Ġ[a-z]{3,10}", k) and k[1:] not in forbidden
    })
    hi = sorted({
        k[1:] for k in raw
        if re.fullmatch(r"Ġ[A-Z][a-z]{2,10}", k) and k[1:].lower() not in forbidden
    })
    return lo, hi


_VOCAB_LO, _VOCAB_HI = _load_open_vocab_pools()


def _rand_word(rng: random.Random, lo: int = 4, hi: int = 7, cap: bool = False) -> str:
    cons = "bcdfghjklmnpqrstvwxz"
    vows = "aeiou"
    n = rng.randint(lo, hi)
    w = "".join(rng.choice(cons if i % 2 == 0 else vows) for i in range(n))
    return w.capitalize() if cap else w


def _pick_eng_cap(rng: random.Random) -> str:
    if rng.random() < 0.50:
        return rng.choice(_VOCAB_HI)
    return rng.choice(_VOCAB_LO).capitalize()


def _pick_person(rng: random.Random, split: str) -> str:
    if split == "eval":
        return f"{rng.choice(EVAL_FIRST)} {rng.choice(EVAL_LAST)}"
    r = rng.random()
    if r < 0.70:
        return f"{_pick_eng_cap(rng)} {_pick_eng_cap(rng)}"
    if r < 0.85:
        return f"{_rand_word(rng, 4, 6, cap=True)} {_rand_word(rng, 4, 7, cap=True)}"
    return f"{rng.choice(TRAIN_FIRST)} {rng.choice(TRAIN_LAST)}"


def _pick_company(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(EVAL_COMPANIES)
    r = rng.random()
    if r < 0.70:
        w1 = _pick_eng_cap(rng)
        if rng.random() < 0.55:
            return f"{w1} {rng.choice(['Inc', 'Labs', 'IO', 'Co', 'Tech', 'Systems', 'Ops', 'AI', 'Group'])}"
        return w1
    if r < 0.85:
        return f"{_rand_word(rng, 4, 7, cap=True)} {rng.choice(['Inc', 'Labs', 'IO', 'Co', 'Tech'])}"
    return rng.choice(TRAIN_COMPANIES)


def _pick_city(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(EVAL_CITIES)
    r = rng.random()
    if r < 0.75:
        return _pick_eng_cap(rng)
    if r < 0.90:
        return _rand_word(rng, 5, 8, cap=True)
    return rng.choice(TRAIN_CITIES)


def _rand_code(rng: random.Random, prefix: str | None = None) -> str:
    pre = prefix or "".join(rng.choice(_ALPHA_UP) for _ in range(rng.randint(2, 3)))
    num = "".join(rng.choice(_DIGITS) for _ in range(rng.randint(3, 5)))
    return f"{pre}-{num}"


def _rand_date(rng: random.Random) -> str:
    y = rng.choice([2026, 2027])
    m = rng.randint(1, 12)
    d = rng.randint(1, 28)
    return f"{y}-{m:02d}-{d:02d}"


def _rand_email(rng: random.Random, name: str, company: str) -> str:
    user = name.lower().split()[0]
    if rng.random() < 0.4:
        user += str(rng.randint(1, 99))
    dom = re.sub(r"[^a-z]", "", company.lower().split()[0]) or "mail"
    tld = rng.choice(["com", "io", "ai", "dev", "co"])
    return f"{user}@{dom}.{tld}"


def _rand_phone(rng: random.Random) -> str:
    return f"{rng.randint(200, 999)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"


def _rand_train_key(rng: random.Random, used: set[str]) -> str:
    for _ in range(25):
        r = rng.random()
        if r < 0.45:
            cand = rng.choice(_VOCAB_LO)
        elif r < 0.90:
            cand = f"{rng.choice(_VOCAB_LO)}_{rng.choice(_VOCAB_LO)}"
        else:
            cand = f"{_rand_word(rng, 3, 5)}_{_rand_word(rng, 2, 4)}"
        if cand not in _UNSEEN_KEY_SET and cand not in used:
            return cand
    return f"fld_{rng.randint(10, 99)}"


def _pick_role(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(EVAL_ROLES)
    r = rng.random()
    if r < 0.50:
        return _pick_eng_cap(rng)
    if r < 0.78:
        return f"{_pick_eng_cap(rng)} {_pick_eng_cap(rng)}"
    if r < 0.90:
        return _rand_word(rng, 4, 8, cap=True)
    return rng.choice(TRAIN_ROLES)


def _pick_component(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(EVAL_COMPONENTS)
    r = rng.random()
    if r < 0.75:
        return rng.choice(_VOCAB_LO)
    if r < 0.90:
        return _rand_word(rng, 4, 8, cap=False)
    return rng.choice(TRAIN_COMPONENTS)


def _pick_carrier(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(EVAL_CARRIERS)
    r = rng.random()
    if r < 0.45:
        return _pick_eng_cap(rng)
    if r < 0.75:
        return f"{_pick_eng_cap(rng)}{_pick_eng_cap(rng)}"
    if r < 0.90:
        return _rand_word(rng, 4, 8, cap=True)
    return rng.choice(TRAIN_CARRIERS)


def _pick_event_title(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(_EVAL_EVENT_TITLES)
    r = rng.random()
    if r < 0.75:
        return f"{_pick_eng_cap(rng)} {_pick_eng_cap(rng)}"
    if r < 0.90:
        return f"{_rand_word(rng, 4, 6, cap=True)} {_rand_word(rng, 4, 6, cap=True)}"
    return rng.choice([
        "Q2 Review", "Design Sync", "Sprint Demo", "Launch Prep", "Ops Standup",
        "Client Call", "Budget Sync", "Roadmap Chat", "Retro", "Hiring Panel",
    ])


def _map_key(rng: random.Random, base_key: str, split: str, unseen_schema: bool, used: set[str]) -> str:
    if unseen_schema:
        k = UNSEEN_KEY_MAP.get(base_key, f"x_{base_key}")
        if k not in used:
            return k
    if split == "train" and rng.random() < 0.92:
        return _rand_train_key(rng, used)
    if base_key not in used:
        return base_key
    return _rand_train_key(rng, used)


def _format_schema(schema: dict[str, str]) -> str:
    return "{" + ", ".join(f"{k}: {t}" for k, t in schema.items()) + "}"


def make_json_episode(
    rng: random.Random,
    split: str = "train",
    force_unseen_schema: bool = False,
) -> dict:
    """Generate a structured JSON extraction episode with strict ground-truth metadata."""
    unseen_schema = force_unseen_schema or (split == "eval" and rng.random() < 0.50)
    domain = rng.choice([
        "contact", "ticket", "shipping", "invoice_eval", "calendar", "booking", "freeform_kv",
    ])
    used_keys: set[str] = set()

    def mk(base: str) -> str:
        k = _map_key(rng, base, split, unseen_schema, used_keys)
        used_keys.add(k)
        return k

    eval_expr = None
    eval_res = None

    if domain == "contact":
        person = _pick_person(rng, split)
        comp = _pick_company(rng, split)
        role = _pick_role(rng, split)
        email = _rand_email(rng, person, comp)
        has_phone = rng.random() < 0.55
        phone = _rand_phone(rng) if has_phone else None

        k_name, k_email, k_comp, k_role, k_phone = mk("name"), mk("email"), mk("company"), mk("role"), mk("phone")
        schema = {k_name: "string", k_email: "string", k_comp: "string", k_role: "string", k_phone: "string|null"}
        gold = {k_name: person, k_email: email, k_comp: comp, k_role: role, k_phone: phone}
        phone_bit = f" Call me at {phone}." if has_phone else ""
        text = rng.choice([
            f"Hi, I'm {person}, {role} at {comp}. Reach me at {email}.{phone_bit}",
            f"New lead: {person} ({role}, {comp}) - {email}.{phone_bit}",
            f"From: {person} <{email}> | {comp} ({role}).{phone_bit} Let's connect soon.",
        ])

    elif domain == "ticket":
        tid = _rand_code(rng, rng.choice(["BUG", "TKT", "INC", "SUP"]))
        prio = rng.choice(["low", "medium", "high", "critical"])
        comp = _pick_component(rng, split)
        urgent = prio in ("high", "critical")
        reporter = _pick_person(rng, split)
        has_rep = rng.random() < 0.65

        k_id, k_pr, k_cp, k_ur, k_rp = mk("ticket_id"), mk("priority"), mk("component"), mk("urgent"), mk("name")
        schema = {k_id: "string", k_pr: "string", k_cp: "string", k_ur: "boolean", k_rp: "string|null"}
        gold = {k_id: tid, k_pr: prio, k_cp: comp, k_ur: urgent, k_rp: reporter if has_rep else None}
        urg_txt = "URGENT" if urgent else "non-urgent"
        rep_txt = f" Reported by {reporter}." if has_rep else ""
        text = rng.choice([
            f"[{tid}] {prio} priority issue in {comp} ({urg_txt}).{rep_txt}",
            f"Ticket {tid}: {comp} failing, severity {prio}, {urg_txt}.{rep_txt}",
        ])

    elif domain == "shipping":
        oid = _rand_code(rng, rng.choice(["ORD", "SHP", "PKG"]))
        carrier = _pick_carrier(rng, split)
        trk = _rand_code(rng, "TRK")
        city = _pick_city(rng, split)
        delivered = rng.random() < 0.5
        has_trk = rng.random() < 0.7

        k_oid, k_car, k_trk, k_del, k_dst = mk("order_id"), mk("carrier"), mk("tracking"), mk("delivered"), mk("destination")
        schema = {k_oid: "string", k_car: "string", k_trk: "string|null", k_del: "boolean", k_dst: "string"}
        gold = {k_oid: oid, k_car: carrier, k_trk: trk if has_trk else None, k_del: delivered, k_dst: city}
        st_txt = "was delivered to" if delivered else "is in transit to"
        trk_txt = f" Tracking: {trk}." if has_trk else ""
        text = f"Order {oid} via {carrier} {st_txt} {city}.{trk_txt}"

    elif domain == "invoice_eval":
        # Dynamic <|eval|>: compute exact total from qty * unit_price + fee!
        oid = _rand_code(rng, "INV")
        comp = _pick_company(rng, split)
        while True:
            qty = rng.randint(2, 12)
            unit = rng.randint(5, 45)
            fee = rng.choice([0, 5, 8, 12, 15, 20])
            h = (qty * 37 + unit * 13 + fee) % 7
            if (split == "eval") == (h == 0):
                break
        total = qty * unit + fee
        eval_expr = f"{qty}*{unit}+{fee}" if fee > 0 else f"{qty}*{unit}"
        eval_res = str(total)
        paid = rng.random() < 0.5

        k_id, k_cp, k_q, k_tot, k_pd = mk("order_id"), mk("company"), mk("qty"), mk("total"), mk("paid")
        schema = {k_id: "string", k_cp: "string", k_q: "number", k_tot: "number", k_pd: "boolean"}
        gold = {k_id: oid, k_cp: comp, k_q: qty, k_tot: total, k_pd: paid}
        fee_txt = f" plus ${fee} shipping" if fee > 0 else ""
        pd_txt = "Status: paid." if paid else "Status: unpaid."
        text = f"Invoice {oid} for {comp}: {qty} units at ${unit} each{fee_txt}. {pd_txt}"

    elif domain == "calendar":
        ev_title = _pick_event_title(rng, split)
        dt = _rand_date(rng)
        online = rng.random() < 0.55
        loc = rng.choice(["Zoom", "Meet"]) if online else f"Room {rng.randint(101, 405)}"
        has_loc = rng.random() < 0.75
        p1, p2 = _pick_person(rng, split).split()[0], _pick_person(rng, split).split()[0]

        k_t, k_d, k_o, k_l = mk("title"), mk("date"), mk("online"), mk("destination")
        schema = {k_t: "string", k_d: "string", k_o: "boolean", k_l: "string|null"}
        gold = {k_t: ev_title, k_d: dt, k_o: online, k_l: loc if has_loc else None}
        mode_txt = "online" if online else "in-person"
        loc_txt = f" at {loc}" if has_loc else ""
        text = f"Invite: {ev_title} on {dt} ({mode_txt}{loc_txt}) with {p1} and {p2}."

    elif domain == "booking":
        ref = _rand_code(rng, "BK")
        guest = _pick_person(rng, split)
        city = _pick_city(rng, split)
        nights = rng.randint(1, 9)
        price = nights * rng.randint(60, 180)
        paid = rng.random() < 0.6

        k_r, k_g, k_c, k_n, k_p = mk("order_id"), mk("guest"), mk("destination"), mk("nights"), mk("paid")
        schema = {k_r: "string", k_g: "string", k_c: "string", k_n: "number", k_p: "boolean"}
        gold = {k_r: ref, k_g: guest, k_c: city, k_n: nights, k_p: paid}
        pd_txt = "prepaid" if paid else "pay at desk"
        text = f"Booking {ref} confirmed for {guest} in {city} for {nights} nights (${price}, {pd_txt})."

    else:
        # Generic arbitrary-schema extraction from prose with distractors!
        n_f = rng.choice([3, 4])
        schema = {}
        gold = {}
        clauses = []
        pool_keys = (
            [f"u_{_rand_word(rng, 3, 5)}" for _ in range(n_f)]
            if unseen_schema
            else [_rand_train_key(rng, used_keys) for _ in range(n_f)]
        )
        for k in pool_keys:
            if k in used_keys:
                continue
            used_keys.add(k)
            ftype = rng.choice(["string", "number", "boolean", "string|null"])
            schema[k] = ftype
            if ftype == "number":
                v = rng.randint(1, 999)
                gold[k] = v
                clauses.append(f"{k} is {v}")
            elif ftype == "boolean":
                v = rng.random() < 0.5
                gold[k] = v
                clauses.append(f"{k} is {'true' if v else 'false'}")
            elif ftype == "string|null" and rng.random() < 0.5:
                gold[k] = None
            else:
                v = _rand_code(rng) if rng.random() < 0.4 else _rand_word(rng, 4, 8, cap=rng.random() < 0.5)
                gold[k] = v
                clauses.append(f"{k} is {v}")
        rng.shuffle(clauses)
        distractor = f"Note: ignored ref {_rand_code(rng, 'TMP')}. " if rng.random() < 0.5 else ""
        text = distractor + "Record summary: " + ", ".join(clauses) + "."

    prompt = f"Extract JSON {_format_schema(schema)} from: {text}"
    json_str = json.dumps(gold, separators=(",", ":"))
    meta = {
        "domain": domain,
        "schema": schema,
        "gold": gold,
        "needs_eval": eval_expr is not None,
        "expected_eval": eval_res,
        "unseen_schema": unseen_schema,
    }
    return {
        "prompt": prompt,
        "eval_expr": eval_expr,
        "eval_res": eval_res,
        "json_str": json_str,
        "meta": meta,
    }


def encode_json_episode(tok, ep: dict) -> tuple[list[int], list[int]]:
    """Encode episode into (token_ids, loss_mask) with prefix & <|result|> masked to 0."""
    p_ids = tok.encode(ep["prompt"]).ids
    ids = list(p_ids)
    mask = [0] * len(p_ids)
    if ep["eval_expr"] is not None:
        e_ids = [SP["<|eval|>"]] + tok.encode(ep["eval_expr"]).ids + [SP["<|end_eval|>"]]
        r_ids = [SP["<|result|>"]] + tok.encode(ep["eval_res"]).ids + [SP["<|end_result|>"]]
        ids.extend(e_ids)
        mask.extend([1] * len(e_ids))
        ids.extend(r_ids)
        mask.extend([0] * len(r_ids))
    j_ids = [SP["<|ans|>"]] + tok.encode(ep["json_str"]).ids + [SP["<|eos|>"]]
    ids.extend(j_ids)
    mask.extend([1] * len(j_ids))
    return ids[-256:], mask[-256:]


def _check_type(val: Any, spec: str) -> bool:
    parts = spec.split("|")
    if val is None:
        return "null" in parts
    for p in parts:
        if p == "boolean" and isinstance(val, bool):
            return True
        if p == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
            return True
        if p == "string" and isinstance(val, str):
            return True
        if p == "string[]" and isinstance(val, list) and all(isinstance(x, str) for x in val):
            return True
    return False


def _reject_nonstandard_json_const(c: str):
    raise ValueError(f"Non-standard JSON constant: {c}")


def _values_equal(a: Any, b: Any) -> bool:
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return a == b


def score_json_output(raw: str, meta: dict, eval_ok: bool | None = None, eval_out: str | None = None) -> dict:
    """Strictly score generated JSON against all 7 benchmark criteria."""
    schema = meta["schema"]
    gold = meta["gold"]
    ev_ok = None
    if meta["needs_eval"]:
        ev_ok = bool(eval_ok) and (eval_out is None or eval_out.strip() == str(meta["expected_eval"]))

    try:
        obj = json.loads(raw, parse_constant=_reject_nonstandard_json_const)
        json_valid = isinstance(obj, dict)
    except Exception:
        obj = None
        json_valid = False

    if not json_valid:
        n_null = sum(1 for v in gold.values() if v is None)
        return {
            "json_valid": False,
            "schema_exact": False,
            "type_ok": False,
            "tp": 0,
            "pred_n": 0,
            "gold_n": len(gold),
            "null_ok": 0,
            "null_n": n_null,
            "eval_ok": ev_ok,
            "exact_record": False,
        }

    schema_exact = set(obj.keys()) == set(schema.keys())
    type_ok = schema_exact and all(_check_type(obj[k], t) for k, t in schema.items())

    tp = 0
    null_ok = 0
    null_n = 0
    for k, gv in gold.items():
        if gv is None:
            null_n += 1
            if k in obj and obj[k] is None:
                null_ok += 1
        if k in obj and _values_equal(obj[k], gv):
            tp += 1

    exact_record = (
        json_valid
        and schema_exact
        and type_ok
        and (tp == len(gold))
    )
    return {
        "json_valid": json_valid,
        "schema_exact": schema_exact,
        "type_ok": type_ok,
        "tp": tp,
        "pred_n": len(obj),
        "gold_n": len(gold),
        "null_ok": null_ok,
        "null_n": null_n,
        "eval_ok": ev_ok,
        "exact_record": exact_record,
    }


def _extract_complete_json_value(buf: str, ftype: str) -> tuple[bool, str | None]:
    """Check if `buf` begins with a complete JSON value matching `ftype`.
    Returns (done, canonical_json_value_str)."""
    s = buf.lstrip()
    if not s:
        return False, None
    parts = [p.strip() for p in ftype.split("|")]
    nullable = "null" in parts
    non_null = [p for p in parts if p != "null"]
    base = non_null[0] if non_null else "null"

    if nullable and s.startswith("null"):
        return True, "null"

    if base == "boolean":
        if s.startswith("true"):
            return True, "true"
        if s.startswith("false"):
            return True, "false"
        return False, None

    if base == "number":
        m = re.match(r"^(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)(.*)", s, re.DOTALL)
        if m and m.group(2):
            # Boundary char arrived after the full number (not continuing digits/decimal/exponent)
            if not re.match(r"^[\d.eE+-]", m.group(2)):
                return True, m.group(1)
        return False, None

    if base == "string":
        if s.startswith('"'):
            i = 1
            while i < len(s):
                if s[i] == "\\" and i + 1 < len(s):
                    i += 2
                    continue
                if s[i] == '"':
                    cand = s[: i + 1]
                    try:
                        json.loads(cand)
                        return True, cand
                    except Exception:
                        return False, None
                i += 1
        return False, None

    if base == "string[]":
        if s.startswith("["):
            in_str = False
            i = 0
            while i < len(s):
                ch = s[i]
                if in_str:
                    if ch == "\\" and i + 1 < len(s):
                        i += 2
                        continue
                    if ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "]":
                        cand = s[: i + 1]
                        try:
                            arr = json.loads(cand)
                            if isinstance(arr, list) and all(isinstance(x, str) for x in arr):
                                return True, cand
                        except Exception:
                            return False, None
                i += 1
        return False, None

    return False, None


@torch.no_grad()
def _generate_schema_guided_one(
    model,
    tok,
    ep: dict,
    run_js: Callable[[str], tuple[bool, str, float]],
    device,
    max_pre_tokens: int = 40,
    max_val_tokens: int = 20,
) -> tuple[str, bool | None, str, str]:
    """Schema-guided JSON decoding: lets the model freely emit `<|eval|>...<|end_eval|>`
    before `<|ans|>`, then deterministically forces each `{"key":` / `,"key":` from the
    requested schema while letting the model generate only the typed value tokens."""
    cur = list(tok.encode(ep["prompt"]).ids)
    eval_ok: bool | None = None
    eval_expr = ""
    eval_out = ""
    in_eval = False
    eval_buf: list[int] = []

    def next_tok(seq: list[int]) -> int:
        w = seq[-255:]
        xp = torch.tensor([w], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(xp)
        return int(logits[0, -1].float().argmax().item())

    # Phase 1: allow optional <|eval|> ... <|end_eval|> until <|ans|>
    saw_ans = False
    for _ in range(max_pre_tokens):
        nxt = next_tok(cur)
        cur.append(nxt)
        if nxt == SP["<|ans|>"]:
            saw_ans = True
            break
        if nxt == SP["<|eos|>"]:
            break
        if nxt == SP["<|eval|>"]:
            in_eval = True
            eval_buf = []
        elif in_eval and nxt == SP["<|end_eval|>"]:
            in_eval = False
            eval_expr = tok.decode(eval_buf).strip()
            eval_ok, eval_out, _ = run_js(eval_expr)
            cur.extend([SP["<|result|>"]] + tok.encode(eval_out).ids[:16] + [SP["<|end_result|>"]])
        elif in_eval and nxt < 8192:
            eval_buf.append(nxt)

    if not saw_ans:
        cur.append(SP["<|ans|>"])

    # Phase 2: force each schema key deterministically and decode its value
    schema_items = list(ep["meta"]["schema"].items())
    out_parts: list[str] = []
    for idx, (key, ftype) in enumerate(schema_items):
        prefix = ('{"' if idx == 0 else ',"') + key + '":'
        cur.extend(tok.encode(prefix).ids)
        base_len = len(cur)
        val_ids: list[int] = []
        done_val = False
        val_str = None
        for _ in range(max_val_tokens):
            nxt = next_tok(cur)
            if nxt == SP["<|eos|>"]:
                break
            cur.append(nxt)
            if nxt < 8192:
                val_ids.append(nxt)
                buf = tok.decode(val_ids)
                ok_v, canon = _extract_complete_json_value(buf, ftype)
                if ok_v:
                    done_val = True
                    val_str = canon
                    break
        if not done_val:
            buf = tok.decode(val_ids).lstrip()
            if ftype.replace("|null", "") == "number":
                m = re.match(r"^-?\d+(?:\.\d+)?", buf)
                val_str = m.group(0) if m else ("null" if "|null" in ftype else "0")
            elif "|null" in ftype:
                val_str = "null"
            elif ftype == "boolean":
                val_str = "false"
            else:
                val_str = json.dumps(buf.strip('"').split(",")[0].split("}")[0])
        # Replace raw value tokens in context with clean canonical value tokens
        cur = cur[:base_len] + tok.encode(val_str).ids
        out_parts.append(prefix + val_str)

    raw = "".join(out_parts) + "}"
    return raw, eval_ok, eval_expr, eval_out


@torch.no_grad()
def evaluate_json_benchmark(
    model,
    tok,
    eval_eps: list[dict],
    run_js: Callable[[str], tuple[bool, str, float]],
    device,
    max_new_tokens: int = 128,
    batch_size: int = 16,
    schema_guided: bool = False,
) -> dict:
    """Autonomously generate JSON (+ live QuickJS <|eval|>) and compute all 7 metrics."""
    model.eval()
    n = len(eval_eps)
    n_valid = n_schema = n_type = n_exact = 0
    sum_tp = sum_pred = sum_gold = 0
    sum_null_ok = sum_null_n = 0
    n_dyn = n_ev_ok = 0
    n_unseen = n_unseen_ex = 0
    by_dom: dict[str, list[int]] = {}
    samples = []

    if schema_guided:
        for ep in eval_eps:
            raw, ev_ok, ev_expr, ev_out = _generate_schema_guided_one(model, tok, ep, run_js, device)
            sc = score_json_output(raw, ep["meta"], ev_ok, ev_out if ep["meta"]["needs_eval"] else None)
            n_valid += int(sc["json_valid"])
            n_schema += int(sc["schema_exact"])
            n_type += int(sc["type_ok"])
            n_exact += int(sc["exact_record"])
            sum_tp += sc["tp"]
            sum_pred += sc["pred_n"]
            sum_gold += sc["gold_n"]
            sum_null_ok += sc["null_ok"]
            sum_null_n += sc["null_n"]
            if ep["meta"]["needs_eval"]:
                n_dyn += 1
                n_ev_ok += int(bool(sc["eval_ok"]))
            if ep["meta"]["unseen_schema"]:
                n_unseen += 1
                n_unseen_ex += int(sc["exact_record"])
            dom = ep["meta"]["domain"]
            by_dom.setdefault(dom, [0, 0])
            by_dom[dom][0] += int(sc["exact_record"])
            by_dom[dom][1] += 1
            if len(samples) < 8:
                samples.append({
                    "domain": dom,
                    "unseen_schema": ep["meta"]["unseen_schema"],
                    "prompt": ep["prompt"],
                    "eval": f"{ev_expr} -> {ev_out}" if ev_expr else None,
                    "gold": ep["json_str"],
                    "pred": raw[:200],
                    "exact": sc["exact_record"],
                })
        prec = sum_tp / max(1, sum_pred)
        rec = sum_tp / max(1, sum_gold)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "n": n,
            "json_valid_pct": round(100.0 * n_valid / max(1, n), 1),
            "schema_exact_pct": round(100.0 * n_schema / max(1, n), 1),
            "type_acc_pct": round(100.0 * n_type / max(1, n), 1),
            "field_f1": round(f1, 4),
            "null_acc_pct": round(100.0 * sum_null_ok / max(1, sum_null_n), 1) if sum_null_n else 100.0,
            "eval_acc_pct": round(100.0 * n_ev_ok / max(1, n_dyn), 1) if n_dyn else 0.0,
            "exact_record_pct": round(100.0 * n_exact / max(1, n), 1),
            "unseen_schema_exact_pct": round(100.0 * n_unseen_ex / max(1, n_unseen), 1) if n_unseen else 0.0,
            "by_domain": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in sorted(by_dom.items())},
            "samples": samples,
        }

    for start in range(0, n, batch_size):
        chunk = eval_eps[start : start + batch_size]
        bs = len(chunk)
        p_ids_list = [tok.encode(ep["prompt"]).ids for ep in chunk]
        curs = [list(p) for p in p_ids_list]
        done = [False] * bs
        eval_ok_list: list[bool | None] = [None] * bs
        eval_expr_list = [""] * bs
        eval_out_list = [""] * bs
        in_eval = [False] * bs
        eval_bufs: list[list[int]] = [[] for _ in range(bs)]

        for _ in range(max_new_tokens):
            active = [i for i in range(bs) if not done[i]]
            if not active:
                break
            windows = [curs[i][-255:] for i in active]
            max_l = max(len(w) for w in windows)
            xp = torch.zeros((len(active), max_l), dtype=torch.long, device=device)
            lens = []
            for j, w in enumerate(windows):
                xp[j, : len(w)] = torch.tensor(w, dtype=torch.long, device=device)
                lens.append(len(w) - 1)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(xp)
            row_idx = torch.arange(len(active), device=device)
            pos_idx = torch.tensor(lens, dtype=torch.long, device=device)
            nxts = logits[row_idx, pos_idx].float().argmax(dim=-1).tolist()

            for i, nxt in zip(active, nxts):
                curs[i].append(nxt)
                if nxt == SP["<|eos|>"]:
                    done[i] = True
                elif nxt == SP["<|eval|>"]:
                    in_eval[i] = True
                    eval_bufs[i] = []
                elif in_eval[i] and nxt == SP["<|end_eval|>"]:
                    in_eval[i] = False
                    expr = tok.decode(eval_bufs[i]).strip()
                    eval_expr_list[i] = expr
                    ok, out, _ = run_js(expr)
                    eval_ok_list[i] = ok
                    eval_out_list[i] = out
                    curs[i].extend([SP["<|result|>"]] + tok.encode(out).ids[:16] + [SP["<|end_result|>"]])
                elif in_eval[i] and nxt < 8192:
                    eval_bufs[i].append(nxt)

        for i, ep in enumerate(chunk):
            tail = curs[i][len(p_ids_list[i]) :]
            if SP["<|ans|>"] in tail:
                ai = tail.index(SP["<|ans|>"]) + 1
                j_ids = [t for t in tail[ai:] if t < 8192]
            else:
                j_ids = [t for t in tail if t < 8192]
            raw = tok.decode(j_ids).strip()

            sc = score_json_output(raw, ep["meta"], eval_ok_list[i], eval_out_list[i] if ep["meta"]["needs_eval"] else None)
            n_valid += int(sc["json_valid"])
            n_schema += int(sc["schema_exact"])
            n_type += int(sc["type_ok"])
            n_exact += int(sc["exact_record"])
            sum_tp += sc["tp"]
            sum_pred += sc["pred_n"]
            sum_gold += sc["gold_n"]
            sum_null_ok += sc["null_ok"]
            sum_null_n += sc["null_n"]
            if ep["meta"]["needs_eval"]:
                n_dyn += 1
                n_ev_ok += int(bool(sc["eval_ok"]))
            if ep["meta"]["unseen_schema"]:
                n_unseen += 1
                n_unseen_ex += int(sc["exact_record"])
            dom = ep["meta"]["domain"]
            by_dom.setdefault(dom, [0, 0])
            by_dom[dom][0] += int(sc["exact_record"])
            by_dom[dom][1] += 1
            if len(samples) < 8:
                samples.append({
                    "domain": dom,
                    "unseen_schema": ep["meta"]["unseen_schema"],
                    "prompt": ep["prompt"],
                    "eval": f"{eval_expr_list[i]} -> {eval_out_list[i]}" if eval_expr_list[i] else None,
                    "gold": ep["json_str"],
                    "pred": raw[:200],
                    "exact": sc["exact_record"],
                })

    prec = sum_tp / max(1, sum_pred)
    rec = sum_tp / max(1, sum_gold)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n": n,
        "json_valid_pct": round(100.0 * n_valid / max(1, n), 1),
        "schema_exact_pct": round(100.0 * n_schema / max(1, n), 1),
        "type_acc_pct": round(100.0 * n_type / max(1, n), 1),
        "field_f1": round(f1, 4),
        "null_acc_pct": round(100.0 * sum_null_ok / max(1, sum_null_n), 1) if sum_null_n else 100.0,
        "eval_acc_pct": round(100.0 * n_ev_ok / max(1, n_dyn), 1) if n_dyn else 0.0,
        "exact_record_pct": round(100.0 * n_exact / max(1, n), 1),
        "unseen_schema_exact_pct": round(100.0 * n_unseen_ex / max(1, n_unseen), 1) if n_unseen else 0.0,
        "by_domain": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in sorted(by_dom.items())},
        "samples": samples,
    }
