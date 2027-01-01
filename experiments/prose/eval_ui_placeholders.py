"""UI-Generation-with-Placeholders Dataset Generator & 7-Metric Held-Out Benchmark Suite.

Generates diverse, compact semantic HTML UI specs with named {{PLACEHOLDER}} slots and
optional live JavaScript <|eval|> computations (grid/percentage/pricing/progress math),
with strictly disjoint train vs held-out eval pools (including strictly unseen slot names
and unseen compositional combinations).

Metrics evaluated on held-out specs:
  1. HTMLValid%     - Strict HTML5 tag balance & non-empty root element (html.parser)
  2. SlotExact%     - Exact set equality between generated {{SLOT}}s and requested slots
  3. SlotF1         - Mean per-spec F1 over requested {{SLOT}}s
  4. LayoutAcc%     - Requested layout class (grid/split/card/form/hero), column count, and theme
  5. EvalValid%     - Valid JS syntax & execution in QuickJS when <|eval|> is emitted
  6. EvalAcc%       - Exact computed numeric value present in rendered HTML on dynamic specs
  7. FullSpecPass%  - End-to-end pass (HTMLValid & SlotExact & LayoutAcc & EvalAcc)
  + UnseenSlotPass% - FullSpecPass% strictly on held-out unseen slot names & combinations
"""

from html.parser import HTMLParser
import hashlib
import random
import re
from typing import Callable

import torch

from train_js_eval_demo import SP, VOCAB

_SLOT_RE = re.compile(r"\{\{([A-Z][A-Z0-9_]{1,24})\}\}")
_VOID_TAGS = {"input", "img", "br", "hr", "meta", "link"}

# Strictly disjoint train vs eval slot pools (zero overlap on unseen-slot evals!)
TRAIN_SLOTS = {
    "chart": ["SALES_CHART", "REV_CHART", "TRAFFIC_GRAPH", "USAGE_PLOT", "GROWTH_CHART"],
    "table": ["USER_TABLE", "ORDER_TABLE", "INVOICE_LIST", "TX_LOG", "AUDIT_TABLE"],
    "kpi": ["KPI_REV", "KPI_USERS", "KPI_CHURN", "KPI_MRR", "KPI_ORDERS", "KPI_CONV"],
    "media": ["HERO_IMG", "THUMBNAIL", "AVATAR", "PRODUCT_IMG", "BANNER_IMG", "LOGO"],
    "nav": ["NAV_MENU", "SEARCH_BAR", "USER_MENU", "SIDEBAR_NAV", "BREADCRUMB", "FILTER_BAR"],
    "panel": ["MAIN_VIEW", "INSPECTOR", "ACTIVITY_LOG", "FEED_LIST", "CALENDAR", "CODE_EDITOR"],
    "form": ["CAPTCHA", "SSO_BUTTONS", "TERMS_CHECK", "CARD_INPUT", "OTP_BOX"],
}

# Strictly held-out slot names NEVER seen during training!
UNSEEN_EVAL_SLOTS = {
    "chart": ["LATENCY_CHART", "FUNNEL_GRAPH", "COHORT_PLOT"],
    "table": ["DEPLOY_TABLE", "TICKET_QUEUE", "SESSION_LOG"],
    "kpi": ["KPI_UPTIME", "KPI_NPS", "KPI_ARPU", "KPI_DAU"],
    "media": ["COVER_ART", "BRAND_MARK", "AUTHOR_PIC", "PREVIEW_IMG"],
    "nav": ["CMD_PALETTE", "TEAM_SWITCH", "QUICK_FILTER"],
    "panel": ["DIFF_VIEWER", "TIMELINE_BOX", "METRIC_FEED", "MAP_CANVAS"],
    "form": ["PASSKEY_BTN", "BILLING_ADDR", "MFA_PROMPT"],
}

TRAIN_TITLES = [
    "Analytics", "Overview", "Sales Hub", "Billing", "Sign In", "Create Account",
    "Settings", "Checkout", "Pro Plan", "Team Profile", "Workspace", "Metrics",
    "Orders", "Dashboard", "Launchpad", "Starter Kit", "Profile", "Projects",
]

EVAL_TITLES = [
    "Telemetry", "Ops Center", "Cloud Console", "Access Portal", "Deployments",
    "Enterprise", "Control Plane", "Studio", "Insights", "Account Hub",
]

FORM_FIELDS_TRAIN = [
    ("email", "Email"), ("password", "Password"), ("name", "Full Name"),
    ("company", "Company"), ("phone", "Phone"), ("role", "Role"),
]
FORM_FIELDS_EVAL = [
    ("username", "Username"), ("token", "API Token"), ("org", "Organization"),
    ("region", "Region"), ("email", "Email"), ("password", "Password"),
]


class _StrictHTMLChecker(HTMLParser):
    """Strict HTML tag-balance & structure checker."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.tags_seen: list[str] = []
        self.root_attrs: dict[str, str] = {}
        self.all_classes: set[str] = set()
        self.input_names: set[str] = set()
        self.styles: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if not self.tags_seen:
            self.root_attrs = ad
        self.tags_seen.append(t)
        if "class" in ad:
            for c in ad["class"].split():
                self.all_classes.add(c)
        if "style" in ad:
            self.styles.append(ad["style"])
        if t == "input" and "name" in ad:
            self.input_names.add(ad["name"].lower())
        if t not in _VOID_TAGS:
            self.stack.append(t)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]):
        t = tag.lower()
        ad = {k.lower(): (v or "") for k, v in attrs}
        if not self.tags_seen:
            self.root_attrs = ad
        self.tags_seen.append(t)
        if "class" in ad:
            for c in ad["class"].split():
                self.all_classes.add(c)
        if "style" in ad:
            self.styles.append(ad["style"])
        if t == "input" and "name" in ad:
            self.input_names.add(ad["name"].lower())
        if t not in _VOID_TAGS:
            self.errors.append(f"invalid self-closing non-void <{t}/>")

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if t in _VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"unexpected </{t}>")
            return
        if self.stack[-1] != t:
            self.errors.append(f"mismatched </{t}> expected </{self.stack[-1]}>")
            return
        self.stack.pop()

    def is_valid(self) -> bool:
        return bool(self.tags_seen) and not self.errors and not self.stack


_UNSEEN_FLAT = {s for v in UNSEEN_EVAL_SLOTS.values() for s in v}
_TRAIN_RAND_PRE = [
    "TOP", "MAIN", "SUB", "PRO", "NEW", "FAST", "MINI", "FULL", "APP", "WEB",
    "API", "DB", "LOG", "NET", "DEV", "OPS", "CPU", "MEM", "GPU", "IO",
    "AUTH", "USER", "ORG", "PAY", "CART", "SHIP", "MAIL", "CHAT", "SYNC", "JOB",
    "TASK", "RUN", "NODE", "HOST", "POD", "PORT", "KEY", "TAG", "DOC", "FILE",
    "IMG", "VID", "AUD", "MAP", "GEO", "CLK", "RATE", "SUM", "AVG", "MAX",
]
_TRAIN_RAND_SUF = [
    "AREA", "ZONE", "ITEM", "ROW", "COL", "BAR", "TAB", "STAT", "INFO", "BODY",
    "HEAD", "FOOT", "LIST", "VIEW", "CARD", "BOX", "GRID", "TILE", "SLOT", "PANE",
    "FEED", "LOG", "MENU", "BTN", "LINK", "ICON", "TEXT", "FORM", "CTRL", "TOOL",
    "DATA", "MET", "VAL", "NUM", "CNT", "PCT", "RANK", "HIST", "TREND", "MAP",
]
_ALPHA_UP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_ALNUM_UP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


_UNSEEN_PREFIXES = {"LIVE", "CUSTOM", "WIDGET", "DATA", "SMART", "EDGE", "AUTO", "CORE"}


def _rand_train_slot(rng: random.Random) -> str:
    """Generate a high-entropy arbitrary uppercase slot name (strictly disjoint from UNSEEN_EVAL_SLOTS)."""
    for _ in range(16):
        if rng.random() < 0.55:
            cand = f"{rng.choice(_TRAIN_RAND_PRE)}_{rng.choice(_TRAIN_RAND_SUF)}"
        else:
            p_len = rng.randint(2, 5)
            s_len = rng.randint(2, 5)
            p = rng.choice(_ALPHA_UP) + "".join(rng.choice(_ALNUM_UP) for _ in range(p_len - 1))
            s = "".join(rng.choice(_ALNUM_UP) for _ in range(s_len))
            cand = f"{p}_{s}" if rng.random() < 0.8 else (p + s)
        if cand not in _UNSEEN_FLAT and cand.split("_")[0] not in _UNSEEN_PREFIXES:
            return cand
    return "APP_SLOT"


def _pick_slot(rng: random.Random, kind: str, unseen: bool) -> str:
    if unseen:
        return rng.choice(UNSEEN_EVAL_SLOTS[kind])
    if rng.random() < 0.70:
        return _rand_train_slot(rng)
    return rng.choice(TRAIN_SLOTS[kind])


def _pick_distinct_slots(rng: random.Random, kind: str, k: int, unseen: bool) -> list[str]:
    if unseen:
        pool = list(UNSEEN_EVAL_SLOTS[kind])
        rng.shuffle(pool)
        return pool[:k]
    out: list[str] = []
    pool = list(TRAIN_SLOTS[kind])
    rng.shuffle(pool)
    for _ in range(k):
        if rng.random() < 0.70:
            cand = _rand_train_slot(rng)
            if cand not in out:
                out.append(cand)
                continue
        for s in pool:
            if s not in out:
                out.append(s)
                break
    return out


def _rand_unseen_slot(rng: random.Random) -> str:
    """Generate a brand-new unseen placeholder name (never in TRAIN_SLOTS)."""
    prefixes = ["LIVE", "CUSTOM", "WIDGET", "DATA", "SMART", "EDGE", "AUTO", "CORE"]
    suffixes = ["PANEL", "CARD", "BOX", "VIEW", "LIST", "GRID", "TILE", "SLOT"]
    while True:
        name = f"{rng.choice(prefixes)}_{rng.choice(suffixes)}"
        if all(name not in v for v in TRAIN_SLOTS.values()):
            return name


_EVAL_TITLES_SET = set(EVAL_TITLES)
_EVAL_FIELDS_SET = {k for k, _ in FORM_FIELDS_EVAL}
_TITLE_W1 = [
    "Pulse", "Atlas", "Nova", "Apex", "Flux", "Core", "Edge", "Mesh", "Grid", "Sync",
    "Orbit", "Spark", "Vault", "Trace", "Prism", "Nexus", "Forge", "Helix", "Drift", "Quark",
    "North", "Prime", "Rapid", "Clear", "Smart", "Delta", "Alpha", "Sigma", "Gamma", "Omega",
]
_TITLE_W2 = [
    "Hub", "Desk", "App", "Kit", "Lab", "Box", "Pad", "Pod", "View", "Flow",
    "Deck", "Dock", "Zone", "Base", "Port", "Gate", "Wall", "Grid", "Link", "Board",
]
_TRAIN_EXTRA_FIELDS = [
    "city", "zip", "handle", "team", "plan", "bio", "url", "key", "code", "note",
    "dept", "site", "tier", "lang", "zone", "tag", "addr", "host", "port", "path",
    "alias", "group", "scope", "label", "title", "stage", "level", "owner", "topic", "query",
]
_ALPHA_LO = "abcdefghijklmnopqrstuvwxyz"


def _pick_title(rng: random.Random, split: str) -> str:
    if split == "eval":
        return rng.choice(EVAL_TITLES)
    if rng.random() < 0.70:
        for _ in range(16):
            if rng.random() < 0.75:
                cand = f"{rng.choice(_TITLE_W1)} {rng.choice(_TITLE_W2)}"
            else:
                cand = rng.choice(_TITLE_W1)
            if cand not in _EVAL_TITLES_SET:
                return cand
    return rng.choice(TRAIN_TITLES)


def _pick_form_fields(rng: random.Random, split: str, k: int) -> list[tuple[str, str]]:
    if split == "eval":
        pool = list(FORM_FIELDS_EVAL)
        rng.shuffle(pool)
        return pool[:k]
    out: list[tuple[str, str]] = []
    used: set[str] = set()
    pool = list(FORM_FIELDS_TRAIN)
    rng.shuffle(pool)
    for _ in range(k):
        if rng.random() < 0.70:
            picked = False
            for _ in range(16):
                if rng.random() < 0.70:
                    name = rng.choice(_TRAIN_EXTRA_FIELDS)
                else:
                    name = "".join(rng.choice(_ALPHA_LO) for _ in range(rng.randint(3, 6)))
                if name not in _EVAL_FIELDS_SET and name not in used:
                    used.add(name)
                    out.append((name, name.title()))
                    picked = True
                    break
            if picked:
                continue
        for fn, fl in pool:
            if fn not in used:
                used.add(fn)
                out.append((fn, fl))
                break
    return out


def make_ui_episode(rng: random.Random, split: str = "train", force_unseen_slots: bool = False) -> dict:
    """Generate a UI-with-placeholders episode.

    Returns dict with:
      - prompt: natural UI specification string
      - eval_expr: optional JS expression string (or None)
      - eval_res: optional JS result string (or None)
      - html: target compact semantic HTML with {{PLACEHOLDER}} slots
      - meta: ground-truth spec dictionary for strict 8-metric verification
    """
    unseen = force_unseen_slots or (split == "eval" and rng.random() < 0.65)
    theme = rng.choice(["dark", "light"])
    title = _pick_title(rng, split)
    cat = rng.choice(["dashboard", "hero", "form", "pricing_card", "workspace", "progress_card"])

    if cat == "dashboard":
        cols = rng.choice([2, 3, 4])
        n_kpi = 2 if cols >= 3 else 2
        kpis = _pick_distinct_slots(rng, "kpi", n_kpi, unseen)
        chart = _pick_slot(rng, "chart", unseen)
        table = _pick_slot(rng, "table", unseen)
        slots = kpis + [chart, table]
        slots_str = ", ".join("{{" + s + "}}" for s in slots)
        prompt = (
            f"UI: {theme} {cols}-col dashboard \"{title}\" slots {slots_str}."
        )
        kpi_html = "".join(f'<div class="kpi">{{{{{s}}}}}</div>' for s in kpis)
        html = (
            f'<section class="ui {theme} grid c{cols}">'
            f'<h2>{title}</h2>'
            f'{kpi_html}'
            f'<div class="panel">{{{{{chart}}}}}</div>'
            f'<div class="panel">{{{{{table}}}}}</div>'
            f'</section>'
        )
        meta = {
            "cat": cat, "theme": theme, "layout": "grid", "cols": cols,
            "slots": slots, "title": title, "needs_eval": False,
            "expected_val": None, "unseen_slots": unseen,
        }
        return {"prompt": prompt, "eval_expr": None, "eval_res": None, "html": html, "meta": meta}

    if cat == "hero":
        hero_img = _pick_slot(rng, "media", unseen)
        logo = _rand_unseen_slot(rng) if unseen else "LOGO"
        cta = rng.choice(["Get Started", "Try Free", "Launch App", "Book Demo"])
        slots = [logo, hero_img]
        prompt = (
            f"UI: {theme} hero section \"{title}\" CTA \"{cta}\" with slots {{{{{logo}}}}}, {{{{{hero_img}}}}}."
        )
        html = (
            f'<section class="ui {theme} hero">'
            f'<header><div class="brand">{{{{{logo}}}}}</div></header>'
            f'<div class="copy"><h1>{title}</h1><button class="btn">{cta}</button></div>'
            f'<div class="media">{{{{{hero_img}}}}}</div>'
            f'</section>'
        )
        meta = {
            "cat": cat, "theme": theme, "layout": "hero", "cols": None,
            "slots": slots, "title": title, "cta": cta, "needs_eval": False,
            "expected_val": None, "unseen_slots": unseen,
        }
        return {"prompt": prompt, "eval_expr": None, "eval_res": None, "html": html, "meta": meta}

    if cat == "form":
        n_f = rng.choice([2, 3])
        fields = _pick_form_fields(rng, split, n_f)
        extra_slot = _pick_slot(rng, "form", unseen)
        logo = _pick_slot(rng, "media", unseen)
        slots = [logo, extra_slot]
        f_names = ", ".join(k for k, _ in fields)
        prompt = (
            f"UI: {theme} form \"{title}\" fields [{f_names}] with slots {{{{{logo}}}}}, {{{{{extra_slot}}}}}."
        )
        inp_html = "".join(
            f'<input name="{k}" placeholder="{lbl}"/>' for k, lbl in fields
        )
        html = (
            f'<form class="ui {theme} form">'
            f'<div class="brand">{{{{{logo}}}}}</div>'
            f'<h2>{title}</h2>'
            f'{inp_html}'
            f'<div class="slot">{{{{{extra_slot}}}}}</div>'
            f'<button class="btn">Submit</button>'
            f'</form>'
        )
        meta = {
            "cat": cat, "theme": theme, "layout": "form", "cols": None,
            "slots": slots, "title": title, "fields": [k for k, _ in fields],
            "needs_eval": False, "expected_val": None, "unseen_slots": unseen,
        }
        return {"prompt": prompt, "eval_expr": None, "eval_res": None, "html": html, "meta": meta}

    if cat == "workspace":
        nav = _pick_slot(rng, "nav", unseen)
        panels = _pick_distinct_slots(rng, "panel", 2, unseen)
        slots = [nav, panels[0], panels[1]]
        prompt = (
            f"UI: {theme} split workspace \"{title}\" with slots {{{{{nav}}}}}, {{{{{panels[0]}}}}}, {{{{{panels[1]}}}}}."
        )
        html = (
            f'<div class="ui {theme} split">'
            f'<aside class="side">{{{{{nav}}}}}</aside>'
            f'<main class="main"><header><h2>{title}</h2></header>'
            f'<div class="pane">{{{{{panels[0]}}}}}</div>'
            f'<div class="pane">{{{{{panels[1]}}}}}</div></main>'
            f'</div>'
        )
        meta = {
            "cat": cat, "theme": theme, "layout": "split", "cols": None,
            "slots": slots, "title": title, "needs_eval": False,
            "expected_val": None, "unseen_slots": unseen,
        }
        return {"prompt": prompt, "eval_expr": None, "eval_res": None, "html": html, "meta": meta}

    if cat == "pricing_card":
        # Dynamic <|eval|>: compute discounted price in JS!
        while True:
            price = rng.randint(2, 25) * 20  # multiples of 20 -> exact integer discount
            disc = rng.choice([10, 15, 20, 25, 30, 40, 50])
            h = (price * 31 + disc) % 7
            if (split == "eval") == (h == 0):
                break
        final_p = (price * (100 - disc)) // 100
        img_slot = _pick_slot(rng, "media", unseen)
        badge_slot = _rand_unseen_slot(rng) if unseen else _pick_slot(rng, "kpi", False)
        slots = [img_slot, badge_slot]
        expr = f"{price}*(100-{disc})/100"
        res = str(final_p)
        prompt = (
            f"UI: {theme} pricing card \"{title}\" ${price} with {disc}% off, slots {{{{{img_slot}}}}}, {{{{{badge_slot}}}}}."
        )
        html = (
            f'<article class="ui {theme} card">'
            f'<div class="media">{{{{{img_slot}}}}}</div>'
            f'<h2>{title}</h2>'
            f'<div class="price">${res} <span class="badge">-{disc}%</span></div>'
            f'<div class="meta">{{{{{badge_slot}}}}}</div>'
            f'<button class="btn">Buy</button>'
            f'</article>'
        )
        meta = {
            "cat": cat, "theme": theme, "layout": "card", "cols": None,
            "slots": slots, "title": title, "needs_eval": True,
            "expected_val": res, "unseen_slots": unseen,
        }
        return {"prompt": prompt, "eval_expr": expr, "eval_res": res, "html": html, "meta": meta}

    # cat == "progress_card": Dynamic <|eval|> computing exact percentage bar width!
    while True:
        total = rng.choice([20, 25, 40, 50, 80, 100, 200, 250, 500])
        done = rng.randint(1, total - 1)
        h = (total * 17 + done) % 7
        if (split == "eval") == (h == 0):
            break
    # Exact JS Math.round(done * 100 / total) half-up integer arithmetic (avoids Python banker's rounding!)
    pct = (done * 200 + total) // (2 * total)
    chart_slot = _pick_slot(rng, "chart", unseen)
    log_slot = _pick_slot(rng, "panel", unseen)
    slots = [chart_slot, log_slot]
    expr = f"Math.round({done}*100/{total})"
    res = str(pct)
    prompt = (
        f"UI: {theme} progress card \"{title}\" {done}/{total} done, slots {{{{{chart_slot}}}}}, {{{{{log_slot}}}}}."
    )
    html = (
        f'<article class="ui {theme} card">'
        f'<h2>{title}</h2>'
        f'<div class="bar"><div class="fill" style="width:{res}%">{res}%</div></div>'
        f'<div class="panel">{{{{{chart_slot}}}}}</div>'
        f'<div class="panel">{{{{{log_slot}}}}}</div>'
        f'</article>'
    )
    meta = {
        "cat": cat, "theme": theme, "layout": "card", "cols": None,
        "slots": slots, "title": title, "needs_eval": True,
        "expected_val": res, "unseen_slots": unseen,
    }
    return {"prompt": prompt, "eval_expr": expr, "eval_res": res, "html": html, "meta": meta}


def encode_ui_episode(tok, ep: dict) -> tuple[list[int], list[int]]:
    """Encode UI episode into (token_ids, loss_mask) with prefix & <|result|> masked to 0."""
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
    h_ids = [SP["<|ans|>"]] + tok.encode(ep["html"]).ids + [SP["<|eos|>"]]
    ids.extend(h_ids)
    mask.extend([1] * len(h_ids))
    return ids[-256:], mask[-256:]


def score_ui_output(html: str, meta: dict, eval_ok: bool | None, eval_out: str | None = None) -> dict:
    """Strictly verify generated HTML against all 7 benchmark criteria."""
    checker = _StrictHTMLChecker()
    try:
        checker.feed(html)
        checker.close()
        html_valid = checker.is_valid()
    except Exception:
        html_valid = False

    gen_slots = _SLOT_RE.findall(html)
    gen_set = set(gen_slots)
    req_set = set(meta["slots"])
    slot_exact = (gen_set == req_set) and (len(gen_slots) == len(meta["slots"]))
    inter = len(gen_set & req_set)
    prec = inter / len(gen_set) if gen_set else 0.0
    rec = inter / len(req_set) if req_set else 0.0
    slot_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Layout + theme + column + form-fields fidelity (theme/layout/cols must be on root element)
    root_classes = set(checker.root_attrs.get("class", "").split())
    layout_ok = (meta["theme"] in root_classes) and (meta["layout"] in root_classes)
    if meta["cols"] is not None:
        layout_ok = layout_ok and (f"c{meta['cols']}" in root_classes)
    if "fields" in meta:
        layout_ok = layout_ok and all(f.lower() in checker.input_names for f in meta["fields"])
    if "cta" in meta:
        cta_pat = rf"<button\b[^>]*>\s*{re.escape(meta['cta'])}\s*</button>"
        layout_ok = layout_ok and bool(re.search(cta_pat, html))

    # Title exact-copy fidelity (requested title rendered inside <h1> or <h2>)
    t_str = meta["title"]
    title_ok = (f"<h1>{t_str}</h1>" in html) or (f"<h2>{t_str}</h2>" in html)

    # Dynamic JS <|eval|> verification
    if meta["needs_eval"]:
        ev_valid = bool(eval_ok)
        val_s = str(meta["expected_val"])
        out_ok = True if eval_out is None else (eval_out.strip() == val_s)
        if meta["cat"] == "pricing_card":
            ev_acc = ev_valid and out_ok and bool(re.search(rf"\${re.escape(val_s)}(?!\d|\.\d)", html))
        else:
            ev_acc = ev_valid and out_ok and bool(re.search(rf"(?<![a-zA-Z0-9_-])width\s*:\s*{re.escape(val_s)}%(?![0-9])", html))
    else:
        ev_valid = None
        ev_acc = None

    full_pass = html_valid and slot_exact and layout_ok and title_ok and (ev_acc if meta["needs_eval"] else True)
    return {
        "html_valid": html_valid,
        "slot_exact": slot_exact,
        "slot_f1": slot_f1,
        "layout_ok": layout_ok,
        "title_ok": title_ok,
        "eval_valid": ev_valid,
        "eval_acc": ev_acc,
        "full_pass": full_pass,
    }


@torch.no_grad()
def evaluate_ui_benchmark(
    model,
    tok,
    eval_eps: list[dict],
    run_js: Callable[[str], tuple[bool, str, float]],
    device,
    max_new_tokens: int = 180,
    batch_size: int = 16,
) -> dict:
    """Autonomously generate HTML (+ live QuickJS <|eval|>) and compute all 7 held-out metrics."""
    model.eval()
    n = len(eval_eps)
    n_html, n_slot_ex, n_layout, n_title, n_full = 0, 0, 0, 0, 0
    sum_f1 = 0.0
    n_dyn, n_ev_val, n_ev_acc = 0, 0, 0
    n_unseen, n_unseen_pass = 0, 0
    by_cat: dict[str, list[int]] = {}
    samples = []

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
            gen_tail = curs[i][len(p_ids_list[i]) :]
            if SP["<|ans|>"] in gen_tail:
                ai = gen_tail.index(SP["<|ans|>"]) + 1
                html_ids = [t for t in gen_tail[ai:] if t < 8192]
            else:
                html_ids = [t for t in gen_tail if t < 8192]
            html = tok.decode(html_ids).strip()

            sc = score_ui_output(html, ep["meta"], eval_ok_list[i], eval_out_list[i] if ep["meta"]["needs_eval"] else None)
            n_html += int(sc["html_valid"])
            n_slot_ex += int(sc["slot_exact"])
            sum_f1 += sc["slot_f1"]
            n_layout += int(sc["layout_ok"])
            n_title += int(sc["title_ok"])
            n_full += int(sc["full_pass"])
            if ep["meta"]["needs_eval"]:
                n_dyn += 1
                n_ev_val += int(bool(sc["eval_valid"]))
                n_ev_acc += int(bool(sc["eval_acc"]))
            if ep["meta"]["unseen_slots"]:
                n_unseen += 1
                n_unseen_pass += int(sc["full_pass"])
            cat = ep["meta"]["cat"]
            by_cat.setdefault(cat, [0, 0])
            by_cat[cat][0] += int(sc["full_pass"])
            by_cat[cat][1] += 1
            if len(samples) < 8:
                samples.append({
                    "cat": cat,
                    "unseen": ep["meta"]["unseen_slots"],
                    "prompt": ep["prompt"],
                    "eval": f"{eval_expr_list[i]} -> {eval_out_list[i]}" if eval_expr_list[i] else None,
                    "html": html[:180],
                    "pass": sc["full_pass"],
                })

    return {
        "n": n,
        "html_valid_pct": round(100.0 * n_html / max(1, n), 1),
        "slot_exact_pct": round(100.0 * n_slot_ex / max(1, n), 1),
        "slot_f1": round(sum_f1 / max(1, n), 4),
        "layout_acc_pct": round(100.0 * n_layout / max(1, n), 1),
        "title_acc_pct": round(100.0 * n_title / max(1, n), 1),
        "eval_valid_pct": round(100.0 * n_ev_val / max(1, n_dyn), 1) if n_dyn else 0.0,
        "eval_acc_pct": round(100.0 * n_ev_acc / max(1, n_dyn), 1) if n_dyn else 0.0,
        "full_spec_pass_pct": round(100.0 * n_full / max(1, n), 1),
        "unseen_slot_pass_pct": round(100.0 * n_unseen_pass / max(1, n_unseen), 1) if n_unseen else 0.0,
        "by_cat": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in sorted(by_cat.items())},
        "samples": samples,
    }
