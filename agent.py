"""
The AI brains of the demo.

Two agents, one small pipeline:

  1) EXTRACTION  — an LLM reads the messy trust-deed text and returns clean,
                   structured JSON (entity name, ABN, trustees, members...).

  2) VERIFICATION — a LangGraph ReAct *agent* that is handed the extracted
                    entity + the uploaded IDs and a box of tools. It decides,
                    on its own, which tools to call to check the facts:
                        - abn_lookup       (is the ABN real / active?)
                        - sanctions_screen (is anyone on a watch list?)
                        - name_similarity  (do deed names match the IDs?)
                    Every tool call it makes is captured as a "trace" so the
                    UI can show the agent's reasoning step by step.

  3) A final structured LLM call turns the agent's findings into a
     pass / warn / fail KYC checklist.

Swap the model by setting ONE env var: GROQ_API_KEY or GEMINI_API_KEY.
"""

import os
import json
import re
from datetime import datetime
from difflib import SequenceMatcher
from typing import List, Optional, TypedDict

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

from mock_data import ABN_REGISTRY, SANCTIONS


# ---------------------------------------------------------------------------
# 1. Pick the model from whichever API key is present
# ---------------------------------------------------------------------------
def get_llm():
    """Return a chat model. Groq is tried first, then Gemini."""
    if os.getenv("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            temperature=0,
            max_retries=6,  # free tier has a tight tokens-per-minute cap; ride out 429s
        )
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        # langchain-google-genai reads GOOGLE_API_KEY, so mirror it.
        if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            temperature=0,
        )
    raise RuntimeError(
        "No API key found. Put GROQ_API_KEY or GEMINI_API_KEY in your .env file."
    )


def active_provider() -> str:
    if os.getenv("GROQ_API_KEY"):
        return "Groq (" + os.getenv("GROQ_MODEL", "openai/gpt-oss-120b") + ")"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "Gemini (" + os.getenv("GEMINI_MODEL", "gemini-2.0-flash") + ")"
    return "none"


# ---------------------------------------------------------------------------
# 2. Structured shapes
# ---------------------------------------------------------------------------
class Person(BaseModel):
    name: str = Field(description="Full name of the person as written in the deed")
    dob: Optional[str] = Field(
        default=None,
        description="Date of birth NORMALISED to YYYY-MM-DD (e.g. '2 June 1972' -> '1972-06-02'); null if not stated",
    )


class ExtractedEntity(BaseModel):
    entity_name: str = Field(description="Legal name of the fund / trust / company")
    entity_type: str = Field(description="e.g. SMSF, Discretionary Trust, Company")
    abn: Optional[str] = Field(default=None, description="ABN digits only, no spaces")
    trustee: Optional[str] = Field(default=None, description="Trustee / corporate trustee name")
    members: List[str] = Field(default_factory=list, description="Members / beneficiaries (names only)")
    people: List[Person] = Field(
        default_factory=list,
        description="Each member / individual trustee with their date of birth from the deed",
    )
    signatories: List[str] = Field(default_factory=list, description="People who signed")
    establishment_date: Optional[str] = None
    financial_year_end: Optional[str] = None


class KycCheck(BaseModel):
    item: str = Field(description="What was checked")
    status: str = Field(description="PASS, WARN, or FAIL")
    detail: str = Field(description="One short sentence of reasoning")


class KycResult(BaseModel):
    overall: str = Field(description="APPROVE, REVIEW, or REJECT")
    summary: str = Field(description="One-line recommendation for the human reviewer")
    checks: List[KycCheck] = Field(default_factory=list)


class IdDocExtract(BaseModel):
    """Fields pulled out of an uploaded ID document (passport, licence, etc.)."""
    doc_type: str = Field(description="Document type: Passport, Driver Licence, or Medicare")
    full_name: str = Field(description="Full name of the holder, given names then surname")
    dob: Optional[str] = Field(default=None, description="Date of birth normalised to YYYY-MM-DD")


ID_EXTRACT_SYS = (
    "You read a scanned identity document (passport, driver licence or Medicare "
    "card) and pull out the holder's details. Combine given names and surname "
    "into one full name in natural order (e.g. 'JOHN ANDREW' + 'SMITH' -> "
    "'John Andrew Smith'). NORMALISE the date of birth to YYYY-MM-DD "
    "(e.g. '02 JUN 1972' -> '1972-06-02'). Pick doc_type from Passport, "
    "Driver Licence or Medicare. Do not invent values you cannot see."
)


def extract_id_fields(text: str) -> dict:
    """LLM-extract {doc_type, full_name, dob} from an ID document's text."""
    out: IdDocExtract = get_llm().with_structured_output(IdDocExtract).invoke(
        [("system", ID_EXTRACT_SYS), ("user", text)]
    )
    return out.model_dump()


# ---------------------------------------------------------------------------
# 3. Low-level checks — the "lookups" the workflow nodes call
# ---------------------------------------------------------------------------
# These are deterministic (no LLM), so a given input always gives the same
# verdict. In production abn_lookup/sanctions_screen become real API calls.

def _abn_lookup(abn: str):
    """Returns (record | None, normalised_digits)."""
    key = "".join(ch for ch in (abn or "") if ch.isdigit())
    return ABN_REGISTRY.get(key), key


def _name_score(a: str, b: str) -> int:
    """Fuzzy name similarity, 0-100."""
    return int(SequenceMatcher(None, (a or "").lower().strip(),
                               (b or "").lower().strip()).ratio() * 100)


def _sanctions_hit(name: str) -> bool:
    n = (name or "").strip().lower()
    return any(n == s or s in n for s in SANCTIONS)


_DATE_FORMATS = [
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%d %B %Y", "%d %b %Y", "%B %d %Y", "%B %d, %Y", "%b %d %Y", "%b %d, %Y",
]


def _parse_date(s: str):
    """Parse a date written in many common formats; tolerant of ordinals
    ('19th April 1973') and commas. Returns a date, or None if unreadable."""
    s = (s or "").strip().replace(",", "")
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", s, flags=re.I)  # 19th -> 19
    s = re.sub(r"\s+", " ", s)
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# 4. The pipeline
# ---------------------------------------------------------------------------
EXTRACT_SYS = (
    "You are an onboarding analyst. Read the trust deed / SMSF deed text and "
    "extract the key facts into the given structure. ABN must be digits only. "
    "For every member / individual trustee, add an entry to 'people' with their "
    "full name and date of birth, NORMALISING the date of birth to YYYY-MM-DD "
    "(e.g. '2 June 1972' -> '1972-06-02'). "
    "If a field is not present, leave it empty. Do not invent values."
)

# ---------------------------------------------------------------------------
# 4. The verification WORKFLOW (a LangGraph state machine)
# ---------------------------------------------------------------------------
# Instead of one black-box call, verification is an explicit pipeline of nodes:
#
#   extract ─► verify_entity ─► match_identity ─► screen ─► decide
#
# Each node does one job, records what it checked into a shared `trace`, and
# appends PASS/WARN/FAIL items to `checks`. The LLM is used for the hard parts
# (reading the deed, writing the final recommendation); the checks themselves
# are deterministic so the same input always grades the same way.

class VerifyState(TypedDict):
    entity: dict            # the extracted deed facts
    id_docs: list           # uploaded ID documents
    trace: list             # step-by-step log for the UI
    checks: list            # accumulated KYC checklist items
    kyc: dict               # final verdict


def _log(state: VerifyState, step: str, args: dict, output: str):
    state["trace"].append({"type": "call", "tool": step, "args": args})
    state["trace"].append({"type": "result", "tool": step, "output": output})


def _add(state: VerifyState, item: str, status: str, detail: str):
    state["checks"].append({"item": item, "status": status, "detail": detail})


def _people(entity: dict) -> list:
    """People with DOBs; fall back to bare member names if the model gave none."""
    people = entity.get("people") or []
    if not people:
        people = [{"name": m, "dob": None} for m in entity.get("members", [])]
    return people


def _assign_ids(people: list, id_docs: list) -> dict:
    """Pair each deed person to at most ONE uploaded ID (1:1), greedily by best
    name score. This stops two same-surname members (e.g. two Blackwoods) from
    both grabbing the same ID — a member with no ID left is reported as missing,
    instead of being falsely compared against someone else's ID.
    Returns {person_index: (id_index, score)} for matched people only."""
    pairs = []
    for pi, p in enumerate(people):
        for di, d in enumerate(id_docs):
            pairs.append((_name_score(p.get("name", ""), d.get("full_name", "")), pi, di))
    pairs.sort(reverse=True)  # strongest matches claimed first
    taken_p, taken_d, assigned = set(), set(), {}
    for score, pi, di in pairs:
        if pi in taken_p or di in taken_d:
            continue
        assigned[pi] = (di, score)
        taken_p.add(pi)
        taken_d.add(di)
    return assigned


# ---- Node 1: verify the entity + its ABN ----------------------------------
def node_verify_entity(state: VerifyState) -> VerifyState:
    e = state["entity"]
    abn = e.get("abn")
    rec, key = _abn_lookup(abn)
    if not rec:
        _log(state, "abn_lookup", {"abn": abn}, f"ABN {key or '(empty)'}: NOT FOUND")
        _add(state, f"ABN verification ({abn})", "FAIL",
             "ABN not found on the Australian Business Register.")
        return state
    _log(state, "abn_lookup", {"abn": abn},
         f"status={rec['status']}, registered_name='{rec['entity_name']}'")
    if rec["status"].lower() != "active":
        _add(state, f"ABN status ({abn})", "FAIL",
             f"ABN is {rec['status']} — not a currently valid registered entity.")
        return state
    score = _name_score(e.get("entity_name", ""), rec["entity_name"])
    _log(state, "name_similarity",
         {"deed_name": e.get("entity_name"), "registered_name": rec["entity_name"]},
         f"{score}/100")
    if score >= 70:
        _add(state, "ABN verification", "PASS",
             f"ABN is active and the registered name matches the deed ({score}%).")
    else:
        _add(state, "ABN vs deed name", "WARN",
             f"ABN active, but registered name '{rec['entity_name']}' differs from the deed ({score}%).")
    return state


# ---- Node 2: match each member to an uploaded ID (name + DOB) --------------
def node_match_identity(state: VerifyState) -> VerifyState:
    e, ids = state["entity"], state["id_docs"]
    people = _people(e)
    assigned = _assign_ids(people, ids)

    for pi, p in enumerate(people):
        name, deed_dob = p.get("name", ""), p.get("dob")

        # No ID left for this member → say so clearly (don't compare to someone else's)
        if pi not in assigned:
            _log(state, "name_similarity", {"deed": name, "id": None}, "no matching ID")
            _add(state, f"Identity — {name}", "FAIL",
                 "No ID document was provided for this member — add one ID per member of the deed.")
            continue

        di, score = assigned[pi]
        doc = ids[di]
        _log(state, "name_similarity",
             {"deed": name, "id": doc.get("full_name")}, f"{score}/100")

        # (a) name match
        if score >= 85:
            _add(state, f"Name match — {name}", "PASS",
                 f"Deed name matches ID '{doc['full_name']}' ({score}%).")
        elif score >= 60:
            _add(state, f"Name match — {name}", "WARN",
                 f"Weak match to ID '{doc['full_name']}' ({score}%) — please verify.")
        else:
            _add(state, f"Name match — {name}", "FAIL",
                 f"No ID matches this member; closest was '{doc['full_name']}' ({score}%).")

        # (b) date-of-birth match — only against this member's own assigned ID
        id_dob = doc.get("dob")
        d1, d2 = _parse_date(deed_dob), _parse_date(id_dob)
        _log(state, "date_match", {"deed_dob": deed_dob, "id_dob": id_dob},
             (f"deed={d1}, id={d2}" if d1 and d2 else "unparseable"))
        if not deed_dob:
            _add(state, f"Date of birth — {name}", "WARN",
                 "No date of birth stated in the deed to check against.")
        elif not id_dob:
            _add(state, f"Date of birth — {name}", "WARN",
                 "No date of birth was entered on the uploaded ID.")
        elif d1 is None or d2 is None:
            _add(state, f"Date of birth — {name}", "WARN",
                 f"Could not read a date of birth (deed='{deed_dob}', ID='{id_dob}').")
        elif d1 == d2:
            _add(state, f"Date of birth — {name}", "PASS",
                 f"Deed DOB matches the ID ({d1.isoformat()}).")
        else:
            _add(state, f"Date of birth — {name}", "FAIL",
                 f"Deed DOB {d1.isoformat()} does not match the ID ({d2.isoformat()}).")
    return state


# ---- Node 3: sanctions / PEP screening ------------------------------------
def node_screen(state: VerifyState) -> VerifyState:
    e = state["entity"]
    names = [p.get("name", "") for p in _people(e)]
    if e.get("trustee"):
        names.append(e["trustee"])
    for name in names:
        hit = _sanctions_hit(name)
        _log(state, "sanctions_screen", {"name": name}, "HIT" if hit else "CLEAR")
        _add(state, f"Sanctions / PEP — {name}",
             "FAIL" if hit else "PASS",
             "Appears on the sanctions / PEP watch list." if hit else "No watch-list hit.")
    return state


# ---- Node 4: decide the overall verdict -----------------------------------
DECIDE_SYS = (
    "You are a KYC reviewer. Given a list of completed verification checks, write "
    "ONE short, specific sentence recommending what the human reviewer should do "
    "next. No preamble, no bullet points."
)


def node_decide(state: VerifyState) -> VerifyState:
    statuses = {c["status"] for c in state["checks"]}
    overall = "REJECT" if "FAIL" in statuses else ("REVIEW" if "WARN" in statuses else "APPROVE")
    try:
        summary = get_llm().invoke(
            [("system", DECIDE_SYS),
             ("user", f"Overall: {overall}\nChecks:\n{json.dumps(state['checks'], indent=2)}")]
        ).content.strip()
    except Exception:
        summary = {"APPROVE": "All checks passed — safe to approve.",
                   "REVIEW": "Some checks need a human to review before approval.",
                   "REJECT": "One or more checks failed — do not onboard yet."}[overall]
    state["kyc"] = {"overall": overall, "summary": summary, "checks": state["checks"]}
    return state


# ---- Wire the nodes into a graph ------------------------------------------
_verify = StateGraph(VerifyState)
_verify.add_node("verify_entity", node_verify_entity)
_verify.add_node("match_identity", node_match_identity)
_verify.add_node("screen", node_screen)
_verify.add_node("decide", node_decide)
_verify.add_edge(START, "verify_entity")
_verify.add_edge("verify_entity", "match_identity")
_verify.add_edge("match_identity", "screen")
_verify.add_edge("screen", "decide")
_verify.add_edge("decide", END)
verify_workflow = _verify.compile()


def run_pipeline(deed_text: str, id_docs: list[dict]) -> dict:
    """Extract the deed (LLM), then run the verification workflow."""
    llm = get_llm()

    # Step 1 — extraction (the AI reads the messy deed into clean JSON)
    entity: ExtractedEntity = llm.with_structured_output(ExtractedEntity).invoke(
        [("system", EXTRACT_SYS), ("user", deed_text)]
    )

    # Step 2 — the verification workflow (deterministic checks + LLM verdict)
    final = verify_workflow.invoke({
        "entity": entity.model_dump(),
        "id_docs": id_docs,
        "trace": [],
        "checks": [],
        "kyc": {},
    })

    findings = "\n".join(
        f"- [{c['status']}] {c['item']}: {c['detail']}" for c in final["checks"]
    )

    return {
        "provider": active_provider(),
        "entity": entity.model_dump(),
        "trace": final["trace"],
        "findings": findings,
        "kyc": final["kyc"],
    }
