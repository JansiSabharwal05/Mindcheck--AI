#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ======================================================================
# MindCheck — conversational RAG with differential screening (v2)
# - Vent-first, one-question cadence
# - Auto "screen" after 7 unique prompts (including vent prompts)
# - Theme-aware follow-ups + no-repeat rotation (fixes repetition)
# - Differential: label-specific questions → refined single primary target (non-diagnostic)
# Local only: OpenSearch + e5-base + OpenSearch kNN
# ======================================================================

# ---------- PRE-IMPORT HARDENING (avoid Gradio schema crashes) ----------
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
USE_SHARE = False  # set True only if localhost is blocked

try:
    import gradio_client.utils as _gcu
    _orig_get_type = _gcu.get_type
    def _safe_get_type(schema):
        if isinstance(schema, bool):
            return "boolean" if schema else "false_schema"
        return _orig_get_type(schema)
    _gcu.get_type = _safe_get_type
except Exception:
    pass
# ----------------------------------------------------------------------

import re
from typing import Dict, List, Tuple, Set
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from opensearchpy.helpers import bulk

import gradio as gr

# -----------------------
# CONFIG (EDIT PATH IF NEEDED)
# -----------------------
CSV_PATH    = "D:\mindcheck_ai\Book1.csv"
INDEX       = "mental-health-journal"
TEXT_FIELD  = "clean_text"
LABEL_FIELD = "target"
ID_FIELD    = "id"
EMB_FIELD   = "embedding"   # knn_vector field

LABELS      = ["adhd", "depression", "ocd", "ptsd", "aspergers"]
DOMAINS     = ["sleep","focus","mood","anxiety","intrusive","rituals","sensory","energy","appetite","social"]

# Behavior knobs
VENT_MAX_TURNS       = 3
TIP_MIN_TURN_GAP     = 3
MAX_DOCS             = 10_000
SUMMARY_MIN_Q        = 7        # auto-screen after ~7 prompts
DIFF_TOP_N           = 3
DIFF_TOTAL_Q         = 6        # targeted questions before auto-refine
PRIMARY_MARGIN       = 0.12
NO_REPEAT_WINDOW     = 5        # do not re-use the same prompt within last N prompt-uses

# -----------------------
# OpenSearch + Data
# -----------------------
OS = OpenSearch(
    hosts=[{"host": "localhost", "port": 9200, "scheme": "http"}],
    use_ssl=False, verify_certs=False, timeout=60, max_retries=5, retry_on_timeout=True
)
assert OS.ping(), "OpenSearch not reachable at http://localhost:9200"

# -----------------------
# Embeddings
# -----------------------
ENC = SentenceTransformer("intfloat/e5-base")
EMB_DIM = ENC.get_sentence_embedding_dimension()

def encode_query(text: str):
    return ENC.encode(["query: " + str(text)], normalize_embeddings=True)[0].tolist()

def encode_passages(texts: List[str], batch_size: int = 256) -> List[List[float]]:
    out = []
    for i in range(0, len(texts), batch_size):
        batch = ["passage: " + t for t in texts[i:i+batch_size]]
        vecs = ENC.encode(batch, normalize_embeddings=True, convert_to_numpy=True)
        out.extend(vecs.tolist())
    return out

def ensure_index_and_data():
    mapping = {
        "settings": {"index": {"knn": True}},
        "mappings": {
            "properties": {
                ID_FIELD:   {"type": "keyword"},
                TEXT_FIELD: {"type": "text"},
                LABEL_FIELD:{"type": "keyword"},
                EMB_FIELD:  {
                    "type": "knn_vector",
                    "dimension": EMB_DIM,
                    "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "nmslib"}
                },
            }
        },
    }
    if not OS.indices.exists(index=INDEX):
        OS.indices.create(index=INDEX, body=mapping)
    try:
        cnt = OS.count(index=INDEX).get("count", 0)
    except Exception:
        cnt = 0
    if cnt > 0:
        print(f"Index '{INDEX}' already has {cnt} docs. Skipping ingestion.")
        return

    DF = pd.read_csv(CSV_PATH)
    if ID_FIELD not in DF.columns:
        DF[ID_FIELD] = [f"doc-{i}" for i in range(len(DF))]
    DF = DF[[ID_FIELD, TEXT_FIELD, LABEL_FIELD]].copy()
    DF = DF[DF[TEXT_FIELD].notna()].reset_index(drop=True)
    if MAX_DOCS is not None:
        DF = DF.head(MAX_DOCS).copy()

    print("Encoding passages…")
    vecs = encode_passages(DF[TEXT_FIELD].astype(str).tolist(), batch_size=256)

    print("Bulk indexing into OpenSearch…")
    def gen_actions():
        for i, row in DF.iterrows():
            yield {
                "_index": INDEX,
                "_id": row[ID_FIELD],
                "_source": {
                    ID_FIELD: row[ID_FIELD],
                    TEXT_FIELD: str(row[TEXT_FIELD]),
                    LABEL_FIELD: str(row[LABEL_FIELD]).lower(),
                    EMB_FIELD: vecs[i],
                },
            }
    bulk(OS, gen_actions(), chunk_size=1000, request_timeout=120)
    OS.indices.refresh(index=INDEX)
    final_cnt = OS.count(index=INDEX).get("count", 0)
    print(f"Done. Indexed {final_cnt} documents into '{INDEX}'.")

ensure_index_and_data()

# -----------------------
# Retrieval (internal only)
# -----------------------
def hybrid_search(query_text: str, size: int = 48):
    qvec = encode_query(query_text)
    body = {
        "size": size,
        "_source": [TEXT_FIELD, LABEL_FIELD],
        "query": {
            "bool": {
                "should": [
                    {"knn": {EMB_FIELD: {"vector": qvec, "k": size, "boost": 1.0}}},
                    {"match": {TEXT_FIELD: {"query": query_text, "boost": 0.6}}}
                ],
                "minimum_should_match": 1
            }
        }
    }
    r = OS.search(index=INDEX, body=body)
    out = []
    for h in r.get("hits", {}).get("hits", []):
        src = h.get("_source", {}) or {}
        out.append({
            "score": float(h.get("_score", 0.0)),
            "text":  src.get(TEXT_FIELD, "") or "",
            "label": (src.get(LABEL_FIELD, "") or "").lower()
        })
    return out

def label_strength(notes_text: str) -> Dict[str, float]:
    hits = hybrid_search(notes_text, size=48)
    agg: Dict[str, List[float]] = {lab: [] for lab in LABELS}
    for h in hits:
        if h["label"] in agg:
            agg[h["label"]].append(h["score"])
    raw = {lab: (float(np.mean(sorted(v, reverse=True)[:8])) if v else 0.0) for lab, v in agg.items()}
    mx = max(raw.values()) if raw else 0.0
    if mx <= 0: return {}
    return {k: (v / mx) for k, v in raw.items() if v > 0}

# -----------------------
# Conversation logic
# -----------------------
GREET_RE    = re.compile(r"^\s*(hi|hello|hey|yo|hola|namaste)\b[!. ]*$", re.I)
CRISIS_RE   = re.compile(r"\b(kill myself|suicide|suicidal|end my life|self[- ]?harm|no reason to live|want to die)\b", re.I)
NEGATIVE_RE = re.compile(r"\b(nothing works|not working|tried everything|doesn.?t help|not helping|still the same)\b", re.I)
LOSS_RE     = re.compile(r"\b(bereav|grief|grieving|passed away|lost (?:my|our)|death|funeral)\b", re.I)
QUESTION_RE = re.compile(r"\?\s*$")
QWORDS_RE   = re.compile(r"^\s*(what|why|how|which|where|when|is|are|am|do|does|did|can|could|should|would|mean|means)\b", re.I)

COMMANDS_RE = {
    "notes":  re.compile(r"^(?:/notes|notes|coach notes)\.?$", re.I),
    "ask":    re.compile(r"^\s*(ask|okay[, ]*ask|go ahead|question[s]?)\s*$", re.I),
    "vent":   re.compile(r"^\s*(vent|just talk|i want to vent)\s*$", re.I),
    "tip":    re.compile(r"^\s*(tip|tiny step|help me with a step)\s*$", re.I),
    "screen": re.compile(r"^\s*(screen|summary|signs)\s*$", re.I),
    "refine": re.compile(r"^\s*(refine|final|decide|pick one)\s*$", re.I),
    "pause":  re.compile(r"^\s*(pause|hold|stop questions)\s*$", re.I),
}

DOMAIN_KEYWORDS = {
    "sleep": ["sleep","insomnia","awake","night","3am","nap","wake"],
    "focus": ["focus","concentrat","procrastinat","start","stuck","study","studying","assignments","work"],
    "mood": ["sad","low","empty","anhedonia","worthless","hopeless","down","depressed","blue","numb","heavy","exhausted","tired"],
    "anxiety": ["anxious","anxiety","panic","worry","racing thoughts","on edge","tense","restless","what if"],
    "intrusive": ["intrusive","flashback","nightmare"],
    "rituals": ["check","washing","ritual","just right","symmetry","compulsion","obsess","re-reading","re-writing"],
    "sensory": ["noise","light","overstimulated","sensory","crowds","textures"],
    "energy": ["energy","exhausted","fatigued","tired","drained","burnt"],
    "appetite": ["appetite","weight","eating","hungry","food","meal","lost"],
    "social": ["alone","lonely","crowd","friend","family","people","talking","support"],
}

EMPATHY_BANK = [
    "Thanks for sharing that.",
    "I’m really hearing how heavy this feels.",
    "That’s a lot to carry — I’m here with you.",
    "You’ve clearly been trying hard — that matters.",
]

# Varied vent prompts (expanded)
VENT_PROMPTS = [
    "If you’d like, take your time and just tell me the story in your own words.",
    "What feels most important for me to understand about what you’re going through?",
    "I’m here — want to share a bit more about what’s been hardest today?",
    "What’s one moment from this week that really captured how this felt?",
    "What’s been the loneliest part of this lately?",
    "If you could change one thing about today, what would it be?",
    "What have you been holding in that you haven’t said out loud yet?",
    "What do you wish people around you understood better right now?",
]

# Fallbacks (NO repeats in short window)
VARIED_FALLBACKS = [
    "What else feels important for me to know?",
    "If we zoom in on today, what part hit you the hardest?",
    "What do you wish had gone differently this week?",
    "What tends to make the tough moments even a little easier?",
    "Is there a time of day this feels easier or worse?",
    "If there’s one small thing I could understand better, what would it be?",
    "What’s something you haven’t told anyone about this?",
]

# Domain Qs
Q_BANK = {
    "sleep": [
        "What’s your usual bedtime and wake time, and does it change much across the week?",
        "When you’re awake at night, what’s usually on your mind?",
        "Do worries or racing thoughts keep you up?",
        "If you wake in the night, what helps you settle even a little?",
        "What have you already tried for sleep, and what helped even 10%?",
        "On better-sleep days, what’s different in the evening or daytime?"
    ],
    "focus": [
        "What kinds of tasks get stuck most for you right now?",
        "What usually pulls your attention away — notifications, noise, or thoughts?",
        "Do starts feel easier when the task is interesting compared to routine work?",
        "What have you already tried to get started? What helped even a bit?",
        "On days after short sleep, how is your focus compared to decent-sleep days?"
    ],
    "mood": [
        "What part of this feels heaviest to carry at the moment?",
        "What tends to lift your mood even slightly — music, art, sunlight, movement?",
        "Have there been any changes in sleep, appetite, or energy lately?",
        "Is there anything specific weighing on you that we haven’t talked about yet?",
        "When you feel low, what thoughts show up most often?"
    ],
    "anxiety": [
        "When it spikes, what shows up first — thoughts, body sensations, or both?",
        "Do worries feel like a chain of ‘what-ifs’? What’s a recent one?",
        "What helps your body settle, even a little?",
        "Are there places or tasks you’ve been avoiding to keep anxiety down?"
    ],
}

TINY_STEPS = {
    "sleep": [
        "Try a steady wake time for the next 3 days.",
        "If not sleepy after ~20 min in bed, switch to a dim, quiet activity; return when sleepy.",
        "Lower light and screens ~45 min before bed."
    ],
    "anxiety": [
        "Exhale-long breathing: in 4s, hold 2s, out 6–8s × 5.",
        "Name 3 things you see, 2 you feel, 1 sound — quick grounding.",
        "Jot a short ‘for tomorrow’ worry list."
    ],
    "focus": [
        "Set a 10-minute timer and start the tiniest step.",
        "Lay out the first 60 seconds (open doc, title line).",
        "Try 10 on / 3 off × 3 rounds."
    ],
    "mood": [
        "Do one pleasant 5-minute thing (music, art, sunlight).",
        "Step outside for a brief walk.",
        "Send yourself a kind text you’d send a friend."
    ],
}

# Target-specific differential questions
DIFF_Q = {
    "adhd": [
        "Since childhood or teens, did you often lose things, forget steps, or find it hard to stay seated?",
        "Do you notice “interest-based attention” — laser focus on some things, stuck on routine starts?",
        "How often are you late or underestimate time (time-blindness)?",
        "Do reminders/planners help for a bit and then fade out?",
    ],
    "depression": [
        "Have most days been low or flat for 2+ weeks?",
        "Any loss of interest/pleasure in things you usually enjoy?",
        "Changes in appetite/weight or sleep (early waking or oversleeping)?",
        "Do mornings feel heavier than evenings?",
    ],
    "ocd": [
        "Do unwanted thoughts/images create doubt or discomfort you try to neutralize?",
        "Any repetitive actions (checking, washing, re-reading) that feel hard to resist?",
        "Do these take 1+ hour/day or cause you to avoid situations?",
        "When you delay a ritual briefly, how does the anxiety change?",
    ],
    "ptsd": [
        "Was there a specific event or period that felt traumatic or overwhelming?",
        "Any intrusive memories, nightmares, or sudden “on edge” moments tied to reminders?",
        "Do you avoid places/thoughts that trigger those reminders?",
        "Sleep startles or hypervigilance (easily startled, scanning rooms)?",
    ],
    "aspergers": [
        "Since childhood, any differences in social cues (eye contact, sarcasm, small talk)?",
        "Do sensory inputs (noise, light, textures) drain you or lead to shutdowns?",
        "Do routines/structure help a lot; do changes feel stressful?",
        "Any intense interests you dive into deeply for long periods?",
    ],
}

# -----------------------
# Theme extraction for varied follow-ups
# -----------------------
THEME_PATTERNS: Dict[str, List[str]] = {
    "loss": ["break up","breakup","passed away","funeral","lost","loss","grief","grieving"],
    "isolation": ["alone","no one","nobody","isolated","left me","left behind"],
    "appetite": ["appetite","eating","food","meal","hungry","weight"],
    "sleep": ["sleep","insomnia","awake","night","3am","wake","schedule"],
    "energy": ["tired","exhausted","fatigued","low energy","drained","burnt"],
    "rumination": ["think back","looking back","signs","overthink","what if","replay","ruminat"],
    "friendship": ["friend","friends","best friend","school","college","bitching","backbiting"],
    "relationship": ["boyfriend","girlfriend","ex","partner","relationship"],
}

THEME_FOLLOWUPS: Dict[str, List[str]] = {
    "loss": [
        "How are those waves of loss showing up day to day?",
        "What helps even a little when the memories spike?"
    ],
    "isolation": [
        "When you feel alone, who feels even a bit safe to reach out to?",
        "Are there moments you feel slightly less alone — even small ones?"
    ],
    "appetite": [
        "What’s changed with food lately — fewer meals, smaller portions, or no appetite?",
        "Is there any time of day eating feels a bit easier?"
    ],
    "sleep": [
        "If you wake in the night, what usually wakes you — thoughts, body, or noise?",
        "On nights you fall asleep earlier, what’s different beforehand?"
    ],
    "energy": [
        "When in the day is your energy least-worst, even a little?",
        "Have brief walks or sunlight changed your energy at all?"
    ],
    "rumination": [
        "When the mind replays things, what’s the loop like?",
        "Have you tried parking worries on paper for tomorrow?"
    ],
    "friendship": [
        "Which part of the friendship changes stung the most?",
        "What did you need from them that you didn’t get?"
    ],
    "relationship": [
        "What’s the heaviest part of the breakup to carry right now?",
        "What do you wish you could tell your past self about it?"
    ],
}

def extract_themes(msg: str) -> List[str]:
    t = (msg or "").lower()
    hits = []
    for theme, keys in THEME_PATTERNS.items():
        if any(k in t for k in keys):
            hits.append(theme)
    # stable ordering: prioritize more clinical-impact themes first
    priority = ["loss","sleep","energy","appetite","isolation","rumination","friendship","relationship"]
    return [th for th in priority if th in hits]

# -----------------------
# Empathy & State
# -----------------------
def empathic_reflection(text: str, turn: int) -> str:
    t = (text or "").lower()
    if GREET_RE.match(text or ""):
        return "Hi — I’m really glad you reached out."
    if "sleep" in t:
        return "Broken sleep can make everything feel heavier."
    if "focus" in t:
        return "Getting started when you’re drained is genuinely hard."
    if "anxiety" in t or "panic" in t or "worry" in t:
        return "Feeling on edge can wear you down — I’m here with you."
    if "alone" in t or "lonely" in t:
        return "Feeling alone can be really heavy — I’m here with you."
    if NEGATIVE_RE.search(t):
        return "You’ve clearly been trying — that persistence matters."
    return EMPATHY_BANK[turn % len(EMPATHY_BANK)]

def init_state():
    return {
        "turns": 0,
        "messages": [],
        "slots": {k: {"active": False} for k in DOMAINS},
        "vent_mode": True,
        "vent_turns_left": VENT_MAX_TURNS,
        "current_domain": None,
        "lock_until_turn": 0,

        "asked_per_domain": {d: set() for d in Q_BANK},
        "asked_vent": set(),
        "asked_fallbacks": set(),
        "recent_qs": [],               # sliding window of last prompts to avoid repeats
        "last_tip_turn": -999,
        "last_tip_domain": None,

        "q_count": 0,                  # counts all unique prompts/questions
        "did_screen": False,

        # theme follow-ups tracking
        "theme_q_used": set(),         # e.g., "sleep#0", "loss#1"

        # differential
        "diff_mode": False,
        "diff_candidates": [],
        "diff_asked": {},
        "diff_total": 0,
    }

# -----------------------
# Helpers to avoid repetition
# -----------------------
def register_prompt(state, prompt: str):
    state["recent_qs"].append(prompt)
    if len(state["recent_qs"]) > NO_REPEAT_WINDOW:
        state["recent_qs"] = state["recent_qs"][-NO_REPEAT_WINDOW:]

def is_recent(state, prompt: str) -> bool:
    return prompt in state.get("recent_qs", [])

def next_nonrepeating_from(state, pool: List[str], used_set: Set[str]) -> str:
    for p in pool:
        key = p.strip()
        if key not in used_set and not is_recent(state, key):
            used_set.add(key)
            state["q_count"] += 1
            register_prompt(state, key)
            return key
    # everything is used; pick the least-recent (rotate)
    for p in pool:
        key = p.strip()
        if not is_recent(state, key):
            state["q_count"] += 1
            register_prompt(state, key)
            return key
    # absolute fallback
    key = pool[0].strip()
    state["q_count"] += 1
    register_prompt(state, key)
    return key

# Domain & vent question selection
def next_unique_question(state, domain: str) -> str:
    asked = state["asked_per_domain"].setdefault(domain, set())
    for q in Q_BANK.get(domain, []):
        if q not in asked and not is_recent(state, q):
            asked.add(q)
            state["q_count"] += 1
            register_prompt(state, q)
            return q
    # try theme-aware next
    theme_q = next_theme_followup(state)
    if theme_q:
        return theme_q
    # varied fallback
    q = next_nonrepeating_from(state, VARIED_FALLBACKS, state["asked_fallbacks"])
    return q

def next_vent_prompt(state) -> str:
    q = next_nonrepeating_from(state, VENT_PROMPTS, state["asked_vent"])
    return q

# Theme-aware follow-ups
def next_theme_followup(state) -> str | None:
    if not state["messages"]:
        return None
    themes = extract_themes(state["messages"][-1])
    for th in themes:
        bank = THEME_FOLLOWUPS.get(th, [])
        for i, q in enumerate(bank):
            key = f"{th}#{i}"
            if key not in state["theme_q_used"] and not is_recent(state, q):
                state["theme_q_used"].add(key)
                state["q_count"] += 1
                register_prompt(state, q)
                return q
    return None

# Slot & domain helpers
def update_slots_from_text(text: str, slots: Dict[str, Dict]):
    t = text.lower()
    def any_in(words): return any(w in t for w in words)
    for dom, keys in DOMAIN_KEYWORDS.items():
        if any_in(keys): slots[dom]["active"]=True
    return slots

def infer_explicit_domain_from_text(text: str) -> str | None:
    t = (text or "").lower()
    hits = []
    for dom, keys in DOMAIN_KEYWORDS.items():
        if any(k in t for k in keys):
            hits.append(dom)
    if len(hits) == 1:
        return hits[0]
    return None

def lock_domain(state, domain: str, lock_turns: int = 3):
    state["current_domain"] = domain
    state["lock_until_turn"] = state["turns"] + lock_turns

def current_domain_or(state, fallback: str) -> str:
    if state.get("current_domain") and state["turns"] <= state.get("lock_until_turn", 0):
        return state["current_domain"]
    return fallback

def choose_domain_from_slots(state) -> str:
    recent = " ".join(state["messages"][-3:]).lower()
    if LOSS_RE.search(recent): return "mood"
    priority = ["sleep","anxiety","focus","mood","intrusive","rituals","sensory","energy","appetite","social"]
    for d in priority:
        if state["slots"][d]["active"]:
            return d
    return "mood"

# Tiny steps
def tiny_step_for(domain: str, state) -> str:
    if state["turns"] - state["last_tip_turn"] < TIP_MIN_TURN_GAP: return ""
    if domain not in TINY_STEPS: return ""
    if state.get("last_tip_domain") == domain: return ""
    msg = "Want a tiny step to try?\n" + "\n".join(f"• {x}" for x in TINY_STEPS[domain][:3])
    state["last_tip_turn"] = state["turns"]
    state["last_tip_domain"] = domain
    return msg

# Notes & summaries
PRETTY = {
    "adhd": "attention/activation pattern",
    "depression": "low mood/energy pattern",
    "ocd": "checking/doubt loop",
    "ptsd": "trauma-linked reminders",
    "aspergers": "sensory/social processing differences",
}

def _band(v: float) -> str:
    if v >= 0.75: return "very likely"
    if v >= 0.55: return "likely"
    return "possible"

def build_private_notes(state) -> str:
    lines = ["_Coach notes (topics we’re exploring — **not** a diagnosis):_"]
    for dom, asked in state["asked_per_domain"].items():
        if asked:
            lines.append(f"• {dom}: {min(len(asked),5)} questions asked; exploring patterns.")
    if state["asked_vent"]:
        lines.append(f"• venting: {len(state['asked_vent'])} prompts")
    if state["theme_q_used"]:
        lines.append(f"• theme follow-ups used: {len(state['theme_q_used'])}")
    if state["diff_mode"] and state["diff_candidates"]:
        cands = ", ".join(state["diff_candidates"])
        lines.append(f"• differential round on: {cands}")
    lines.append("\n_Exploration notes only — not medical advice or diagnosis._")
    return "\n".join(lines)

def build_screen_summary(state, mention_next=True, strengths=None) -> str:
    context = " ".join(state["messages"][-12:])
    strengths = strengths or label_strength(context)
    if not strengths:
        return ("I don’t have enough signal yet to compare against the dataset targets.\n"
                "We can keep exploring, or you can type **ask** for guided questions.")
    ranked = sorted(strengths.items(), key=lambda x: x[1], reverse=True)[:DIFF_TOP_N]
    lines = []
    lines.append("**You show signs consistent with these dataset targets** *(supportive info — not a diagnosis):*")
    for lab, v in ranked:
        strength = int(round(v * 100))
        lines.append(f"• **{lab}** — {_band(v)} *(strength ~{strength}/100)* — {PRETTY.get(lab, lab)}")
    lines.append(f"\n*Dataset targets indicated:* **{', '.join(l for l,_ in ranked)}**.")
    lines.append("\nThis is not a medical diagnosis. If things feel hard, a clinician can help you make sense of this.")
    if mention_next and len(ranked) >= 2:
        lines.append("\nIf you’d like, I can ask a few **target-specific questions** to differentiate. *(say **refine** anytime)*")
    return "\n".join(lines)

def start_differential(state, strengths=None):
    context = " ".join(state["messages"][-12:])
    strengths = strengths or label_strength(context)
    if not strengths: return
    ranked = [lab for lab,_ in sorted(strengths.items(), key=lambda x: x[1], reverse=True)[:DIFF_TOP_N]]
    if len(ranked) >= 2:
        state["diff_mode"] = True
        state["diff_candidates"] = ranked
        state["diff_asked"] = {lab: 0 for lab in ranked}
        state["diff_total"] = 0

def diff_next_question(state) -> str | None:
    if not state["diff_mode"] or not state["diff_candidates"]:
        return None
    label = min(state["diff_candidates"], key=lambda l: state["diff_asked"].get(l,0))
    bank = DIFF_Q.get(label, [])
    idx = state["diff_asked"].get(label, 0)
    if idx >= len(bank):
        # try others
        for lab in state["diff_candidates"]:
            if state["diff_asked"].get(lab,0) < len(DIFF_Q.get(lab,[])):
                label = lab
                idx = state["diff_asked"][lab]
                break
        else:
            return None
    q = bank[idx]
    state["diff_asked"][label] = idx + 1
    state["diff_total"] += 1
    register_prompt(state, q)
    return f"(to check **{label}**) {q}"

def build_refined_summary(state) -> str:
    context = " ".join(state["messages"][-16:])
    strengths = label_strength(context)
    if not strengths:
        return "Not enough additional signal yet — we can keep going or try later."
    ranked = sorted(strengths.items(), key=lambda x: x[1], reverse=True)
    top_lab, top_v = ranked[0]
    sec_lab, sec_v = (ranked[1] if len(ranked) > 1 else (None, 0.0))
    lines = []
    lines.append("**Primary dataset target indicated (non-diagnostic):**")
    lines.append(f"• **{top_lab}** — {_band(top_v)} *(~{int(round(top_v*100))}/100)* — {PRETTY.get(top_lab, top_lab)}")
    if sec_lab:
        margin = top_v - sec_v
        if margin < PRIMARY_MARGIN:
            lines.append(f"\n**Note:** signals are close between **{top_lab}** and **{sec_lab}** "
                         f"(margin ~{int(round(margin*100))}/100).")
        else:
            lines.append(f"\nSecondary signals (lower): {sec_lab} *(~{int(round(sec_v*100))}/100)*.")
    lines.append("\nThis isn’t a medical diagnosis. A clinician can help confirm and plan next steps.")
    return "\n".join(lines)

# -----------------------
# Chat loop
# -----------------------
def init_chat_state():
    s = init_state()
    m = [{
        "role": "assistant",
        "content": ("Hi — I’m really glad you reached out. We can just talk, or I can ask gentle questions. "
                    "What’s been hardest lately?\n"
                    "*(say **ask** for guided questions, **screen** for a signs summary, **refine** to pick one, "
                    "or **pause** to slow down)*")
    }]
    return s, m

def is_user_question(msg: str) -> bool:
    return bool(QUESTION_RE.search(msg)) or bool(QWORDS_RE.search(msg))

def chat_step(state, history, user_msg):
    msg = (user_msg or "").strip()
    if not msg:
        return state, history, ""

    # Commands (immediate)
    if COMMANDS_RE["notes"].match(msg):
        history.append({"role":"user","content":msg})
        history.append({"role":"assistant","content":build_private_notes(state)})
        return state, history, ""

    if COMMANDS_RE["pause"].match(msg):
        state["vent_mode"] = True
        state["vent_turns_left"] = max(state["vent_turns_left"], 2)
        history.append({"role":"user","content":msg})
        history.append({"role":"assistant","content":"Okay — we can slow down. Share anything that feels safe, in your own time."})
        return state, history, ""

    if COMMANDS_RE["screen"].match(msg):
        history.append({"role":"user","content":msg})
        strengths = label_strength(" ".join(state["messages"][-12:]))
        summary = build_screen_summary(state, mention_next=True, strengths=strengths)
        history.append({"role":"assistant","content":summary})
        state["did_screen"] = True
        start_differential(state, strengths=strengths)
        return state, history, ""

    if COMMANDS_RE["refine"].match(msg):
        history.append({"role":"user","content":msg})
        if not state["diff_mode"]:
            start_differential(state)
        refined = build_refined_summary(state)
        history.append({"role":"assistant","content":refined})
        return state, history, ""

    if COMMANDS_RE["ask"].match(msg):
        state["vent_mode"] = False
    if COMMANDS_RE["vent"].match(msg):
        state["vent_mode"] = True
        state["vent_turns_left"] = max(state["vent_turns_left"], 2)
    ask_for_tip = bool(COMMANDS_RE["tip"].match(msg))

    # record user message
    history.append({"role": "user", "content": msg})
    state["turns"] += 1
    state["messages"].append(msg)

    # Safety first
    if CRISIS_RE.search(msg):
        crisis = ("Thanks for telling me. Your safety matters most.\n\n"
                  "If you feel at risk or in immediate danger, please call 9152987821 (iCall, India) or 104 (emergency services). "
                  "I can keep talking while you get help.")
        history.append({"role":"assistant","content":crisis})
        return state, history, ""

    # Update slots & domain lock
    state["slots"] = update_slots_from_text(msg, state["slots"])
    explicit = infer_explicit_domain_from_text(msg)
    if explicit:
        lock_domain(state, explicit, lock_turns=3)
        state["vent_mode"] = False

    empathy = empathic_reflection(msg, state["turns"])

    # Differential mode takes priority
    if state["diff_mode"]:
        q = diff_next_question(state)
        if q is None or state["diff_total"] >= DIFF_TOTAL_Q:
            refined = build_refined_summary(state)
            history.append({"role":"assistant","content":refined})
            state["diff_mode"] = False
            return state, history, ""
        out = f"{empathy}\n\n{q}"
        history.append({"role":"assistant","content":out})
        return state, history, ""

    # Vent-first (counts toward the 7)
    if state["vent_mode"] and state["vent_turns_left"] > 0:
        state["vent_turns_left"] -= 1
        prompt = next_vent_prompt(state)  # increments q_count + registers
        out = (f"{empathy}\n\n{prompt}\n\n"
               "*(say **ask** for guided questions, **screen** for a signs summary, **refine** to pick one, or **pause** to slow down)*")
        # auto-screen if threshold reached
        if (not state["did_screen"]) and state["q_count"] >= SUMMARY_MIN_Q:
            strengths = label_strength(" ".join(state["messages"][-12:]))
            out += "\n\n" + build_screen_summary(state, strengths=strengths)
            state["did_screen"] = True
            start_differential(state, strengths=strengths)
        history.append({"role":"assistant","content":out})
        return state, history, ""

    # If user asks a question → clarify & ask one guided Q
    if is_user_question(msg):
        dom = current_domain_or(state, choose_domain_from_slots(state))
        clar = {
            "sleep":"I’m asking so we can tell apart routine patterns, worry-driven wakefulness, or other factors.",
            "focus":"I’m exploring whether starts are hard due to activation, distraction, sleep debt, or stress.",
            "mood":"I’m trying to understand what’s weighing on you and what’s shifted in energy, sleep, or support.",
            "anxiety":"I’m mapping how worries and body cues show up so we can find what calms your system fastest.",
        }.get(dom, "I’m asking to understand your pattern so ideas can fit you better.")
        follow = next_unique_question(state, dom)
        out = f"{empathy}\n\n{clar}\n\n{follow}"
        if ask_for_tip:
            tip = tiny_step_for(dom, state)
            if tip: out += "\n\n" + tip
        if (not state["did_screen"]) and state["q_count"] >= SUMMARY_MIN_Q:
            strengths = label_strength(" ".join(state["messages"][-12:]))
            out += "\n\n" + build_screen_summary(state, strengths=strengths)
            state["did_screen"] = True
            start_differential(state, strengths=strengths)
        history.append({"role":"assistant","content":out})
        return state, history, ""

    # Grief-aware pivot
    if LOSS_RE.search(msg):
        lock_domain(state, "mood", lock_turns=3)
        q = next_unique_question(state, "mood")
        out = (f"{empathy}\n\nI’m really sorry for your loss. That’s a lot to carry.\n"
               "When someone close passes away, sleep, focus, and energy can all shift.\n"
               f"{q}")
        if (not state["did_screen"]) and state["q_count"] >= SUMMARY_MIN_Q:
            strengths = label_strength(" ".join(state["messages"][-12:]))
            out += "\n\n" + build_screen_summary(state, strengths=strengths)
            state["did_screen"] = True
            start_differential(state, strengths=strengths)
        history.append({"role":"assistant","content":out})
        return state, history, ""

    # “Not helping” → deepen in current domain
    if NEGATIVE_RE.search(msg):
        dom = current_domain_or(state, choose_domain_from_slots(state))
        q = next_unique_question(state, dom)
        out = f"{empathy}\n\nLet’s sort through it steadily.\n{q}"
        if ask_for_tip:
            tip = tiny_step_for(dom, state)
            if tip: out += "\n\n" + tip
        if (not state["did_screen"]) and state["q_count"] >= SUMMARY_MIN_Q:
            strengths = label_strength(" ".join(state["messages"][-12:]))
            out += "\n\n" + build_screen_summary(state, strengths=strengths)
            state["did_screen"] = True
            start_differential(state, strengths=strengths)
        history.append({"role":"assistant","content":out})
        return state, history, ""

    # Normal guided path — one question per turn, with theme-aware backup
    dom = current_domain_or(state, choose_domain_from_slots(state))
    lock_domain(state, dom, lock_turns=2)
    q = next_unique_question(state, dom)  # handles theme & varied fallback and registers
    out = f"{empathy}\n\n{q}"
    if ask_for_tip:
        tip = tiny_step_for(dom, state)
        if tip: out += "\n\n" + tip
    if (not state["did_screen"]) and state["q_count"] >= SUMMARY_MIN_Q:
        strengths = label_strength(" ".join(state["messages"][-12:]))
        out += "\n\n" + build_screen_summary(state, strengths=strengths)
        state["did_screen"] = True
        start_differential(state, strengths=strengths)
    history.append({"role":"assistant","content":out})
    return state, history, ""

# -----------------------
# UI
# -----------------------
with gr.Blocks(title="MindCheck — a supportive place to talk", analytics_enabled=False) as demo:
    gr.Markdown(
        "### 🌱 MindCheck — a supportive place to talk\n"
        "_(no diagnoses during chat; I’ll share **signs consistent with dataset targets** and then refine)_"
    )

    init_s, init_m = init_chat_state()
    state_var = gr.State(init_s)
    chat = gr.Chatbot(label="Chat", height=520, type="messages", value=init_m)
    user_in = gr.Textbox(label="You", placeholder="Say hi, or just vent…", lines=3)
    send = gr.Button("Send", variant="primary")

    def _chat_step(state, history, user_msg):
        state, history, _ = chat_step(state, history, (user_msg or ""))
        return state, history, gr.update(value="")

    send.click(_chat_step, [state_var, chat, user_in], [state_var, chat, user_in])
    user_in.submit(_chat_step, [state_var, chat, user_in], [state_var, chat, user_in])


