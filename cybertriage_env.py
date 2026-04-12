"""
CyberTriage AI - OpenEnv Environment for Cyber Fraud Complaint Triage

An RL environment where an AI agent learns to classify, triage, and route
cyber fraud complaints. Based on real-world Indian cybercrime data (Rs 22,845
crore stolen in 2024, only 1.4% of complaints convert to FIRs).

The agent must process complaints through a multi-step pipeline:
  1. Classify the complaint into a fraud category
  2. Assess severity and urgency score
  3. Route to the correct law enforcement authority

Ground truth is derived from config-driven rules (keyword taxonomy,
weighted scoring algorithm, routing matrix) — the same system used in
production complaint triage.

Author: Adithya N Murthy & Elwin Gonsalves
Team: Framework Flux
Hackathon: Meta x Scaler OpenEnv Hackathon 2026
"""

import json
import os
import random
import uuid
from typing import Any, Dict, List, Optional

from openenv.core import Action, Environment, Observation, State

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class CyberTriageObservation(Observation):
    """What the agent sees at each step."""
    task_name: str = ""
    complaint_text: str = ""
    amount_inr: float = 0.0
    time_since_hours: float = 0.0
    victim_context: str = ""
    available_categories: List[str] = []
    available_severity_bands: List[str] = []
    available_assignees: List[str] = []
    step_instruction: str = ""
    last_action_error: Optional[str] = None
    feedback: str = ""


class CyberTriageAction(Action):
    """What the agent does."""
    category_id: str = ""
    severity_band: str = ""
    urgency_score: int = -1
    primary_assignee: str = ""
    golden_hour: Optional[bool] = None


class CyberTriageState(State):
    """Internal environment state."""
    task_name: str = ""
    complaint_id: str = ""
    complaint_index: int = 0
    current_phase: str = "idle"  # idle | classify | triage | route | done
    ground_truth: Dict[str, Any] = {}
    agent_answers: Dict[str, Any] = {}
    cumulative_reward: float = 0.0
    max_steps: int = 1
    complaints_order: List[int] = []


# ---------------------------------------------------------------------------
# Config loaders (reused from CyberTriage MCP server)
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(BASE_DIR, "configs")
DATA_DIR = os.path.join(BASE_DIR, "data")


def _load_json(filename: str) -> dict:
    with open(os.path.join(CONFIGS_DIR, filename), "r") as f:
        return json.load(f)


def _load_yaml_simple(filename: str) -> dict:
    """Minimal YAML parser for the taxonomy file (no PyYAML dependency)."""
    with open(os.path.join(CONFIGS_DIR, filename), "r") as f:
        content = f.read()
    categories: list = []
    cur: Optional[dict] = None
    in_kw = False
    for line in content.split("\n"):
        s = line.strip()
        if s.startswith("- id:"):
            if cur:
                categories.append(cur)
            cur = {"id": s.split(":", 1)[1].strip(), "keywords": []}
            in_kw = False
        elif s.startswith("name:") and cur:
            cur["name"] = s.split(":", 1)[1].strip()
        elif s.startswith("risk_score:") and cur:
            cur["risk_score"] = int(s.split(":", 1)[1].strip())
        elif s == "keywords:":
            in_kw = True
        elif s.startswith("- ") and in_kw and cur:
            kw = s[2:].strip()
            if kw and kw != "[]":
                cur["keywords"].append(kw.lower())
        elif not s.startswith("-") and in_kw:
            in_kw = False
    if cur:
        categories.append(cur)
    return {"categories": categories}


TAXONOMY = _load_yaml_simple("category_taxonomy.yaml")
SEVERITY_RULES = _load_json("severity_rules.json")
ROUTING_MATRIX = _load_json("routing_matrix.json")
POLICY_RULES = _load_json("policy_rules.json")

with open(os.path.join(DATA_DIR, "complaints.json"), "r") as _f:
    COMPLAINTS: List[dict] = json.load(_f)

ALL_CATEGORY_IDS = [c["id"] for c in TAXONOMY["categories"]]
ALL_SEVERITY_BANDS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
ALL_ASSIGNEES = sorted({r["primary_assignee"] for r in ROUTING_MATRIX["routes"].values()})

# ---------------------------------------------------------------------------
# Ground-truth computation (mirrors the CyberTriage MCP server logic exactly)
# ---------------------------------------------------------------------------

def _classify(text: str):
    text_lower = text.lower()
    best, best_n, best_kw = None, 0, []
    for cat in TAXONOMY["categories"]:
        matches = [kw for kw in cat["keywords"] if kw in text_lower]
        if len(matches) > best_n:
            best, best_n, best_kw = cat, len(matches), matches
    if best and best_n > 0:
        return best["id"], best["name"], best["risk_score"], best_kw
    return "OTHER", "Other Cybercrime", 40, []


def _urgency_score(amount: float, hours: float, type_risk: int, victim_ctx: str):
    w = SEVERITY_RULES["weights"]
    sat = SEVERITY_RULES["amount_saturation_inr"]
    gh = SEVERITY_RULES["golden_hour_hours"]
    amt_s = min(amount / sat, 1.0) * 100 if amount > 0 else 0
    if hours <= 0:
        time_s = 100
    elif hours <= gh:
        time_s = 100 * (1 - (hours / gh) * 0.5)
    else:
        time_s = max(0, 50 * (0.9 ** ((hours - gh) / 24)))
    type_s = min(type_risk, 100)
    flags = SEVERITY_RULES["victim_flags"]
    v_lower = victim_ctx.lower() if victim_ctx else ""
    has_flag = any(f in v_lower for f in flags)
    vic_s = 100 if has_flag else 30
    raw = w["amount"] * amt_s + w["time_since_hours"] * time_s + w["type_risk"] * type_s + w["victim_priority"] * vic_s
    return int(min(max(raw, 0), 100))


def _severity_band(score: int):
    for band in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        if score >= SEVERITY_RULES["bands"][band]["min_score"]:
            return band
    return "LOW"


def _route(cat_id: str):
    routes = ROUTING_MATRIX["routes"]
    r = routes.get(cat_id, routes["OTHER"])
    return r["primary_assignee"]


def compute_ground_truth(complaint: dict) -> dict:
    """Compute full ground truth for a complaint using config-driven rules."""
    cat_id, _, risk, _ = _classify(complaint["text"])
    score = _urgency_score(complaint["amount_inr"], complaint["time_since_hours"], risk, complaint["victim_context"])
    band = _severity_band(score)
    assignee = _route(cat_id)
    golden = complaint["time_since_hours"] <= SEVERITY_RULES["golden_hour_hours"]
    return {
        "category_id": cat_id,
        "severity_band": band,
        "urgency_score": score,
        "primary_assignee": assignee,
        "golden_hour": golden,
    }


# ---------------------------------------------------------------------------
# Reward functions
# ---------------------------------------------------------------------------

def _reward_classify(action: CyberTriageAction, gt: dict) -> float:
    if action.category_id == gt["category_id"]:
        return 1.0
    # Partial credit: same risk tier (high >=80, med 60-79, low <60)
    agent_risk = next((c["risk_score"] for c in TAXONOMY["categories"] if c["id"] == action.category_id), 0)
    gt_risk = next((c["risk_score"] for c in TAXONOMY["categories"] if c["id"] == gt["category_id"]), 0)
    if abs(agent_risk - gt_risk) <= 10:
        return 0.4
    if abs(agent_risk - gt_risk) <= 20:
        return 0.2
    return 0.0


def _reward_triage(action: CyberTriageAction, gt: dict) -> float:
    r = 0.0
    # Severity band: exact = 0.5, adjacent = 0.2
    bands = ALL_SEVERITY_BANDS
    if action.severity_band == gt["severity_band"]:
        r += 0.5
    elif action.severity_band in bands and gt["severity_band"] in bands:
        diff = abs(bands.index(action.severity_band) - bands.index(gt["severity_band"]))
        if diff == 1:
            r += 0.2
    # Urgency score: closeness (max 0.3)
    if 0 <= action.urgency_score <= 100:
        score_diff = abs(action.urgency_score - gt["urgency_score"])
        r += max(0, 0.3 * (1 - score_diff / 50))
    # Golden hour: exact = 0.2
    if action.golden_hour == gt["golden_hour"]:
        r += 0.2
    return round(min(r, 1.0), 4)


def _reward_full_pipeline(action: CyberTriageAction, gt: dict) -> float:
    r = 0.0
    # Category: 0.3
    if action.category_id == gt["category_id"]:
        r += 0.3
    else:
        agent_risk = next((c["risk_score"] for c in TAXONOMY["categories"] if c["id"] == action.category_id), 0)
        gt_risk = next((c["risk_score"] for c in TAXONOMY["categories"] if c["id"] == gt["category_id"]), 0)
        if abs(agent_risk - gt_risk) <= 10:
            r += 0.15
        elif abs(agent_risk - gt_risk) <= 20:
            r += 0.08
    # Severity band: 0.2
    if action.severity_band == gt["severity_band"]:
        r += 0.2
    elif action.severity_band in ALL_SEVERITY_BANDS and gt["severity_band"] in ALL_SEVERITY_BANDS:
        diff = abs(ALL_SEVERITY_BANDS.index(action.severity_band) - ALL_SEVERITY_BANDS.index(gt["severity_band"]))
        if diff == 1:
            r += 0.1
        elif diff == 2:
            r += 0.04
    # Urgency score: 0.15
    if 0 <= action.urgency_score <= 100:
        score_diff = abs(action.urgency_score - gt["urgency_score"])
        r += max(0, 0.15 * (1 - score_diff / 50))
    # Routing: 0.2 (with partial credit for secondary assignee)
    if action.primary_assignee == gt["primary_assignee"]:
        r += 0.2
    else:
        # Partial credit: check if agent's answer matches the secondary assignee
        routes = ROUTING_MATRIX["routes"]
        route_info = routes.get(gt["category_id"], routes["OTHER"])
        if action.primary_assignee == route_info.get("secondary_assignee", ""):
            r += 0.08
    # Golden hour: 0.15
    if action.golden_hour == gt["golden_hour"]:
        r += 0.15
    return round(min(r, 1.0), 4)


# Penalty for invalid actions
INVALID_ACTION_PENALTY = -0.1

# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------

TASKS = {
    "classify": {
        "description": "Classify a cyber fraud complaint into the correct fraud category (13 categories)",
        "difficulty": "easy",
        "max_steps": 8,
        "num_complaints": 8,
        "reward_fn": _reward_classify,
        "required_fields": ["category_id"],
        "phases": ["classify"],
    },
    "triage": {
        "description": "Assess severity band, urgency score (0-100), and golden hour status of a complaint",
        "difficulty": "medium",
        "max_steps": 10,
        "num_complaints": 10,
        "reward_fn": _reward_triage,
        "required_fields": ["severity_band", "urgency_score", "golden_hour"],
        "phases": ["triage"],
    },
    "full_pipeline": {
        "description": "Complete triage pipeline: classify + assess severity + route to correct law enforcement authority. Includes ambiguous and multi-category complaints.",
        "difficulty": "hard",
        "max_steps": 15,
        "num_complaints": 15,
        "reward_fn": _reward_full_pipeline,
        "required_fields": ["category_id", "severity_band", "urgency_score", "primary_assignee", "golden_hour"],
        "phases": ["full_pipeline"],
    },
}

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class CyberTriageEnv(Environment[CyberTriageAction, CyberTriageObservation, CyberTriageState]):
    """
    OpenEnv environment for cyber fraud complaint triage.

    The agent processes complaints and is scored on how accurately it
    classifies, triages, and routes them compared to the config-driven
    ground truth system.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._state = CyberTriageState()
        self._task_cfg: dict = {}
        self._current_complaint: dict = {}

    # ---- OpenEnv interface ------------------------------------------------

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs) -> CyberTriageObservation:
        task_name = kwargs.get("task", os.environ.get("CYBERTRIAGE_TASK", "classify"))
        if task_name not in TASKS:
            task_name = "classify"
        self._task_cfg = TASKS[task_name]

        rng = random.Random(seed)
        n = self._task_cfg["num_complaints"]
        order = rng.sample(range(len(COMPLAINTS)), min(n, len(COMPLAINTS)))

        self._state = CyberTriageState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_name=task_name,
            complaint_index=0,
            current_phase=self._task_cfg["phases"][0],
            ground_truth={},
            agent_answers={},
            cumulative_reward=0.0,
            max_steps=self._task_cfg["max_steps"],
            complaints_order=order,
        )
        return self._make_observation()

    def step(self, action: CyberTriageAction, timeout_s: Optional[float] = None, **kwargs) -> CyberTriageObservation:
        if self._state.current_phase == "done":
            return CyberTriageObservation(done=True, reward=0.0, feedback="Episode already finished.")

        complaint = COMPLAINTS[self._state.complaints_order[self._state.complaint_index]]
        gt = compute_ground_truth(complaint)
        self._state.ground_truth = gt

        # Validate action
        error = self._validate_action(action)
        if error:
            self._state.step_count += 1
            r = INVALID_ACTION_PENALTY
            self._state.cumulative_reward += r
            if self._state.step_count >= self._state.max_steps:
                self._state.current_phase = "done"
                return CyberTriageObservation(done=True, reward=r, last_action_error=error,
                                              feedback=f"Invalid action: {error}. Episode ended.")
            return self._make_observation(reward=r, error=error)

        # Compute reward
        reward = self._task_cfg["reward_fn"](action, gt)
        self._state.cumulative_reward += reward
        self._state.step_count += 1
        self._state.agent_answers = action.model_dump()

        # Build feedback
        feedback_parts = []
        if action.category_id and action.category_id == gt["category_id"]:
            feedback_parts.append(f"Correct category: {gt['category_id']}")
        elif action.category_id:
            feedback_parts.append(f"Category: expected {gt['category_id']}, got {action.category_id}")
        if action.severity_band and action.severity_band == gt["severity_band"]:
            feedback_parts.append(f"Correct severity: {gt['severity_band']}")
        elif action.severity_band:
            feedback_parts.append(f"Severity: expected {gt['severity_band']}, got {action.severity_band}")
        if action.urgency_score >= 0:
            diff = abs(action.urgency_score - gt["urgency_score"])
            feedback_parts.append(f"Urgency score diff: {diff} (expected {gt['urgency_score']})")
        if action.primary_assignee and action.primary_assignee == gt["primary_assignee"]:
            feedback_parts.append(f"Correct routing: {gt['primary_assignee']}")
        elif action.primary_assignee:
            feedback_parts.append(f"Routing: expected {gt['primary_assignee']}, got {action.primary_assignee}")
        feedback = "; ".join(feedback_parts)

        # Advance to next complaint or finish
        self._state.complaint_index += 1
        if self._state.complaint_index >= len(self._state.complaints_order) or self._state.step_count >= self._state.max_steps:
            self._state.current_phase = "done"
            return CyberTriageObservation(done=True, reward=reward, feedback=feedback)

        return self._make_observation(reward=reward, feedback=feedback)

    @property
    def state(self) -> CyberTriageState:
        return self._state

    def get_metadata(self):
        from openenv.core.env_server.types import EnvironmentMetadata
        return EnvironmentMetadata(
            name="CyberTriageEnv",
            description="Cyber fraud complaint triage environment — classify, score severity, and route complaints",
            version="1.0.0",
        )

    # ---- Helpers ----------------------------------------------------------

    def _make_observation(self, reward: float = 0.0, error: str = None, feedback: str = "") -> CyberTriageObservation:
        if self._state.current_phase == "done":
            return CyberTriageObservation(done=True, reward=reward, feedback=feedback)

        complaint = COMPLAINTS[self._state.complaints_order[self._state.complaint_index]]
        task = self._state.task_name

        instruction = self._build_instruction(task, complaint)

        return CyberTriageObservation(
            done=False,
            reward=reward,
            task_name=task,
            complaint_text=complaint["text"],
            amount_inr=complaint["amount_inr"],
            time_since_hours=complaint["time_since_hours"],
            victim_context=complaint["victim_context"],
            available_categories=ALL_CATEGORY_IDS,
            available_severity_bands=ALL_SEVERITY_BANDS,
            available_assignees=ALL_ASSIGNEES,
            step_instruction=instruction,
            last_action_error=error,
            feedback=feedback,
        )

    def _build_instruction(self, task: str, complaint: dict) -> str:
        if task == "classify":
            return (
                "Classify this cyber fraud complaint into the correct category. "
                "Set category_id to one of the available_categories. "
                "Categories include: DIGITAL_ARREST (impersonation scams), INVESTMENT_FRAUD, "
                "UPI_FRAUD, OTP_SCAM, LOAN_APP, REMOTE_APP, JOB_FRAUD, ROMANCE_SCAM, "
                "ECOMMERCE_FRAUD, LOTTERY_SCAM, SIM_SWAP, SEXTORTION, OTHER."
            )
        elif task == "triage":
            return (
                "Assess the severity of this complaint. Set: "
                "severity_band (CRITICAL/HIGH/MEDIUM/LOW), "
                "urgency_score (0-100, higher=more urgent), "
                "golden_hour (true if within 48 hours of incident). "
                "Scoring factors: amount lost (25%), time since incident (30%), "
                "fraud type risk (25%), victim vulnerability (20%). "
                f"Amount: Rs {complaint['amount_inr']:,.0f}, "
                f"Time: {complaint['time_since_hours']} hours ago, "
                f"Victim: {complaint['victim_context'] or 'no special context'}."
            )
        else:  # full_pipeline
            return (
                "Complete the full triage pipeline for this complaint. Set ALL fields: "
                "category_id, severity_band, urgency_score, primary_assignee, golden_hour. "
                "First classify the fraud type, then assess severity (CRITICAL 80-100, "
                "HIGH 60-79, MEDIUM 40-59, LOW 0-39), then route to the correct authority. "
                "Routing: DIGITAL_ARREST→Cyber Crime Cell, INVESTMENT_FRAUD→Economic Offences Wing, "
                "UPI_FRAUD→Bank Nodal Officer, ECOMMERCE_FRAUD→Consumer Forum, others→Cyber Crime Cell. "
                f"Amount: Rs {complaint['amount_inr']:,.0f}, "
                f"Time: {complaint['time_since_hours']} hours ago, "
                f"Victim: {complaint['victim_context'] or 'no special context'}."
            )

    def _validate_action(self, action: CyberTriageAction) -> Optional[str]:
        task = self._state.task_name
        required = self._task_cfg["required_fields"]
        if "category_id" in required and (not action.category_id or action.category_id not in ALL_CATEGORY_IDS):
            return f"Invalid category_id '{action.category_id}'. Must be one of: {ALL_CATEGORY_IDS}"
        if "severity_band" in required and action.severity_band not in ALL_SEVERITY_BANDS:
            return f"Invalid severity_band '{action.severity_band}'. Must be one of: {ALL_SEVERITY_BANDS}"
        if "urgency_score" in required and not (0 <= action.urgency_score <= 100):
            return f"urgency_score must be 0-100, got {action.urgency_score}"
        if "primary_assignee" in required and not action.primary_assignee:
            return "primary_assignee is required"
        if "golden_hour" in required and action.golden_hour is None:
            return "golden_hour (true/false) is required"
        return None


# ---------------------------------------------------------------------------
# Standalone entry point (for local testing)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from openenv.core.env_server.http_server import create_app
    import uvicorn

    app = create_app(
        CyberTriageEnv,
        CyberTriageAction,
        CyberTriageObservation,
        env_name="cybertriage_env",
        max_concurrent_envs=4,
    )
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
