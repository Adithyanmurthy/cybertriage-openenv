"""
Inference Script — CyberTriage AI OpenEnv Environment
=====================================================
Runs an LLM agent against the CyberTriage environment for all 3 tasks.

MANDATORY env vars:
  API_BASE_URL  — LLM endpoint (default: HuggingFace router)
  MODEL_NAME    — model identifier (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN      — HuggingFace / API key (required)

STDOUT format:
  [START] task=<task> env=cybertriage model=<model>
  [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...>
"""

import json
import os
import sys
import textwrap

from openai import OpenAI

from cybertriage_env import (
    CyberTriageAction,
    CyberTriageEnv,
    CyberTriageObservation,
    ALL_CATEGORY_IDS,
    ALL_SEVERITY_BANDS,
    ALL_ASSIGNEES,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

BENCHMARK = "cybertriage"
MAX_STEPS = 8
TASKS = ["classify", "triage", "full_pipeline"]

client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""\
You are CyberTriage AI, an expert in Indian cyber fraud complaint triage.

You will receive a cyber fraud complaint and must respond with a JSON object.
Respond ONLY with valid JSON — no markdown, no explanation, no extra text.

Available fraud categories: {categories}
Severity bands: CRITICAL (score 80-100), HIGH (60-79), MEDIUM (40-59), LOW (0-39)
Available assignees: {assignees}

Scoring factors for urgency (0-100):
- Amount lost (25%): saturates at Rs 5,00,000
- Time since incident (30%): golden hour is 48 hours, score decays after
- Fraud type risk (25%): DIGITAL_ARREST=90, INVESTMENT_FRAUD/REMOTE_APP/SIM_SWAP=85, LOAN_APP/SEXTORTION=80, OTP_SCAM=75, UPI_FRAUD/ROMANCE_SCAM=70, JOB_FRAUD=65, LOTTERY_SCAM=60, ECOMMERCE_FRAUD=55, OTHER=40
- Victim vulnerability (20%): 100 if senior citizen/elderly/student/minor/disabled/farmer/widow/life savings, else 30

Routing rules:
- DIGITAL_ARREST → Cyber Crime Cell
- INVESTMENT_FRAUD → Economic Offences Wing
- UPI_FRAUD → Bank Nodal Officer
- ECOMMERCE_FRAUD → Consumer Forum
- All others → Cyber Crime Cell
""").format(
    categories=", ".join(ALL_CATEGORY_IDS),
    assignees=", ".join(ALL_ASSIGNEES),
)


def ask_llm(observation: CyberTriageObservation, task: str) -> CyberTriageAction:
    """Send observation to LLM and parse response into an action."""
    user_msg = f"Task: {observation.step_instruction}\n\nComplaint: {observation.complaint_text}"

    if task == "classify":
        user_msg += '\n\nRespond with JSON: {"category_id": "<CATEGORY>"}'
    elif task == "triage":
        user_msg += '\n\nRespond with JSON: {"severity_band": "<BAND>", "urgency_score": <0-100>, "golden_hour": <true/false>}'
    else:
        user_msg += (
            '\n\nRespond with JSON: {"category_id": "<CATEGORY>", "severity_band": "<BAND>", '
            '"urgency_score": <0-100>, "primary_assignee": "<ASSIGNEE>", "golden_hour": <true/false>}'
        )

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=256,
        )
        raw = resp.choices[0].message.content.strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(raw)
        return CyberTriageAction(
            category_id=data.get("category_id", ""),
            severity_band=data.get("severity_band", ""),
            urgency_score=int(data.get("urgency_score", -1)),
            primary_assignee=data.get("primary_assignee", ""),
            golden_hour=data.get("golden_hour"),
        )
    except Exception as e:
        # Fallback: return a default action so the episode continues
        return CyberTriageAction(
            category_id="OTHER" if task != "triage" else "",
            severity_band="MEDIUM" if task != "classify" else "",
            urgency_score=50 if task != "classify" else -1,
            primary_assignee="Cyber Crime Cell" if task == "full_pipeline" else "",
            golden_hour=True if task != "classify" else None,
        )


# ---------------------------------------------------------------------------
# Run one task
# ---------------------------------------------------------------------------

def run_task(task_name: str) -> float:
    env = CyberTriageEnv()
    obs = env.reset(seed=42, task=task_name)

    print(f"[START] task={task_name} env={BENCHMARK} model={MODEL_NAME}")

    rewards = []
    step_n = 0
    success = False

    try:
        while not obs.done and step_n < MAX_STEPS:
            action = ask_llm(obs, task_name)
            action_str = json.dumps({k: v for k, v in action.model_dump().items() if k != "metadata" and v is not None and v != "" and v != -1}, ensure_ascii=False)
            obs = env.step(action)
            step_n += 1
            r = float(obs.reward) if obs.reward is not None else 0.0
            rewards.append(r)
            err = obs.last_action_error or "null"
            done_str = "true" if obs.done else "false"
            print(f"[STEP] step={step_n} action={action_str} reward={r:.2f} done={done_str} error={err}")

        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score > 0.3
    except Exception as exc:
        score = 0.0
        rewards = rewards or [0.0]
        print(f"[STEP] step={step_n + 1} action=error reward=0.00 done=true error={str(exc)}")

    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    success_str = "true" if success else "false"
    print(f"[END] success={success_str} steps={step_n} score={score:.2f} rewards={rewards_str}")
    return score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scores = {}
    for task in TASKS:
        scores[task] = run_task(task)
        print()

    avg = sum(scores.values()) / len(scores)
    print(f"=== SUMMARY === avg_score={avg:.2f} classify={scores['classify']:.2f} triage={scores['triage']:.2f} full_pipeline={scores['full_pipeline']:.2f}")
