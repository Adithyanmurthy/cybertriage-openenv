"""
Inference Script — CyberTriage AI OpenEnv Environment
=====================================================
Runs an LLM agent against the CyberTriage environment for all 3 tasks.

MANDATORY env vars:
  API_BASE_URL     — LLM endpoint (default: https://router.huggingface.co/v1)
  MODEL_NAME       — model identifier (default: Qwen/Qwen2.5-72B-Instruct)
  HF_TOKEN         — HuggingFace / API key (required)
  LOCAL_IMAGE_NAME — Docker image name (when using from_docker_image)

STDOUT format:
  [START] task=<task> env=cybertriage model=<model>
  [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...>
"""

import json
import os
import textwrap
from typing import List, Optional

from openai import OpenAI

from cybertriage_env import CyberTriageAction, CyberTriageEnv

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

BENCHMARK = "cybertriage"
MAX_STEPS = 8
TASKS = ["classify", "triage", "full_pipeline"]

if API_KEY is None:
    raise ValueError("HF_TOKEN environment variable is required")

client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""\
You are CyberTriage AI, an expert in Indian cyber fraud complaint triage.

You will receive a cyber fraud complaint and must respond with a JSON object.
Respond ONLY with valid JSON — no markdown, no explanation, no extra text.

Available fraud categories: DIGITAL_ARREST, INVESTMENT_FRAUD, UPI_FRAUD, OTP_SCAM, LOAN_APP, REMOTE_APP, JOB_FRAUD, ROMANCE_SCAM, ECOMMERCE_FRAUD, LOTTERY_SCAM, SIM_SWAP, SEXTORTION, OTHER
Severity bands: CRITICAL (score 80-100), HIGH (60-79), MEDIUM (40-59), LOW (0-39)
Available assignees: Bank Nodal Officer, Consumer Forum, Cyber Crime Cell, Economic Offences Wing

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
""")


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.2f} rewards={rewards_str}",
        flush=True,
    )


def ask_llm(observation, task: str) -> CyberTriageAction:
    """Send observation to LLM and parse response into an action."""
    instruction = observation.step_instruction
    complaint = observation.complaint_text
    user_msg = f"Task: {instruction}\n\nComplaint: {complaint}"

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
    except Exception:
        if task == "classify":
            return CyberTriageAction(category_id="OTHER")
        elif task == "triage":
            return CyberTriageAction(severity_band="MEDIUM", urgency_score=50, golden_hour=True)
        else:
            return CyberTriageAction(
                category_id="OTHER",
                severity_band="MEDIUM",
                urgency_score=50,
                primary_assignee="Cyber Crime Cell",
                golden_hour=True,
            )


# ---------------------------------------------------------------------------
# Run one task
# ---------------------------------------------------------------------------

def run_task(task_name: str) -> float:
    env = CyberTriageEnv()
    obs = env.reset(seed=42, task=task_name)

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    rewards: List[float] = []
    step_n = 0
    success = False

    try:
        while not obs.done and step_n < MAX_STEPS:
            action = ask_llm(obs, task_name)
            action_str = json.dumps(
                {k: v for k, v in action.model_dump().items()
                 if k != "metadata" and v is not None and v != "" and v != -1},
                ensure_ascii=False,
            )

            obs = env.step(action)
            step_n += 1
            r = float(obs.reward) if obs.reward is not None else 0.0
            rewards.append(r)
            err = obs.last_action_error or None
            log_step(step=step_n, action=action_str, reward=r, done=obs.done, error=err)

        score = sum(rewards) / len(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score > 0.3
    except Exception as exc:
        score = 0.0
        rewards = rewards or [0.0]
        log_step(step=step_n + 1, action="error", reward=0.0, done=True, error=str(exc))

    log_end(success=success, steps=step_n, score=score, rewards=rewards)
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
    print(
        f"=== SUMMARY === avg_score={avg:.2f} "
        f"classify={scores['classify']:.2f} "
        f"triage={scores['triage']:.2f} "
        f"full_pipeline={scores['full_pipeline']:.2f}"
    )
