# 🛡️ CyberTriage AI — OpenEnv Environment

[![OpenEnv](https://img.shields.io/badge/OpenEnv-compatible-blue)](https://github.com/meta-pytorch/OpenEnv)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](Dockerfile)
[![HF Space](https://img.shields.io/badge/🤗-HuggingFace%20Space-yellow.svg)](https://huggingface.co/spaces)

**An RL environment for training and evaluating AI agents on real-world cyber fraud complaint triage.**

> Built for the **Meta × Scaler OpenEnv Hackathon 2026** by **Team Framework Flux**

| | |
|---|---|
| **Team** | Framework Flux |
| **Members** | Adithya N Murthy, Elwin Gonsalves |
| **Domain** | Cybersecurity / Law Enforcement / Fintech |
| **Dataset** | 60 complaints based on real Indian cybercrime patterns (NCRB, I4C, RBI reports) |
| **Categories** | 13 fraud types with 200+ classification keywords |
| **Tasks** | 3 (easy: 8 complaints, medium: 10, hard: 15 with ambiguous cases) |

---

## 🎯 Motivation

India is experiencing an unprecedented cyber fraud epidemic:

- **₹22,845 crore** stolen in 2024 (890% increase from 2022)
- **17,000+** complaints filed, only **1.4%** convert to FIRs
- **68%** of victims never report due to system complexity
- The critical **"golden hour"** (first 48 hours for money recovery) is routinely missed

Human operators manually read, classify, score severity, and route each complaint — a process that is slow, inconsistent, and cannot scale. This environment lets AI agents learn this genuine, real-world task through structured interaction using the OpenEnv standard.

---

## 🏗️ Environment Description

The agent processes cyber fraud complaints through a triage pipeline:

```
Complaint Text → Classify Fraud Type → Assess Severity → Route to Authority
```

**Ground truth** is computed by a config-driven rule engine — keyword taxonomy with 150+ keywords across 13 fraud categories, a weighted multi-factor urgency scoring algorithm, and a routing matrix mapping categories to Indian law enforcement agencies. This mirrors the logic used in production complaint triage systems.

### Why This Environment Matters

This models a **genuine task** performed daily by Indian law enforcement:

1. **Complaint classification** — officers categorize incoming cyber fraud reports
2. **Severity assessment** — prioritize based on amount, time sensitivity, victim vulnerability
3. **Routing** — assign to correct authority (Cyber Cell, Bank Nodal Officer, EOW, Consumer Forum)
4. **Golden hour detection** — identify cases where immediate bank freeze can recover money

Training agents on this task could directly improve response times and recovery rates for millions of cyber fraud victims.

---

## 📐 Action Space

```python
class CyberTriageAction(Action):
    category_id: str        # Fraud category (e.g., "DIGITAL_ARREST", "UPI_FRAUD")
    severity_band: str      # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    urgency_score: int      # 0-100 (higher = more urgent)
    primary_assignee: str   # Routing target (e.g., "Cyber Crime Cell")
    golden_hour: bool       # Whether within 48-hour recovery window
```

Which fields are required depends on the task:

| Task | Required Fields |
|------|----------------|
| `classify` | `category_id` |
| `triage` | `severity_band`, `urgency_score`, `golden_hour` |
| `full_pipeline` | All 5 fields |

---

## 👁️ Observation Space

```python
class CyberTriageObservation(Observation):
    task_name: str              # Current task
    complaint_text: str         # The fraud complaint to process
    amount_inr: float           # Money lost (Indian Rupees)
    time_since_hours: float     # Hours since incident
    victim_context: str         # Victim details (age, vulnerability)
    available_categories: list  # Valid category IDs
    available_severity_bands: list
    available_assignees: list
    step_instruction: str       # What the agent should do
    last_action_error: str      # Error from previous action (if any)
    feedback: str               # Feedback on previous action
    done: bool                  # Episode finished?
    reward: float               # Reward from last action (0.0–1.0)
```

---

## 📋 Tasks (Easy → Medium → Hard)

### Task 1: `classify` — Easy

**Objective:** Classify a complaint into the correct fraud category.

13 categories: `DIGITAL_ARREST`, `INVESTMENT_FRAUD`, `UPI_FRAUD`, `OTP_SCAM`, `LOAN_APP`, `REMOTE_APP`, `JOB_FRAUD`, `ROMANCE_SCAM`, `ECOMMERCE_FRAUD`, `LOTTERY_SCAM`, `SIM_SWAP`, `SEXTORTION`, `OTHER`.

8 complaints per episode. Agent must identify the fraud type from complaint text.

**Grader:** 1.0 exact match · 0.4 similar risk tier (±10 points) · 0.2 close (±20) · 0.0 wrong

### Task 2: `triage` — Medium

**Objective:** Assess severity band, urgency score (0–100), and golden hour status.

10 complaints per episode. Requires numerical reasoning across 4 weighted factors.

Urgency formula: `0.25 × Amount + 0.30 × Time + 0.25 × TypeRisk + 0.20 × Victim`

**Grader:** 0.5 correct severity (0.2 adjacent) · 0.3 urgency score closeness · 0.2 golden hour

### Task 3: `full_pipeline` — Hard

**Objective:** Complete the entire triage pipeline — classify, assess severity, and route to the correct law enforcement authority.

15 complaints per episode, including ambiguous cases (complaints that could belong to multiple categories), conflicting signals (high amount but old case), and multi-category scams. This genuinely challenges frontier models.

**Grader:** 0.3 category + 0.2 severity + 0.15 urgency score + 0.2 routing + 0.15 golden hour (with partial credit at every level)

---

## 🎁 Reward Design

| Property | Implementation |
|----------|---------------|
| **Partial progress signals** | Graduated scoring throughout trajectory, not just binary end-of-episode |
| **Partial credit** | Adjacent severity bands, similar risk tiers get partial reward |
| **Invalid action penalty** | -0.1 for malformed inputs (prevents random guessing) |
| **Multi-factor decomposition** | Each dimension scored independently in hard task |
| **Golden hour bonus** | Correctly identifying time-sensitive cases is rewarded |
| **Score range** | All graders produce scores in [0.0, 1.0] |
| **Deterministic** | Same input always produces same score |

---

## 🚀 Setup & Usage

### Prerequisites

- Python 3.11+
- Docker (for containerized deployment)

### Local Development

```bash
pip install -r requirements.txt
python cybertriage_env.py
# Server starts at http://0.0.0.0:7860
```

### Docker

```bash
docker build -t cybertriage-openenv .
docker run -p 7860:7860 cybertriage-openenv
```

### Run Inference

```bash
export HF_TOKEN="your-huggingface-token"
# Optionally override:
# export API_BASE_URL="https://router.huggingface.co/v1"
# export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
python inference.py
```

### Validate

```bash
pip install openenv-core
openenv validate
```

---

## 📊 Baseline Scores

Tested with `Qwen/Qwen2.5-72B-Instruct` via HuggingFace Router:

| Task | Difficulty | Complaints | Baseline Score | Description |
|------|-----------|------------|---------------|-------------|
| `classify` | Easy | 8 | ~0.70 | Category classification |
| `triage` | Medium | 10 | ~0.52 | Severity + urgency assessment |
| `full_pipeline` | Hard | 15 | ~0.40 | Complete triage pipeline (includes ambiguous cases) |

Scores are averages over complaints per task with `seed=42`. A perfect agent scores 1.0 on all tasks.

---

## 📁 Project Structure

```
cybertriage-openenv/
├── cybertriage_env.py          # Core OpenEnv environment (step/reset/state)
├── inference.py                # Baseline inference script ([START]/[STEP]/[END] format)
├── openenv.yaml                # OpenEnv metadata
├── Dockerfile                  # HF Spaces deployment (port 7860)
├── pyproject.toml              # Project config
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── LICENSE                     # MIT License
├── .dockerignore               # Docker build exclusions
├── server/
│   └── app.py                  # Server entry point for openenv serve
├── configs/                    # Config-driven ground truth
│   ├── category_taxonomy.yaml  # 13 fraud categories + 150+ keywords
│   ├── severity_rules.json     # Scoring weights, bands, golden hour
│   ├── routing_matrix.json     # Routing rules per category
│   └── policy_rules.json       # 7 automated policy triggers
└── data/
    └── complaints.json         # 60 curated complaints based on real Indian cybercrime patterns
```

---

## ⚙️ Configuration-Driven Design

All business logic is externalized into config files — no hardcoded rules in code:

| File | Purpose |
|------|---------|
| `category_taxonomy.yaml` | 13 fraud categories with 200+ keywords and risk scores (40–90) |
| `severity_rules.json` | Weighted scoring formula, 4 severity bands, SLA hours, golden hour threshold |
| `routing_matrix.json` | Maps categories to law enforcement agencies with escalation paths |
| `policy_rules.json` | 7 automated policy triggers (bank freeze, victim escalation, etc.) |

This means the environment can be adapted to other domains (banking fraud, IT support, healthcare triage) by swapping config files — same code, different rules.

---

## 🔬 Technical Details

### Urgency Scoring Algorithm

```
Score = 0.25 × AmountScore + 0.30 × TimeScore + 0.25 × TypeRisk + 0.20 × VictimScore

AmountScore: min(amount / 500000, 1.0) × 100
TimeScore:   if ≤48h: 100 × (1 - hours/48 × 0.5)
             if >48h: 50 × 0.9^((hours-48)/24)
TypeRisk:    from category taxonomy (40–90)
VictimScore: 100 if vulnerable flag present, else 30
```

### Severity Bands

| Band | Score Range | SLA | Description |
|------|-----------|-----|-------------|
| CRITICAL | 80–100 | 2 hours | Immediate action — money recovery possible |
| HIGH | 60–79 | 12 hours | Urgent — within golden hour |
| MEDIUM | 40–59 | 48 hours | Standard processing |
| LOW | 0–39 | 7 days | Routine handling |

### Fraud Categories

| Category | Risk Score | Primary Route |
|----------|-----------|---------------|
| DIGITAL_ARREST | 90 | Cyber Crime Cell |
| INVESTMENT_FRAUD | 85 | Economic Offences Wing |
| REMOTE_APP | 85 | Cyber Crime Cell |
| SIM_SWAP | 85 | Cyber Crime Cell |
| LOAN_APP | 80 | Cyber Crime Cell |
| SEXTORTION | 80 | Cyber Crime Cell |
| OTP_SCAM | 75 | Cyber Crime Cell |
| UPI_FRAUD | 70 | Bank Nodal Officer |
| ROMANCE_SCAM | 70 | Cyber Crime Cell |
| JOB_FRAUD | 65 | Cyber Crime Cell |
| LOTTERY_SCAM | 60 | Cyber Crime Cell |
| ECOMMERCE_FRAUD | 55 | Consumer Forum |
| OTHER | 40 | Cyber Crime Cell |

---

## 🔌 API Endpoints

When the server is running:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check → `{"status": "healthy"}` |
| `/metadata` | GET | Environment name, description, version |
| `/schema` | GET | Action/Observation/State JSON schemas |
| `/ws` | WebSocket | Agent interaction (reset/step/state) |

---

## 🧪 OpenEnv Compliance

| Requirement | Status |
|-------------|--------|
| `openenv validate` passes | ✅ |
| Typed Pydantic models (Action, Observation, State) | ✅ |
| `step()` / `reset()` / `state()` API | ✅ |
| `openenv.yaml` metadata | ✅ |
| 3+ tasks with graders (easy → medium → hard) | ✅ |
| Graders produce scores 0.0–1.0 | ✅ |
| Graders deterministic and reproducible | ✅ |
| Meaningful reward function with partial progress | ✅ |
| Baseline `inference.py` with OpenAI client | ✅ |
| Dockerfile builds and runs | ✅ |
| Deploys to HF Spaces | ✅ |
| Runs within 2 vCPU / 8GB RAM | ✅ |
| Inference completes under 20 minutes | ✅ |

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 👥 Team

**Framework Flux**

- **Adithya N Murthy** — Team Lead · [adithyanmurthy@gmail.com](mailto:adithyanmurthy@gmail.com)
- **Elwin Gonsalves** — [ergonsalvis@gmail.com](mailto:ergonsalvis@gmail.com)

---

## 🙏 Acknowledgments

- [Meta](https://meta.com) & [Scaler](https://scaler.com) — Hackathon organizers
- [Hugging Face](https://huggingface.co) — OpenEnv framework & Spaces hosting
- [OpenEnv](https://github.com/meta-pytorch/OpenEnv) — Environment specification
- Indian cybercrime data sourced from NCRB, RBI, and CERT-In public reports
