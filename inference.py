import os
import textwrap
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

from server.autonomous_navigation_environment import AutonomousNavigationEnvironment
from models import AutonomousNavigationAction


# =========================
# ENV VARIABLES
# =========================
API_KEY = os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

TASK_NAME = os.getenv("MY_ENV_V4_TASK", "navigation")
BENCHMARK = os.getenv("MY_ENV_V4_BENCHMARK", "autonomous_navigation")

MAX_STEPS = 8
TEMPERATURE = 0.3
MAX_TOKENS = 10
SUCCESS_SCORE_THRESHOLD = 0.1

_MAX_REWARD_PER_STEP = MAX_TOKENS * 0.1
MAX_TOTAL_REWARD = MAX_STEPS * _MAX_REWARD_PER_STEP

EPS = 1e-6


# =========================
# VALIDATION
# =========================
if not API_KEY:
    raise ValueError("Missing required env var: API_KEY")


# =========================
# CLIENT
# =========================
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
)


# =========================
# SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = textwrap.dedent(
    """
    You are navigating a 5x5 grid to reach a goal.

    Rules:
    - Allowed actions: up, down, left, right
    - Always move closer to the goal
    - Avoid unnecessary moves

    Output strictly one word:
    up OR down OR left OR right
    """
).strip()


# =========================
# LOGGING
# =========================
def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.6f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.6f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.6f} rewards={rewards_str}",
        flush=True,
    )


# =========================
# PROMPT
# =========================
def build_prompt(step, position, goal, last_reward):
    return f"""
Step: {step}
Current position: {position}
Goal position: {goal}
Last reward: {last_reward}

Choose best move.
""".strip()


# =========================
# LLM ACTION
# =========================
def get_action(step, position, goal, last_reward):
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(step, position, goal, last_reward)},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )

        action = (completion.choices[0].message.content or "").strip().lower()

        if action not in {"up", "down", "left", "right"}:
            return "up"

        return action

    except Exception as e:
        print(f"[DEBUG] LLM error: {e}", flush=True)
        return "up"


# =========================
# SCORE NORMALIZATION
# =========================
def normalize_score(raw_score: float) -> float:
    return min(max(raw_score, EPS), 1.0 - EPS)


# =========================
# SINGLE TASK RUNNER
# =========================
def run_task(task_id: int):
    env = AutonomousNavigationEnvironment()

    rewards: List[float] = []
    steps_taken = 0
    success = False
    score = EPS

    task_name = f"{TASK_NAME}_{task_id}"

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()

        position = obs.position
        goal = obs.goal_position
        last_reward = EPS
        done = obs.done

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            action = get_action(step, position, goal, last_reward)

            obs = env.step(AutonomousNavigationAction(direction=action))

            # ===== FIX 1: CLAMP REWARD =====
            raw_reward = float(obs.reward or 0.0)
            reward = min(max(raw_reward, EPS), 1.0 - EPS)

            done = bool(obs.done)
            error = None

            rewards.append(reward)
            steps_taken = step
            position = obs.position
            last_reward = reward

            log_step(step, action, reward, done, error)

            if done:
                break

        # ===== FIX 2: SAFE RAW SCORE =====
        raw_score = (
            sum(rewards) / MAX_TOTAL_REWARD
            if MAX_TOTAL_REWARD > 0
            else EPS
        )

        # ===== FIX 3: SMOOTH INTO (0,1) =====
        raw_score = (raw_score * (1 - 2 * EPS)) + EPS

        # ===== FIX 4: FINAL CLAMP =====
        score = normalize_score(raw_score)

        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[FATAL] {e}", flush=True)
        score = EPS
        success = False

    finally:
        log_end(success, steps_taken, score, rewards)


# =========================
# MAIN → RUN 3 TASKS
# =========================
def main():
    for i in range(3):
        run_task(i + 1)


if __name__ == "__main__":
    main()