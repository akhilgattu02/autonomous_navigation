import os
import textwrap
from typing import List, Optional

# Optional for local testing (ignored safely on platform)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from openai import OpenAI

from server.autonomous_navigation_environment import AutonomousNavigationEnvironment
from models import AutonomousNavigationAction


# =========================
# ENV VARIABLES (STRICT)
# =========================
API_KEY = os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")

TASK_NAME = os.getenv("MY_ENV_V4_TASK", "navigation")
BENCHMARK = os.getenv("MY_ENV_V4_BENCHMARK", "autonomous_navigation")

MAX_STEPS = 8
TEMPERATURE = 0.3
MAX_TOKENS = 10
SUCCESS_SCORE_THRESHOLD = 0.1

_MAX_REWARD_PER_STEP = MAX_TOKENS * 0.1
MAX_TOTAL_REWARD = MAX_STEPS * _MAX_REWARD_PER_STEP


# =========================
# HARD FAIL IF MISCONFIGURED
# =========================
if not API_KEY or not API_BASE_URL or not MODEL_NAME:
    raise ValueError(
        "Missing required env vars: HF_TOKEN/API_KEY, API_BASE_URL, MODEL_NAME"
    )


# =========================
# INIT CLIENT (MANDATORY)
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
# LOGGING (STRICT FORMAT)
# =========================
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
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# =========================
# PROMPT BUILDER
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
# LLM ACTION (MANDATORY CALL)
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
        # Still return a valid move, but log error
        print(f"[DEBUG] LLM error: {e}", flush=True)
        return "up"


# =========================
# MAIN LOOP
# =========================
def main():
    env = AutonomousNavigationEnvironment()

    rewards: List[float] = []
    steps_taken = 0
    success = False
    score = 0.0

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        obs = env.reset()

        position = obs.position
        goal = obs.goal_position
        last_reward = 0.0
        done = obs.done

        for step in range(1, MAX_STEPS + 1):
            if done:
                break

            # ALWAYS goes through LLM (no bypass possible)
            action = get_action(step, position, goal, last_reward)

            obs = env.step(AutonomousNavigationAction(direction=action))

            reward = obs.reward or 0.0
            done = obs.done
            error = None

            rewards.append(reward)
            steps_taken = step
            position = obs.position
            last_reward = reward

            log_step(step, action, reward, done, error)

            if done:
                break

        score = sum(rewards) / MAX_TOTAL_REWARD if MAX_TOTAL_REWARD > 0 else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        log_end(success, steps_taken, score, rewards)


if __name__ == "__main__":
    main()
