import os
import textwrap
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

from server.autonomous_navigation_environment import AutonomousNavigationEnvironment
from models import AutonomousNavigationAction


# --- LOAD .env ---
load_dotenv()  # loads variables from .env into environment


# --- REQUIRED ENV VARS ---
API_KEY = os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")

TASK_NAME = os.getenv("MY_ENV_V4_TASK", "navigation")
BENCHMARK = os.getenv("MY_ENV_V4_BENCHMARK", "autonomous_navigation")

MAX_STEPS = 8
TEMPERATURE = 0.7
MAX_TOKENS = 20
SUCCESS_SCORE_THRESHOLD = 0.1

_MAX_REWARD_PER_STEP = MAX_TOKENS * 0.1
MAX_TOTAL_REWARD = MAX_STEPS * _MAX_REWARD_PER_STEP


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are navigating a 5x5 grid to reach a goal.
    Actions allowed: up, down, left, right.
    Avoid obstacles and move toward the goal.
    Respond with ONLY one word: up/down/left/right.
    """
).strip()


# --- LOGGING (STRICT FORMAT) ---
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
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


# --- PROMPT ---
def build_prompt(step, position, goal, last_reward):
    return f"""
Step: {step}
Current position: {position}
Goal: {goal}
Last reward: {last_reward}
Choose best move (up/down/left/right)
""".strip()


# --- MODEL ---
def get_action(client, step, position, goal, last_reward):
    if client is None:
        # Greedy fallback (important if HF_TOKEN missing)
        x, y = position
        gx, gy = goal

        if x < gx:
            return "right"
        if x > gx:
            return "left"
        if y < gy:
            return "down"
        if y > gy:
            return "up"

        return "up"

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(step, position, goal, last_reward)},
            ],
            temperature=TEMPERATURE,
            max_tokens=10,
        )

        action = (completion.choices[0].message.content or "").strip().lower()

        if action not in {"up", "down", "left", "right"}:
            return "up"

        return action

    except Exception as e:
        print(f"[DEBUG] LLM error: {e}", flush=True)
        return "up"


# --- MAIN ---
def main():
    # Initialize OpenAI client
    client = None
    if API_KEY:
        client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    else:
        print("[WARNING] HF_TOKEN not found in .env, using fallback policy", flush=True)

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

            action = get_action(client, step, position, goal, last_reward)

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