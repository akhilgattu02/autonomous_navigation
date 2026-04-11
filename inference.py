import os
import textwrap
from typing import List, Optional
import requests
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")
ENV_HTTP_URL = os.getenv("ENV_HTTP_URL", "https://huggingface.co/spaces/akhilgattu02/autonomous_navigation")
TASK_NAME = os.getenv("MY_ENV_V4_TASK", "navigation")
BENCHMARK = os.getenv("MY_ENV_V4_BENCHMARK", "autonomous_navigation")
MAX_STEPS = 8
TEMPERATURE = 0.7
MAX_TOKENS = 150
SUCCESS_SCORE_THRESHOLD = 0.1
_MAX_REWARD_PER_STEP = MAX_TOKENS * 0.1
MAX_TOTAL_REWARD = MAX_STEPS * _MAX_REWARD_PER_STEP

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are interacting with a simple echo environment.
    Each turn you must send a message. The environment will echo it back.
    Reward is proportional to message length: reward = len(message) * 0.1
    Your goal is to maximize total reward by sending meaningful, substantive messages.
    Reply with exactly one message string — no quotes, no prefixes, just the message text.
    """
).strip()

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

def build_user_prompt(step: int, last_obs, last_reward: float, history: List[str]) -> str:
    history_block = "\n".join(history[-4:]) if history else "None"
    return textwrap.dedent(
        f"""
        Step: {step}
        Current position: {last_obs}
        Last reward: {last_reward}
        History: {history_block}
        What is your next action? (up/down/left/right)
        """
    ).strip()

def get_model_message(client: OpenAI, step: int, last_obs, last_reward: float, history: List[str]) -> str:
    user_prompt = build_user_prompt(step, last_obs, last_reward, history)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=10,
            stream=False,
        )
        action = (completion.choices[0].message.content or "").strip().lower()
        if action not in {"up", "down", "left", "right"}:
            action = "up"
        return action
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        return "up"

def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    # Reset environment (HTTP POST)
    reset_url = f"{ENV_HTTP_URL}/reset"
    reset_resp = requests.post(reset_url)
    if reset_resp.status_code != 200:
        print(f"[ERROR] Failed to reset environment: {reset_resp.text}")
        log_end(success=False, steps=0, score=0.0, rewards=[])
        return
    reset_data = reset_resp.json()
    last_obs = reset_data.get("position", (0, 0))
    last_reward = reset_data.get("reward", 0.0)
    done = reset_data.get("done", False)

    for step in range(1, MAX_STEPS + 1):
        if done:
            break

        action = get_model_message(client, step, last_obs, last_reward, history)
        if action not in {"up", "down", "left", "right"}:
            print(f"[DEBUG] Invalid action '{action}', defaulting to 'up'")
            action = "up"
        step_url = f"{ENV_HTTP_URL}/step"
        step_payload = {"direction": action}
        print(f"[DEBUG] Sending step payload: {step_payload}")
        step_resp = requests.post(step_url, json=step_payload)
        if step_resp.status_code != 200:
            print(f"[ERROR] Step failed: {step_resp.text}")
            error = step_resp.text
            reward = 0.0
            done = True
        else:
            step_data = step_resp.json()
            last_obs = step_data.get("position", (0, 0))
            reward = step_data.get("reward", 0.0)
            done = step_data.get("done", False)
            error = None

        rewards.append(reward)
        steps_taken = step
        last_reward = reward
        log_step(step=step, action=action, reward=reward, done=done, error=error)
        history.append(f"Step {step}: {action} -> reward {reward:+.2f}")
        if done:
            break

    score = sum(rewards) / MAX_TOTAL_REWARD if MAX_TOTAL_REWARD > 0 else 0.0
    score = min(max(score, 0.0), 1.0)
    success = score >= SUCCESS_SCORE_THRESHOLD
    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    main()