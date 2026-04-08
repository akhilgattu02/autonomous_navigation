import os
import asyncio
import sys
from typing import List


from openai import OpenAI
from client import AutonomousNavigationEnv
from models import AutonomousNavigationAction

# Read required environment variables
def get_env_var(name: str) -> str:
    value = os.getenv(name)
    if not value:
        print(f"[ERROR] Required environment variable {name} is not set.", file=sys.stderr)
        sys.exit(1)
    return value

API_BASE_URL = get_env_var("API_BASE_URL")
MODEL_NAME = get_env_var("MODEL_NAME")
HF_TOKEN = get_env_var("HF_TOKEN")

# Logging helpers
def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}")
    sys.stdout.flush()

def log_step(step: int, action: str, reward: float, done: bool, error=None):
    print(f"[STEP] step={step} action={action} reward={reward} done={done} error={error}")
    sys.stdout.flush()

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    print(f"[END] success={success} steps={steps} score={score} rewards={rewards}")
    sys.stdout.flush()


# System prompt for the LLM agent
SYSTEM_PROMPT = """
You are an autonomous navigation agent. Your goal is to navigate a robot from its current position to the goal position in a grid world. You will receive observations about your position, the goal, obstacles, and rewards. Respond with one of: up, down, left, right to move. Avoid obstacles and reach the goal efficiently.
"""

def build_user_prompt(step: int, last_obs, last_reward: float, history: List[str]) -> str:
    return (
        f"Step: {step}\n"
        f"Current position: {last_obs}\n"
        f"Last reward: {last_reward}\n"
        f"History: {history}\n"
        "What is your next action? (up/down/left/right)"
    )

async def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

    env = AutonomousNavigationEnv(base_url="http://localhost:8000")  # Or use your deployed URL

    # Example: enumerate tasks (easy, medium, hard)
    tasks = ["easy", "medium", "hard"]
    for task in tasks:
        history = []
        rewards = []
        steps_taken = 0
        score = 0.0
        success = False
        log_start(task=task, env="autonomous_navigation", model=MODEL_NAME)
        result = await env.reset()
        last_obs = result.observation.position
        last_reward = 0.0
        for step in range(1, 51):  # Max steps per episode
            if result.done:
                break

            user_prompt = build_user_prompt(step, last_obs, last_reward, history)
            try:
                completion = client.chat.completions.create(
                    model=MODEL_NAME,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=10,
                    stream=False,
                )
                action = (completion.choices[0].message.content or "").strip().lower()
                if action not in {"up", "down", "left", "right"}:
                    action = "up"  # fallback
            except Exception as exc:
                print(f"[DEBUG] Model request failed: {exc}", flush=True)
                action = "up"

            result = await env.step(AutonomousNavigationAction(direction=action))
            obs = result.observation
            reward = result.reward or 0.0
            done = result.done
            error = None
            rewards.append(reward)
            steps_taken = step
            last_obs = obs.position
            last_reward = reward
            log_step(step=step, action=action, reward=reward, done=done, error=error)
            history.append(f"Step {step}: {action} -> reward {reward:+.2f}")
            if done:
                break
        # Score normalization (example)
        score = sum(rewards) / max(1.0, float(len(rewards)))
        score = min(max(score, 0.0), 1.0)
        success = score >= 0.8  # Example threshold
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    asyncio.run(main())
