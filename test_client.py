from client import AutonomousNavigationEnv
from models import AutonomousNavigationAction
import asyncio

async def main():
    async with AutonomousNavigationEnv(base_url="http://localhost:8000") as client:
        result = await client.reset()
        print(result.observation.dict())
        result = await client.step(AutonomousNavigationAction(direction="right"))
        print(result.observation.dict())

asyncio.run(main())