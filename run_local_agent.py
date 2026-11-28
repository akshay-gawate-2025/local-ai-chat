import asyncio
import os
from google.antigravity import Agent, LocalOpenAIAgentConfig
from google.antigravity.hooks import policy


async def main():
    workspace = os.getcwd()

    # Connect to local Ollama server with the .lightweight() preset
    # which trims system instructions and restricts built-in tools
    # for smaller local context windows (e.g., 16k).
    config = LocalOpenAIAgentConfig(
        model="ornith-1.5-16k:latest",
        base_url="http://localhost:11434/v1",
        workspaces=[workspace],
        policies=[policy.allow_all()],
    ).lightweight()

    async with Agent(config) as agent:
        response = await agent.chat("What files are in this directory?")
        async for token in response:
            print(token, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
