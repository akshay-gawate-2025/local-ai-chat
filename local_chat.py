import asyncio
import os
from google.antigravity import Agent, LocalOpenAIAgentConfig
from google.antigravity.hooks import policy


async def main():
    workspace = os.getcwd()
    config = LocalOpenAIAgentConfig(
        model="ornith-1.5-16k:latest",
        base_url="http://localhost:11434/v1",
        workspaces=[workspace],
        policies=[policy.allow_all()],
    ).lightweight()

    print("Local AI chat Agent (ornith-1.5-16k:latest). Type 'exit' to quit.\n")
    async with Agent(config) as agent:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input or user_input.lower() in {"exit", "quit"}:
                break

            print("Agent: ", end="", flush=True)
            response = await agent.chat(user_input)
            async for token in response:
                print(token, end="", flush=True)
            print("\n")


if __name__ == "__main__":
    asyncio.run(main())
