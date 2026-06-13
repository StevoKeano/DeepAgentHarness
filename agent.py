import os
import asyncio
from deepagents import create_deep_agent
from middleware import route_to_contextcut
from langchain_openai import ChatOpenAI

# ====================== CONFIG ======================
os.environ["OPENAI_API_BASE"] = "http://localhost:18788/v1"
os.environ["OPENAI_API_KEY"] = "dummy-key"
# ===================================================

# More explicit and reliable model creation
model = ChatOpenAI(
    model="qwen2.5:14b",
    base_url="http://localhost:18788/v1",
    api_key="dummy-key",
    temperature=0.7,
    timeout=60,
    max_retries=1,
    # Important for many proxies:
    default_headers={"Content-Type": "application/json"},
)

agent = create_deep_agent(
    model=model,
    system_prompt="""You are a helpful, accurate research and task assistant.
You have access to a rich knowledge base through ContextCut-PRO.""",
    tools=[],
    middleware=[route_to_contextcut],
)

print("✅ Deep Agent created successfully!\n")


async def main():
    print("🚀 Sending test message to agent...")
    try:
        result = await agent.ainvoke({
            "messages": "Hello! Say hi and confirm you're working."
        })
        print("\n--- Agent Response ---")
        print(result)
    except Exception as e:
        print(f"\n❌ Error: {type(e).__name__}")
        print(e)


if __name__ == "__main__":
    asyncio.run(main())
