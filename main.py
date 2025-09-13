import asyncio
from graph_agent.agent_graph import create_pulsar_agent
from sn_mcp.sn_mcp_client import cleanup_mcp_client
from langchain_core.messages import HumanMessage

async def main():
    # Create agent
    agent = create_pulsar_agent()
    
    try:
        # Test the agent
        initial_state = {
            "messages": [HumanMessage(content="List topics in cc/automationrule")],
            "cluster": "localhost",
            "mcp_connected": False,
            "mcp_tools": {},
            "selected_tool": None,
            "tool_params": {},
            "error_message": None,
            "retry_count": 0,
            "max_retries": 3
        }
        
        # Run the agent
        result = await agent.ainvoke(initial_state) # type: ignore
        print("Agent response:", result["messages"][-1].content)
        
    finally:
        # Cleanup
        await cleanup_mcp_client()

if __name__ == "__main__":
    asyncio.run(main())
