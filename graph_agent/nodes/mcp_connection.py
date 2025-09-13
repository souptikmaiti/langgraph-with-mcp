from ..agent_state import AgentState
from langgraph.types import Command
from sn_mcp.sn_mcp_client import get_mcp_client

async def mcp_connection_node(state: AgentState) -> Command:
    """Connect to MCP server and discover tools"""
    
    cluster = state.get("cluster", "localhost")
    
    try:
        # Get connected client for this cluster
        mcp_client = await get_mcp_client(cluster=cluster)
        
        return Command(
            update={
                "mcp_connected": True,
                "mcp_tools": mcp_client.tools
            },
            goto="supervisor"
        )
        
    except Exception as e:
        return Command(
            update={
                "mcp_connected": False,
                "error_message": f"Failed to connect to MCP server for cluster {cluster}: {e}"
            },
            goto="error_handler"
        )

def connection_router(state: AgentState) -> str:
    """Route after connection attempt"""
    if state["mcp_connected"]:
        return "supervisor"
    else:
        return "error_handler"
