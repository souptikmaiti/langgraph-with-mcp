from ..agent_state import AgentState
from sn_mcp.sn_mcp_client import get_mcp_client
from langgraph.types import Command
from langchain_core.messages import ToolMessage
from .stats_json_extractor import extract_stats_from_json
import json
import logging
from websocket_manager.connection_manager import websocket_manager

async def tool_execution_node(state: AgentState) -> Command:
    """Execute single MCP tool call"""
    
    tool_name = state["selected_tool"]
    params = state["tool_params"]
    cluster = state.get("cluster", "localhost")
    
    try:
        # Get MCP client for this cluster
        mcp_client = await get_mcp_client(cluster=cluster)
        logging.info(f"Executing tool {tool_name} with params {params}")
        await websocket_manager.send_log_message(f"Executing tool {tool_name} with params {params}", state["user_thread_id"])
        # Execute tool
        result = await mcp_client.call_tool(tool_name, params) # type: ignore

        # Check if this is a topic stats operation that needs extraction
        if (tool_name == "pulsar_admin_topic" and 
            params.get("operation") == "stats"):
            
            # Extract specific data from stats JSON
            extracted_result = extract_stats_from_json(state["messages"], result.content[0].text) # type: ignore
            
            if extracted_result:
                # Format the extracted result as a readable message
                formatted_result = "Extracted topic statistics:\n"
                for path, value in extracted_result.items():
                    if path == "all_stats" and isinstance(value, dict):
                        # Show only top 5 properties for all_stats
                        top_5_items = list(value.items())[:5]
                        formatted_result += f"{path} (showing top 5):\n"
                        for key, val in top_5_items:
                            formatted_result += f"  {key}: {json.dumps(val, indent=2)}\n"
                        if len(value) > 5:
                            formatted_result += f"  ... and {len(value) - 5} more properties\n"
                    else:
                        formatted_result += f"{path}: {json.dumps(value, indent=2)}\n"
                
                # Use formatted result as the tool message content
                tool_message = ToolMessage(
                    content=formatted_result,
                    tool_call_id=f"{tool_name}_{len(state['messages'])}",
                    name=tool_name
                )
            else:
                # Fall back to original tool message if extraction fails
                tool_message = ToolMessage(
                    content=str(result),
                    tool_call_id=f"{tool_name}_{len(state['messages'])}",
                    name=tool_name
                )
        else:
            # Add tool message to conversation
            tool_message = ToolMessage(
                content=str(result),
                tool_call_id=f"{tool_name}_{len(state['messages'])}",
                name=tool_name
            )
        logging.info(f"Tool calling successful: {tool_message}")
        await websocket_manager.send_log_message(f"Tool calling successful: {tool_message}", state["user_thread_id"])

        if state.get("current_runbook") == "single_tool":
            return Command(
                update={
                    "messages": [tool_message],
                    "current_runbook": None,
                    "current_step": 0,
                    "runbook_steps": None  # Clean up
                },
                goto="response_formatter"
            )
        else:
            return Command(
                update={"messages": [tool_message]},
                goto="supervisor"
            )            
        
    except Exception as e:
        return Command(
            update={"error_message": f"Tool execution failed for cluster {cluster}: {e}"},
            goto="error_handler"
        )
