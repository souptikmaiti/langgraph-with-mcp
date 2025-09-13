from typing import Any, Dict, Optional
from ..agent_state import AgentState
from langgraph.types import Command
from llm_model.llm import LLM
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.messages import HumanMessage
from sn_mcp.sn_mcp_client import get_mcp_client
from ..utils.parameter_extraction import extract_parameters
import json

# Deprecated
async def intent_parser_node(state: AgentState) -> Command:
    """Two-step intent parsing: 1) Tool selection 2) Parameter extraction"""
    
    conversation_history = state["messages"]
    cluster = state.get("cluster", "localhost")
    
    try:
        # Get MCP client and session
        mcp_client = await get_mcp_client(cluster=cluster)
        session = mcp_client.session
        
        # Load tools from MCP session
        tools = await load_mcp_tools(session)
        
        if not tools:
            return Command(
                update={"error_message": "No tools available"},
                goto="error_handler"
            )
        
        # Step 1: Tool Selection
        selected_tool_name = await select_tool(conversation_history, tools)
        
        if not selected_tool_name:
            return Command(
                update={"error_message": "Could not determine which tool to use"},
                goto="error_handler"
            )
        
        # Find the selected tool
        selected_tool = None
        for tool in tools:
            if tool.name == selected_tool_name:
                selected_tool = tool
                break
        
        if not selected_tool:
            return Command(
                update={"error_message": f"Tool '{selected_tool_name}' not found"},
                goto="error_handler"
            )
        
        # Step 2: Parameter Extraction
        tool_params = await extract_parameters(conversation_history, selected_tool)
        
        if tool_params is None:
            return Command(
                update={"error_message": "Could not extract tool parameters"},
                goto="error_handler"
            )
        
        return Command(
            update={
                "selected_tool": selected_tool_name,
                "tool_params": tool_params
            },
            goto="tool_executor"
        )
        
    except Exception as e:
        return Command(
            update={"error_message": f"Intent parsing failed: {e}"},
            goto="error_handler"
        )

async def select_tool(conversation_history, tools) -> Optional[str]:
    """Step 1: Select which tool to use based on conversation"""
    
    # Get the current user request
    current_request = ""
    if conversation_history:
        last_msg = conversation_history[-1]
        if hasattr(last_msg, 'content'):
            current_request = last_msg.content
    
    # Build detailed tool information including operations and resources
    tools_json = []
    for tool in tools:
        description = getattr(tool, 'description', 'No description available')
        
        # Get detailed schema information using same logic as extract_parameters
        tool_info = {
            "name": tool.name,
            "description": description
        }
        
        # Extract detailed parameter information including operations and resources
        param_details = []
        input_schema = tool.args_schema
        
        if input_schema and isinstance(input_schema, dict):
            # Handle raw MCP schema format
            if 'properties' in input_schema:
                for param_name, param_info in input_schema['properties'].items():
                    param_type = param_info.get('type', 'string')
                    param_desc = param_info.get('description', 'No description')
                    
                    # Extract enum values for operations and resources
                    if 'enum' in param_info:
                        enum_values = param_info['enum']
                        param_details.append(f"{param_name}: {enum_values} - {param_desc}")
                    else:
                        param_details.append(f"{param_name} ({param_type}): {param_desc}")
        elif hasattr(input_schema, 'schema'):
            # Handle Pydantic model schema
            try:
                schema = input_schema.schema()
                if 'properties' in schema:
                    for param_name, param_info in schema['properties'].items():
                        param_type = param_info.get('type', 'string')
                        param_desc = param_info.get('description', 'No description')
                        
                        # Extract enum values for operations and resources
                        if 'enum' in param_info:
                            enum_values = param_info['enum']
                            param_details.append(f"{param_name}: {enum_values} - {param_desc}")
                        else:
                            param_details.append(f"{param_name} ({param_type}): {param_desc}")
            except Exception as e:
                print(f"Failed to get schema for tool {tool.name}: {e}")
        
        if param_details:
            tool_info["parameters"] = param_details
        
        tools_json.append(tool_info)
    
    tools_text = json.dumps(tools_json, indent=2)
    
    llm = LLM()
    
    system_prompt = f"""
    You are a Pulsar admin assistant. Your job is to select the most appropriate tool for the user's request.
    
    Available tools with their detailed parameters and operations:
    {tools_text}
    
    Guidelines:
    - For topic operations (stats, info, create, delete, etc.), use pulsar_admin_topic
    - For topic statistics like msgRateIn, msgThroughputIn, msgRateOut, msgThroughputOut, averageMsgSize, storageSize, publishers, subscriptions, msgBacklog, msgRateExpired, consumers, replication when asked about a SPECIFIC TOPIC - use pulsar_admin_topic
    - For broker-level stats, use pulsar_admin_broker_stats  
    - For namespace operations, use pulsar_admin_namespaces
    - For subscription operations (list subscriptions, manage subscriptions), use pulsar_admin_subscription
    - For function operations, use pulsar_admin_functions
    - For producing/consuming messages, use pulsar_client_produce/pulsar_client_consume
    
    Important distinctions:
    - "topic stats for my-topic" or "msgRateIn for my-topic" → pulsar_admin_topic
    - "list all subscriptions" or "manage subscriptions" → pulsar_admin_subscription
    - "produce message to topic" → pulsar_client_produce
    - "consume from topic" → pulsar_client_consume
    
    Look at the available operations for each tool to make the correct selection.
    
    If the user's request cannot be handled by any of the available tools, or if the question is irrelevant to Pulsar administration, respond with "unknown".
    
    Otherwise, respond with ONLY the exact tool name, nothing else.
    """
    
    user_prompt = f"User request: {current_request}\n\nWhich tool should I use?"
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        # Clean the response
        tool_name = response.strip()
        
        # Check if LLM returned "unknown"
        if tool_name.lower() == "unknown":
            return None
        
        # Validate it's a real tool
        valid_tools = [tool.name for tool in tools]
        if tool_name in valid_tools:
            return tool_name
        else:
            print(f"LLM returned invalid tool: {tool_name}. Valid tools: {valid_tools}")
            return None
            
    except Exception as e:
        print(f"Tool selection failed: {e}")
        return None
