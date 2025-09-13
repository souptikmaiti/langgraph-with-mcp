from typing import Any, Dict, Optional, List
from langchain_core.messages import AnyMessage
from llm_model.llm import LLM
import json

async def extract_parameters(conversation_history: List[AnyMessage], selected_tool, current_request: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Extract parameters for the selected tool from conversation history"""
    
    tool_name = selected_tool.name
    
    tool_description = getattr(selected_tool, 'description', 'No description available')
    
    # Build detailed parameter information
    param_details = []
    
    # Get the input schema directly (it's the raw MCP schema)
    input_schema = selected_tool.args_schema
    
    if input_schema and isinstance(input_schema, dict):
        # Handle raw MCP schema format
        if 'properties' in input_schema:
            required_params = input_schema.get('required', [])
            
            for param_name, param_info in input_schema['properties'].items():
                param_type = param_info.get('type', 'string')
                param_desc = param_info.get('description', 'No description')
                is_required = param_name in required_params
                
                status = "REQUIRED" if is_required else "optional"
                param_details.append(f"  - {param_name} ({param_type}) [{status}]: {param_desc}")
    elif hasattr(input_schema, 'schema'):
        # Handle Pydantic model schema
        try:
            schema = input_schema.schema()
            if 'properties' in schema:
                required_params = schema.get('required', [])
                
                for param_name, param_info in schema['properties'].items():
                    param_type = param_info.get('type', 'string')
                    param_desc = param_info.get('description', 'No description')
                    is_required = param_name in required_params
                    
                    status = "REQUIRED" if is_required else "optional"
                    param_details.append(f"  - {param_name} ({param_type}) [{status}]: {param_desc}")
        except Exception as e:
            print(f"Failed to get schema for tool {tool_name}: {e}")
    
    param_text = "\n".join(param_details) if param_details else "No parameters required"
    
    # Get the current user request - use provided current_request or extract from history
    if current_request is None:
        current_request = ""
        if conversation_history:
            last_msg = conversation_history[-1]
            if hasattr(last_msg, 'content'):
                current_request = last_msg.content # type: ignore
    
    llm = LLM()
    
    system_prompt = f"""
    You are a Pulsar admin assistant. Extract the exact parameters needed for this tool call.
    
    Tool: {tool_name}
    Description: {tool_description}
    
    Parameters:
    {param_text}
    
    Important rules:
    - Extract parameters primarily from the current request
    - If parameters are missing from current request, use conversation history to fill gaps
    - Conversation history is ordered: most recent first, oldest last
    - In case of conflicting information, prioritize: current request > recent history > older history
    - For topic operations, use format: persistent://tenant/namespace/topic
    - Default tenant/namespace is "public/default" if not specified
    - For namespace operations, use format: tenant/namespace
    - Include ALL required parameters
    - Return ONE JSON object for ONE operation only
    
    Respond with ONLY a valid JSON object containing the parameters, no markdown, no code blocks:
    {{"param1": "value1", "param2": "value2"}}
    """
    
    # Build conversation context (exclude current request, reverse for recent-first)
    chat_context = []
    for msg in reversed(conversation_history[:-1]):
        if hasattr(msg, 'content') and hasattr(msg, 'type'):
            if msg.type == "human":
                chat_context.append(f"User: {msg.content}")
            elif msg.type == "ai":
                chat_context.append(f"Assistant: {msg.content}")
            elif msg.type == "tool":
                chat_context.append(f"Tool Result: {msg.content}")
    
    chat_history_text = "\n".join(chat_context) if chat_context else "No previous conversation"
    
    user_prompt = f"""
    CURRENT REQUEST (HIGHEST PRIORITY): {current_request}
    
    Background conversation history (for context only):
    {chat_history_text}
    
    IMPORTANT: Extract parameters for {tool_name} based on the current request above.
    - If some parameters are not present in the current request, check the conversation history
    - In case of conflict, use the most recent history and ignore older history
    - The conversation history is provided for filling missing parameters only
    - Return ONE JSON object for ONE operation only
    
    Extract parameters for {tool_name}:
    """
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        # Clean and parse JSON
        json_str = response.strip()
        if json_str.startswith('```'):
            # Remove markdown formatting if present
            lines = json_str.split('\n')
            json_str = '\n'.join(line for line in lines if not line.strip().startswith('```'))
        
        params = json.loads(json_str)
        return params
        
    except json.JSONDecodeError as e:
        print(f"Failed to parse JSON response: {response}")
        return None
    except Exception as e:
        print(f"Parameter extraction failed: {e}")
        return None
