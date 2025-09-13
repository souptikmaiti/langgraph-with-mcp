from typing import Annotated, List, Dict, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import AnyMessage, add_messages

class AgentState(TypedDict):
    # Chat history - stores all messages including tool calls and results
    messages: Annotated[List[AnyMessage], add_messages]
    
    # Cluster configuration
    cluster: str

    # User and thread information
    user_thread_id: str
    
    # MCP connection
    mcp_connected: bool
    mcp_tools: Dict[str, Any]
    
    # Current execution context
    selected_tool: Optional[str]
    tool_params: Dict[str, Any]
    
    # Supervisor and runbook execution
    current_runbook: Optional[str]
    runbook_steps: Optional[List[Dict[str, str]]]
    current_step: int
    
    # Error handling
    error_message: Optional[str]
    retry_count: int
    max_retries: int
