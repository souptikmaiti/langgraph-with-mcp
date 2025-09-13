from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from .agent_state import AgentState
from .nodes.error_handler import error_handling_node
from .nodes.intent_parser import intent_parser_node
from .nodes.mcp_connection import connection_router, mcp_connection_node
from .nodes.supervisor import supervisor_node
from .nodes.response_formatter import response_formatting_node
from .nodes.tool_executor import tool_execution_node
import os

def create_pulsar_agent():
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("mcp_connect", mcp_connection_node)
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("intent_parser", intent_parser_node) # intent_parser_node is not used usually as single tool call is handled from supervisor_node. keep it for fallback
    workflow.add_node("tool_executor", tool_execution_node)
    workflow.add_node("response_formatter", response_formatting_node)
    workflow.add_node("error_handler", error_handling_node)
    
    # Define only essential edges - let Command.goto handle the rest
    workflow.add_edge(START, "mcp_connect")
    workflow.add_conditional_edges("mcp_connect", connection_router)
    workflow.add_edge("response_formatter", END)
    workflow.add_edge("error_handler", END)
    
    # Checkpointer is required for interrupts
    checkpointer = MemorySaver()
    
    return workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["tool_executor"]
    )

def visualize_graph(agent, output_path: str = "graph_visualization.png"):
    """Generate and save a visual representation of the graph"""
    try:
        from langchain_core.runnables.graph import MermaidDrawMethod
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        
        # Generate the mermaid PNG
        graph_png = agent.get_graph().draw_mermaid_png(
            draw_method=MermaidDrawMethod.API,
        )
        
        # Save to file
        with open(output_path, "wb") as f:
            f.write(graph_png)
        
        full_path = os.path.abspath(output_path)
        print(f"Graph visualization saved to: {full_path}")
        return full_path
        
    except Exception as e:
        print(f"Error generating graph visualization: {e}")
        return None
