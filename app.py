from typing import Optional
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from graph_agent.agent_graph import create_pulsar_agent, visualize_graph
from sn_mcp.sn_mcp_client import cleanup_mcp_client, initialize_mcp_clients
import uvicorn
import json
from langchain_core.messages import HumanMessage
from websocket_manager.connection_manager import websocket_manager

# Global agent instance
agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Initialize MCP clients for all clusters
    global agent
    agent = create_pulsar_agent()
    
    # Initialize MCP connections from config file
    await initialize_mcp_clients("sn_mcp_connections.yaml")
    
    yield
    
    # Shutdown: Clean up all MCP clients
    await cleanup_mcp_client()

app = FastAPI(title="Langgrapgh MCP Agent API", version="1.0.0", lifespan=lifespan)

class QueryRequest(BaseModel):
    message: str
    user_id: str = "default"
    thread_id: str = "default"
    cluster: str = "localhost"
    approve: Optional[bool] = None

class QueryResponse(BaseModel):
    response: str
    success: bool
    error: Optional[str] = None
    requires_approval: bool = False
    approval_details: Optional[dict] = None
    websocket_required: bool = False
    websocket_url: Optional[str] = None

def requires_approval(state: dict) -> bool:
    """Check if the operation requires approval"""
    operation = state.get("tool_params", {}).get("operation", "").lower()
    destructive_operations = [
        "create", "delete", "update", "modify", "remove", 
        "clear", "reset", "terminate", "stop", "start"
    ]
    return operation in destructive_operations

@app.websocket("/channel")
async def websocket_endpoint(websocket: WebSocket, user_id: str, thread_id: str):
    await websocket.accept()
    
    user_thread_id = f"{user_id}:{thread_id}"
    
    try:
        # Store connection immediately with user_thread_id from URL params
        websocket_manager.active_connections[user_thread_id] = websocket
        
        # Send connection confirmation
        await websocket_manager.send_personal_message({
            "type": "connected",
            "user_id": user_id,
            "thread_id": thread_id,
            "user_thread_id": user_thread_id
        }, user_thread_id)
        
        # Message loop - no need for initial connection setup
        while True:
            data = await websocket.receive_text()
            message_data = json.loads(data)
            
            message_type = message_data.get("type")
            
            if message_type == "query":
                await handle_websocket_query(message_data, user_thread_id)
            elif message_type == "approval":
                await handle_websocket_approval(message_data, user_thread_id)
            else:
                await websocket_manager.send_personal_message({
                    "type": "error",
                    "message": f"Unknown message type: {message_type}"
                }, user_thread_id)
                
    except WebSocketDisconnect:
        websocket_manager.disconnect(user_thread_id)
    except Exception as e:
        await websocket_manager.send_personal_message({
            "type": "error",
            "message": f"Connection error: {str(e)}"
        }, user_thread_id)

async def execute_agent_with_approvals(thread_config: dict, user_thread_id: str, initial_result):
    """Helper function to handle agent execution with approval flow"""
    result = initial_result
    
    while True:
        # Check if execution was interrupted
        snapshot = agent.get_state(thread_config) # type: ignore
        is_interrupted = bool(snapshot.next)
        
        if not is_interrupted:
            # Execution complete - send final response
            response_message = {
                "type": "response",
                "message": result["messages"][-1].content,
                "success": True
            }
            await websocket_manager.send_personal_message(response_message, user_thread_id)
            break
        
        if requires_approval(result):
            # Send approval request and wait for user response
            approval_message = {
                "type": "approval_required",
                "message": "This operation requires approval. Please confirm to proceed.",
                "operation": result["tool_params"].get("operation"),
                "tool": result["selected_tool"],
                "parameters": result["tool_params"],
                "user_thread_id": user_thread_id
            }
            await websocket_manager.send_personal_message(approval_message, user_thread_id)
            return  # Exit and wait for approval
        else:
            # Continue execution automatically
            result = await agent.ainvoke(None, config=thread_config) # type: ignore

async def handle_websocket_query(message_data: dict, user_thread_id: str):
    """Handle query from WebSocket with approval flow"""
    try:
        thread_config = {"configurable": {"thread_id": user_thread_id}}
        
        # Send acknowledgment
        await websocket_manager.send_personal_message({
            "type": "processing",
            "message": "Processing your request..."
        }, user_thread_id)
        
        initial_state = {
            "messages": [HumanMessage(content=message_data["message"])],
            "cluster": message_data.get("cluster", "localhost"),
            "user_thread_id": user_thread_id,
            "mcp_connected": False,
            "mcp_tools": {},
            "selected_tool": None,
            "current_runbook": None,
            "runbook_steps": None,
            "current_step": 0,
            "tool_params": {},
            "error_message": None,
            "retry_count": 0,
            "max_retries": 3
        }
        
        result = await agent.ainvoke(initial_state, config=thread_config) # type: ignore
        
        # Handle execution with approvals
        await execute_agent_with_approvals(thread_config, user_thread_id, result)
        
    except Exception as e:
        error_message = {
            "type": "error",
            "message": str(e),
            "success": False
        }
        await websocket_manager.send_personal_message(error_message, user_thread_id)

async def handle_websocket_approval(message_data: dict, user_thread_id: str):
    """Handle approval response from user"""
    try:
        thread_config = {"configurable": {"thread_id": user_thread_id}}
        
        if message_data.get("approve"):
            # Continue execution
            result = await agent.ainvoke(None, config=thread_config) # type: ignore
            
            # Handle remaining execution with approvals
            await execute_agent_with_approvals(thread_config, user_thread_id, result)
        else:
            # Operation cancelled
            response_message = {
                "type": "response",
                "message": "Operation cancelled by user",
                "success": True
            }
            await websocket_manager.send_personal_message(response_message, user_thread_id)
            
    except Exception as e:
        error_message = {
            "type": "error",
            "message": str(e),
            "success": False
        }
        await websocket_manager.send_personal_message(error_message, user_thread_id)

@app.websocket("/logs")
async def logs_websocket_endpoint(websocket: WebSocket, user_id: str, thread_id: str):
    await websocket.accept()
    
    user_thread_id = f"{user_id}:{thread_id}"
    
    try:
        # Store log connection immediately with user_thread_id from URL params
        websocket_manager.log_connections[user_thread_id] = websocket
        
        # Send connection confirmation
        await websocket_manager.send_log_message(json.dumps({
            "type": "log_connected",
            "user_id": user_id,
            "thread_id": thread_id,
            "user_thread_id": user_thread_id,
            "message": "Log stream connected"
        }), user_thread_id)
        
        # Keep connection alive and listen for disconnect
        while True:
            try:
                # Just wait for messages (ping/pong or disconnect)
                await websocket.receive_text()
            except WebSocketDisconnect:
                break
                
    except WebSocketDisconnect:
        if user_thread_id in websocket_manager.log_connections:
            del websocket_manager.log_connections[user_thread_id]
    except Exception as e:
        await websocket_manager.send_log_message(json.dumps({
            "type": "error",
            "message": f"Log connection error: {str(e)}"
        }), user_thread_id)
        if user_thread_id in websocket_manager.log_connections:
            del websocket_manager.log_connections[user_thread_id]

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.get("/visualize")
async def visualize_agent_graph():
    """Generate and return graph visualization"""
    try:
        if agent is None:
            raise HTTPException(status_code=500, detail="Agent not initialized")
        
        output_path = visualize_graph(agent, "graph_visualization.png")
        
        if output_path is None:
            raise HTTPException(status_code=500, detail="Failed to generate graph visualization")
        
        return {
            "message": "Graph visualization generated successfully",
            "file_path": output_path,
            "success": True
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating visualization: {str(e)}")

def main():
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
