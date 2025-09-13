from langgraph.types import Command
from langgraph.graph import END
from langchain_core.messages import AIMessage
from ..agent_state import AgentState
from llm_model.llm import LLM

def error_handling_node(state: AgentState) -> Command:
    """Handle errors and provide user-friendly error messages"""
    
    error_message = state.get("error_message", "Unknown error occurred")
    
    # Get the last human message for user request context
    user_request = "No user request"
    for msg in reversed(state["messages"]):
        if hasattr(msg, 'type') and msg.type == "human":
            user_request = msg.content
            break
    
    # Categorize error types for better responses
    error_category = categorize_error(error_message) # type: ignore
    
    # Generate user-friendly error response
    friendly_message = generate_friendly_error_message(error_category, error_message, user_request) # type: ignore
    
    return Command(
        update={
            "messages": [AIMessage(content=friendly_message)]
        },
        goto=END
    )

def categorize_error(error_message: str) -> str:
    """Categorize error for appropriate response"""
    error_lower = error_message.lower()
    
    if "connect" in error_lower or "connection" in error_lower:
        return "connection_error"
    elif "tool" in error_lower and "not found" in error_lower:
        return "tool_not_found"
    elif "parse" in error_lower or "intent" in error_lower:
        return "parsing_error"
    elif "permission" in error_lower or "unauthorized" in error_lower:
        return "permission_error"
    elif "timeout" in error_lower:
        return "timeout_error"
    elif "invalid" in error_lower or "parameter" in error_lower:
        return "parameter_error"
    else:
        return "general_error"

def generate_friendly_error_message(category: str, error_message: str, user_request: str) -> str:
    """Generate user-friendly error messages based on category"""
    
    base_messages = {
        "connection_error": {
            "title": "🔌 Connection Issue",
            "message": "I'm having trouble connecting to the Pulsar admin server.",
            "suggestions": [
                "Check if the Pulsar cluster is running",
                "Verify your connection settings",
                "Try again in a moment"
            ]
        },
        "tool_not_found": {
            "title": "🔧 Tool Not Available",
            "message": "The requested operation isn't available right now.",
            "suggestions": [
                "Check if you have the right permissions",
                "Try a different operation",
                "Contact your administrator if this persists"
            ]
        },
        "parsing_error": {
            "title": "❓ Request Not Understood",
            "message": "I couldn't understand what you're asking for.",
            "suggestions": [
                "Try rephrasing your request",
                "Be more specific about what you want to do",
                "Use commands like 'list topics' or 'get topic stats'"
            ]
        },
        "permission_error": {
            "title": "🔒 Permission Denied",
            "message": "You don't have permission to perform this operation.",
            "suggestions": [
                "Check your user permissions",
                "Contact your administrator",
                "Try a read-only operation instead"
            ]
        },
        "timeout_error": {
            "title": "⏱️ Request Timed Out",
            "message": "The operation took too long to complete.",
            "suggestions": [
                "The cluster might be under heavy load",
                "Try again in a moment",
                "Consider using a more specific query"
            ]
        },
        "parameter_error": {
            "title": "⚠️ Invalid Parameters",
            "message": "There's an issue with the request parameters.",
            "suggestions": [
                "Check your topic/namespace names",
                "Ensure all required parameters are provided",
                "Verify the format of your request"
            ]
        },
        "general_error": {
            "title": "❌ Something Went Wrong",
            "message": "An unexpected error occurred.",
            "suggestions": [
                "Try your request again",
                "Contact support if this continues",
                "Check the system status"
            ]
        }
    }
    
    error_info = base_messages.get(category, base_messages["general_error"])
    
    # Build the response
    response_parts = [
        f"**{error_info['title']}**",
        "",
        error_info['message'],
        "",
        f"**Your request:** {user_request}",
        "",
        "**Suggestions:**"
    ]
    
    for suggestion in error_info['suggestions']:
        response_parts.append(f"• {suggestion}")
    
    # Add technical details for debugging (optional)
    if should_include_technical_details(category):
        response_parts.extend([
            "",
            "**Technical details:**",
            f"```{error_message}```"
        ])
    
    return "\n".join(response_parts)

def should_include_technical_details(category: str) -> bool:
    """Determine if technical details should be included"""
    # Include technical details for certain error types
    return category in ["connection_error", "tool_not_found", "general_error"]

# Alternative: LLM-powered error handling for more sophisticated responses
def llm_error_handling_node(state: AgentState) -> Command:
    """Use LLM to generate contextual error responses"""
    
    error_message = state.get("error_message", "Unknown error occurred")
    
    # Get the last human message for user request context
    user_request = "No user request"
    for msg in reversed(state["messages"]):
        if hasattr(msg, 'type') and msg.type == "human":
            user_request = msg.content
            break
    
    llm = LLM()
    
    system_prompt = """
    You are a helpful Pulsar admin assistant. A user encountered an error while trying to use the system.
    
    Your job is to:
    1. Explain what went wrong in simple terms
    2. Provide actionable suggestions to fix the issue
    3. Be empathetic and helpful
    4. Use appropriate emojis to make the response friendly
    
    Keep responses concise but informative.
    """
    
    user_prompt = f"""
    The user asked: "{user_request}"
    
    But encountered this error: {error_message}
    
    Please provide a helpful response that explains the issue and suggests next steps.
    """
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        friendly_message = response
        
    except Exception as llm_error:
        # Fallback to simple error message if LLM fails
        friendly_message = f"""
**❌ Something Went Wrong**

I encountered an error while processing your request: "{user_request}"

**Error details:** {error_message}

**Suggestions:**
• Try your request again
• Check if your parameters are correct
• Contact support if this continues
        """.strip()
    
    return Command(
        update={
            "messages": [AIMessage(content=friendly_message)]
        },
        goto=END
    )
