from langgraph.types import Command
from langgraph.graph import END
from ..agent_state import AgentState
from langchain_core.messages import AIMessage
from llm_model.llm import LLM

def response_formatting_node(state: AgentState) -> Command:
    """Format raw MCP response into user-friendly text"""
    
    tool_and_ai_msgs = []
    user_request = ""
    step_counter = 1
    
    # Prepare Tool results and AI messages until the last Human Message
    for msg in reversed(state["messages"]):
        if hasattr(msg, 'type'):
            if msg.type == "tool":
                tool_content = str(msg.content)
                tool_and_ai_msgs.insert(0, f"{step_counter}.Tool Result: {tool_content}")
                step_counter += 1
            elif msg.type == "human" and user_request == "":
                user_request = msg.content
            elif msg.type == "ai":
                ai_content = str(msg.content)
                if hasattr(msg, 'additional_kwargs') and msg.additional_kwargs.get('desc'):
                    ai_content += " " + msg.additional_kwargs['desc']
                tool_and_ai_msgs.insert(0, f"{step_counter}.AI Message: {ai_content}")
                step_counter += 1
        
        # Break if we found user request as this indicates we have reached the initial user query for current conversation
        if user_request != "":
            break
    
    # Convert list to string
    steps_executed = "\n".join(tool_and_ai_msgs)
    
    # Check if this is a stats operation from pulsar_admin_topic. Skip LLM formatting to avoid token limits
    # if (state.get("selected_tool", "") == "pulsar_admin_topic" and 
    #     state.get("tool_params", {}).get("operation") == "stats"):
        
    #     # Return stats directly without LLM formatting to avoid token limits
    #     formatted_response = f"Topic statistics retrieved successfully:\n\n{tool_result}"
        
    #     return Command(
    #         update={
    #             "messages": [AIMessage(content=formatted_response)]
    #         },
    #         goto=END
    #     )
    
    llm = LLM()
    
    system_prompt = """
    You are a Pulsar admin assistant. Format the raw tool result into a user-friendly response.
    
    Guidelines:
    - Use clear, concise language
    - Add relevant context and explanations
    - Use formatting (bullets, tables) when helpful
    - Highlight important information
    - If AI message contains any suggestion/clarification/additional info, include it in the response
    - If there are errors, explain them clearly
    """
    
    user_prompt = f"""
    User asked: {user_request}
    
    Steps Executed by Agent:
    {steps_executed}
    
    Please format this into a helpful response for the user.
    """
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])
    
    return Command(
        update={
            "messages": [AIMessage(content=response)]
        },
        goto=END
    )
