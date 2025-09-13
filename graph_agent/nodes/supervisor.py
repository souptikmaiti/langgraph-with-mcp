from typing import Optional
from ..agent_state import AgentState
from langgraph.types import Command
from llm_model.llm import LLM
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_core.messages import AIMessage
from sn_mcp.sn_mcp_client import get_mcp_client
from ..utils.parameter_extraction import extract_parameters
from vector_store.retrieve_from_chroma import retrieve_docs, retrieve_stats_docs
import json
import logging
from websocket_manager.connection_manager import websocket_manager

# Sample runbooks - in production, these could be loaded from a config file
RUNBOOKS = {
    "topic_backlog_resolution": [
        {"action": "pulsar_admin_subscriptions", "desc": "List all subscriptions for the topic"},
        {"action": "pulsar_admin_topic", "desc": "Fetch backlog stats per subscription"},
        {"action": "analyze", "desc": "Identify subscription with highest message backlog"}, # Single Analysis step
        {"action": "pulsar_admin_topic", "desc": "Unload the identified subscription"} # Resolution
    ],
    "producer_failure_resolution": [
        {"action": "pulsar_admin_topics", "desc": "Check if the topic exists"},
        {"action": "pulsar_admin_topics", "desc": "Fetch topic stats for issues"},
        {"action": "analyze", "desc": "Analyze topic stats for issues"},
        {"action": "pulsar_client_produce", "desc": "Attempt a test message to verify connectivity"}
    ],
    "retention_issue_resolution": [
        {"action": "pulsar_admin_namespace_policy", "desc": "Retrieve retention policy on namespace"},
        {"action": "analyze", "desc": "Inspect current retention/expiry policies"},
        {"action": "pulsar_admin_namespace_policy", "desc": "Update retention settings if needed"}
    ],
    "function_monitoring": [
        {"action": "pulsar_admin_functions", "desc": "List available Pulsar Functions"},
        {"action": "pulsar_admin_functions", "desc": "Get current status and errors"},
        {"action": "analyze", "desc": "Analyze function status and errors"},
        {"action": "pulsar_admin_functions", "desc": "Restart or redeploy function if faulty"}
    ]
}

async def supervisor_node(state: AgentState) -> Command:
    """Supervisor node that orchestrates multi-step operations using runbooks"""
    
    # Check if we're continuing an existing runbook execution
    current_runbook = state.get("current_runbook")
    
    if current_runbook:
        # We're continuing execution - check if we need more steps
        return await continue_runbook_execution(state)
    else:
        # Initial call - determine which runbook to use
        return await select_runbook(state)
    
async def prepare_tool_execution(state: AgentState, tool_name: str, step_desc: Optional[str] = None) -> tuple[str, dict]:
    """Common function to prepare tool execution with parameter extraction"""
    
    try:
        # Get MCP tools to find the tool schema
        cluster = state.get("cluster", "localhost")
        mcp_client = await get_mcp_client(cluster=cluster)
        session = mcp_client.session
        tools = await load_mcp_tools(session)
        
        # Find the tool
        selected_tool = None
        for tool in tools:
            if tool.name == tool_name:
                selected_tool = tool
                break
        
        if not selected_tool:
            raise Exception(f"Tool '{tool_name}' not found in runbook step")
        
        # Extract parameters for this tool - pass step description as current request
        tool_params = await extract_parameters(state["messages"], selected_tool, step_desc)
        
        if tool_params is None:
            raise Exception(f"Could not extract parameters for tool '{tool_name}'")
        
        return tool_name, tool_params
        
    except Exception as e:
        raise Exception(f"Failed to prepare tool execution for '{tool_name}': {e}")

async def select_runbook(state: AgentState) -> Command:
    """Select appropriate runbook based on user query"""
    
    # Get user request from messages
    user_request = ""
    for msg in reversed(state["messages"]):
        if hasattr(msg, 'type') and msg.type == "human":
            user_request = msg.content
            break
    
    # Prepare runbook descriptions for LLM
    runbook_descriptions = {}
    for name, steps in RUNBOOKS.items():
        description = f"{name}: " + " -> ".join([step["desc"] for step in steps])
        runbook_descriptions[name] = description
    
    llm = LLM()
    
    system_prompt = f"""
    You are a Pulsar admin supervisor. Analyze the user's request and select the most appropriate approach.
    
    Available predefined runbooks:
    {json.dumps(runbook_descriptions, indent=2)}
    
    Decision criteria:
    - **single_tool**: Simple operations like "list topics", "get stats", "delete topic"
    - **multi_tool**: Complex operations requiring multiple steps or conditional logic like:
      * "Check if X exists, if not create it"
      * "Find the problem and fix it" 
      * "Fetch multiple things and do something on each of them"
      * "Fetch multiple things and compare them"
      * Operations with "if/then" logic
    - **runbook_name**: If request asking for resolution of a specific issue, and exactly matches a predefined runbook scenario
      * If user is asking for resolution of a specific issue, then only select the runbook if the request exactly matches the runbook name
      * Otherwise go for multi_tool
    
    Examples:
    - "List all topics" → single_tool
    - "Does some pulsar resources (like tenant, namespace, topic) exist? If not create it" → multi_tool
    - "Get all, then do some action on each of them" → multi_tool
    - "Delete topic X" → single_tool
    
    Options:
    - If the request matches a predefined runbook scenario, respond with the runbook name
    - If it's a simple single-tool operation, respond with "single_tool"  
    - If it requires multiple tools or conditional logic, respond with "multi_tool"
    """
    
    user_prompt = f"User request: {user_request}\n\nWhich approach should I use?"
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        selected_approach = response.strip()
        
        if selected_approach == "single_tool":
            return await handle_single_tool(state, user_request) # type: ignore
        elif selected_approach == "multi_tool":
            return await create_dynamic_runbook(state, user_request) # type: ignore
        elif selected_approach in RUNBOOKS:
            # Start predefined runbook execution
            first_step = RUNBOOKS[selected_approach][0]
            
            try:
                tool_name, tool_params = await prepare_tool_execution(state, first_step["action"], first_step["desc"])
                
                return Command(
                    update={
                        "selected_tool": tool_name,
                        "tool_params": tool_params,
                        "current_runbook": selected_approach,
                        "runbook_steps": RUNBOOKS[selected_approach],
                        "current_step": 1,
                        "messages": [AIMessage(
                            content=f"Executing runbook step: {first_step['action']}",
                            additional_kwargs={'desc': first_step['desc']}
                        )]
                    },
                    goto="tool_executor"
                )
            except Exception as e:
                return Command(
                    update={"error_message": str(e)},
                    goto="error_handler"
                )
        else:
            return Command(update={}, goto="intent_parser") # keep for fallback, if vector search fails
            
    except Exception as e:
        return Command(
            update={"error_message": f"Approach selection failed: {e}"},
            goto="error_handler"
        )

async def create_dynamic_runbook(state: AgentState, user_request: str) -> Command:
    """Create a dynamic runbook using vector search"""
    
    try:
        # Retrieve relevant docs from vector store
        relevant_docs = await retrieve_docs(user_request, k=5)
        logging.info(f"Retrieved {len(relevant_docs)} relevant stream native mcp docs from vector store for user request.")
        await websocket_manager.send_log_message(f"Retrieved {len(relevant_docs)} relevant stream native mcp docs from vector store for the user request.", state["user_thread_id"])
        
        # Retrieve stats docs for potential stats-related queries
        stats_docs = await retrieve_stats_docs(user_request, k=10)
        logging.info(f"Retrieved {len(stats_docs)} relevant pulsar stats docs from vector store for user request.")
        await websocket_manager.send_log_message(f"Retrieved {len(stats_docs)} relevant pulsar stats docs from vector store for the user request.", state["user_thread_id"])
        
        # Extract tool information from docs
        tool_context = []
        for doc in relevant_docs:
            tool_context.append({
                "tool_name": doc["metadata"].get("tool_name", "unknown"),
                "content": doc["page_content"][:1000]  # Truncate for context
            })
        
        # Extract stats context
        stats_context = []
        for doc in stats_docs:
            stats_context.append({
                "source": doc["metadata"].get("source", "unknown"),
                "content": doc["page_content"][:500]  # Shorter for stats
            })
        
        llm = LLM()
        
        system_prompt = f"""
        You are a Pulsar admin supervisor creating a multi-step execution plan.
        
        Based on the user request and available tool documentation, create a sequence of steps.
        
        Available tool context:
        {json.dumps(tool_context, indent=2)}
        
        Available Pulsar stats context (use if user is asking about topic stats or specific metrics):
        {json.dumps(stats_context, indent=2)}
        
        If the user is asking about Pulsar topic statistics, metrics, or specific stat fields (like msgRateIn, storageSize, backlogSize, etc.), 
        use pulsar_admin_topic as the action and deduce the description from the Available Pulsar stats context above to understand what information is available and structure your steps accordingly.
        
        Corner cases for topic statistics:
        1. If multiple specific properties are relevant to the user's request, mention all relevant properties in the desc (e.g., "Get topic stats for msgRateIn, msgRateOut, and storageSize")
        2. If you cannot determine the exact field from the stats context and user request, OR if the user explicitly asks for "all stats" or "all fields", then use a comprehensive description like: "Get all topic statistics - topic stats include comprehensive metrics about a topic including message rates, throughput, storage, backlog, publishers, subscriptions, and consumers. User should specify any particular property/metrics/statistics about the topic for focused analysis"
        
        IMPORTANT - Use ONLY these exact tool names as action (no additional suffixes):
        - pulsar_admin_topic
        - pulsar_admin_tenant
        - pulsar_admin_namespace
        - pulsar_admin_subscription
        - pulsar_admin_cluster
        - pulsar_client_consume
        - pulsar_client_produce
        - pulsar_admin_broker_stats
        - pulsar_admin_brokers 
        - pulsar_admin_functions_worker
        - pulsar_admin_functions
        - pulsar_admin_namespace_policy
        - pulsar_admin_nsisolationpolicy
        - pulsar_admin_package
        - pulsar_admin_resourcequota
        - pulsar_admin_schema
        - pulsar_admin_sinks
        - pulsar_admin_sources
        - pulsar_admin_topic_policy
        - analyze
        
        DO NOT append operations like .topics.list or .create - just use the base tool name.
        The tool will determine the specific operation based on the user request.
        
        IMPORTANT - Tool descriptions should NOT contain conditional language:
        - Use direct commands like "List topics in namespace", "Create topic", "Delete topic"
        - Prefer "list" instead of "get" in desc of an action for checking existence of a resource (if possible)
        - Any decision making and conditional language should be in "analyze" step only
        - Tool steps should be straightforward actions without "if/then" logic
        - If the same action is needed for multiple resources of the same type (e.g., multiple topics), structure the steps as: 1) List all resources, 2) Analyze to identify specific resources based on user criteria, 3) Execute the action on each identified resource (this step will be replicated by the analyze step for each resource)
        
        Example for "topic with maximum backlog in namespace":
        Step 1: List topics in namespace
        Step 2: Analyze to identify which topics need stats checking
        Step 3: Get backlog stats for topic (this will be replicated for each topic by the analyze step)
        
        Create a JSON array of steps:
        [
            {{"action": "tool_name", "desc": "Direct action description"}},
            {{"action": "analyze", "desc": "Analyze results and determine next steps"}},
            {{"action": "tool_name", "desc": "Another direct action"}}
        ]
        
        Include "analyze" steps where decisions need to be made based on previous results.
        """
        
        user_prompt = f"User request: {user_request}\n\nCreate a multi-step plan:"
        
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        # Parse the dynamic runbook
        dynamic_steps = json.loads(response.strip())

        logging.info(f"Dynamic Execution Plan: {dynamic_steps}")
        await websocket_manager.send_log_message(f"Dynamic Execution Plan: {dynamic_steps}", state["user_thread_id"])
        
        if not dynamic_steps:
            return Command(update={}, goto="intent_parser") # keep for fallback, if vector search fails
        
        # Start execution with first step
        first_step = dynamic_steps[0]
        
        if first_step["action"] == "analyze":
            return await handle_analyze_step(state, first_step["desc"])
        
        tool_name, tool_params = await prepare_tool_execution(state, first_step["action"], first_step["desc"])
        
        return Command(
            update={
                "selected_tool": tool_name,
                "tool_params": tool_params,
                "current_runbook": "dynamic_runbook",
                "runbook_steps": dynamic_steps,  # Store dynamic runbook
                "current_step": 0,
                "messages": [AIMessage(
                    content=f"Executing dynamic step: {first_step['action']}", 
                    additional_kwargs={'desc': first_step['desc']}
                )]
            },
            goto="tool_executor"
        )
        
    except Exception as e:
        return Command(
            update={"error_message": f"Dynamic runbook creation failed: {e}"},
            goto="error_handler"
        )

async def handle_analyze_step(state: AgentState, step_description: str) -> Command:
    """Handle analyze steps that can modify remaining runbook steps"""
    
    current_runbook = state["current_runbook"]
    analyze_step = state["current_step"] + 1
    runbook_steps = state["runbook_steps"]
    
    # Get conversation history for analysis
    conversation_context = []
    for msg in reversed(state["messages"]):
        if hasattr(msg, 'content') and hasattr(msg, 'type'):
            if msg.type == "human":
                conversation_context.append(f"User: {msg.content}")
            elif msg.type == "ai":
                conversation_context.append(f"Assistant: {msg.content}")
            elif msg.type == "tool":
                conversation_context.append(f"Tool Result: {msg.content}")
    
    chat_history = "\n".join(conversation_context)
    
    # Get remaining steps for modification
    remaining_steps = runbook_steps[analyze_step+1:] # type: ignore
    if len(remaining_steps) == 0:
        return Command(
            update={
                "current_runbook": None,
                "current_step": 0,
                "runbook_steps": None  # Clean up
            },
            goto="response_formatter"
        )
    remaining_steps_json = json.dumps(remaining_steps, indent=2)
    
    llm = LLM()
    
    system_prompt = f"""
    You are a Pulsar admin supervisor analyzing the results of previous runbook steps.
    
    Current runbook: {current_runbook}
    Analysis step: {step_description}
    
    Based on the conversation history and tool results, analyze the situation and modify the remaining runbook steps.
    
    IMPORTANT ANALYSIS RULES:
    1. If analyze step is condition checking, remove conditional language (like "if it exists/doesn't exist") from the remaining steps
    2. Modify descriptions as direct commands with the proper infos discovered from previous step's result. Avoid extra checks/conditional language in the description
    3. Update step descriptions to reflect the actual situation discovered
    4. If you discover partition info, add it to the remaining steps if needed
    5. Remove steps that are no longer needed based on the analysis
    6. If tool results are unclear or ambiguous, keep the remaining steps to ensure the operation completes
    7. Only remove steps if you're certain they're no longer needed
    8. REPLICATE STEPS: If multiple resources (topics, subscriptions, etc.) satisfy the condition, replicate the next action step for each resource with specific details
    
    Examples of replication:
    - If analysis finds 3 topics need deletion, create 3 separate delete steps
    - If analysis finds 2 subscriptions need reset, create 2 separate reset steps
    - Each replicated step should have specific resource names/details
    
    Available tool actions: pulsar_admin_topic, pulsar_admin_tenant, pulsar_admin_namespace, pulsar_admin_subscription, pulsar_admin_cluster, pulsar_client_consume, pulsar_client_produce, pulsar_admin_broker_stats, pulsar_admin_brokers, pulsar_admin_functions_worker, pulsar_admin_functions, pulsar_admin_namespace_policy, pulsar_admin_nsisolationpolicy, pulsar_admin_package, pulsar_admin_resourcequota, pulsar_admin_schema, pulsar_admin_sinks, pulsar_admin_sources, pulsar_admin_topic_policy
    
    Respond with ONLY a JSON array of the modified remaining steps (can be more than original if replicated):
    [
        {{"action": "tool_name", "desc": "Direct command for resource 1 with specific details of resource 1"}},
        {{"action": "tool_name", "desc": "Direct command for resource 2 with specific details of resource 2"}},
        {{"action": "tool_name", "desc": "Direct command for resource 3 with specific details of resource 3"}},
        ...
    ]
    
    If no further steps are needed, respond with an empty array: []
    """
    
    user_prompt = f"""
    Conversation history:
    {chat_history}
    
    Current remaining steps:
    {remaining_steps_json}
    
    Analyze the results and provide the modified remaining steps:
    """
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        # Parse the modified steps
        modified_steps = json.loads(response.strip())
        
        # Update the runbook with modified steps
        new_runbook = runbook_steps[:analyze_step+1] + modified_steps # type: ignore
        
        # Store the modified runbook in state (we'll need a new state field for this)
        analysis_message = f"Analysis complete: {step_description}"
        if len(modified_steps) == 0:
            analysis_message += " - No further steps needed."
        else:
            analysis_message += f" - {len(modified_steps)} steps remaining."
        logging.info(f"Analysis message: {analysis_message}")
        await websocket_manager.send_log_message(f"Analysis message: {analysis_message}", state["user_thread_id"])
        logging.info(f"New runbook: {new_runbook}")
        await websocket_manager.send_log_message(f"New runbook: {new_runbook}", state["user_thread_id"])
        
        return Command(
            update={
                "runbook_steps": new_runbook,
                "current_step": analyze_step, # as we are going to continue_runbook_execution, we need to point to the analyze_step again, because we incremented it by 1 in continue_runbook_execution
                "messages": [AIMessage(content=analysis_message)]
            },
            goto="supervisor"  # Continue with next step
        )
        
    except Exception as e:
        return Command(
            update={"error_message": f"Analysis step failed: {e}"},
            goto="error_handler"
        )

async def continue_runbook_execution(state: AgentState) -> Command:
    """Continue executing the current runbook"""
    
    next_step = state["current_step"] + 1
    runbook_steps = state["runbook_steps"]
    
    # Check if we've completed all steps
    if next_step >= len(runbook_steps): # type: ignore
        # Runbook completed - format final response
        return Command(
            update={
                "current_runbook": None,
                "current_step": 0,
                "runbook_steps": None  # Clean up
            },
            goto="response_formatter"
        )
    
    # Get the next step
    step_to_execute = runbook_steps[next_step] # type: ignore
    
    # Check if this is an analyze step
    if step_to_execute["action"] == "analyze":
        return await handle_analyze_step(state, step_to_execute["desc"])
    
    try:
        # Prepare tool execution for regular steps
        tool_name, tool_params = await prepare_tool_execution(state, step_to_execute["action"], step_to_execute["desc"])
        
        return Command(
            update={
                "selected_tool": tool_name,
                "tool_params": tool_params,
                "current_step": next_step,
                "messages": [AIMessage(
                    content=f"Executing runbook step: {step_to_execute['action']}", 
                    additional_kwargs={'desc': step_to_execute['desc']}
                )]
            },
            goto="tool_executor"
        )
    except Exception as e:
        return Command(
            update={"error_message": str(e)},
            goto="error_handler"
        )

async def handle_single_tool(state: AgentState, user_request: str) -> Command:
    """Handle single tool operations directly"""
    
    try:
        # Select tool using vector search
        tool_selection_response = await select_tool_for_single_operation(user_request, state["user_thread_id"])
        
        if not tool_selection_response or not tool_selection_response["action"]:
            return Command(
                update={"error_message": "Could not determine which tool to use"},
                goto="error_handler"
            )
        if tool_selection_response["action"] == "unknown":
            return Command(
                update={"error_message": "I don't understand your request. Please ask me about pulsar operations only."},
                goto="error_handler"
            )
        
        # Extract parameters
        tool_name, tool_params = await prepare_tool_execution(state, tool_selection_response["action"], None)
        
        if tool_params is None:
            return Command(
                update={"error_message": "Could not extract tool parameters"},
                goto="error_handler"
            )
        
        return Command(
            update={
                "selected_tool": tool_name,
                "tool_params": tool_params,
                "current_runbook": "single_tool",
                "runbook_steps": [tool_selection_response],
                "current_step": 0,
                "messages": [AIMessage(
                    content=f"Executing single tool operation: {tool_selection_response['action']}", 
                    additional_kwargs={'desc': tool_selection_response['desc']}
                )]
            },
            goto="tool_executor"
        )
        
    except Exception as e:
        return Command(
            update={"error_message": f"Single tool handling failed: {e}"},
            goto="error_handler"
        )

async def select_tool_for_single_operation(user_request: str, user_thread_id: str) -> Optional[dict]:
    """Select tool for single operation using vector search"""
    
    try:
        # Retrieve relevant docs from vector store
        relevant_docs = await retrieve_docs(user_request, k=5)
        logging.info(f"Retrieved {len(relevant_docs)} relevant stream native mcp docs from vector store for user request.")
        await websocket_manager.send_log_message(f"Retrieved {len(relevant_docs)} relevant stream native mcp docs from vector store for the user request.", user_thread_id)

        # Retrieve stats docs for potential stats-related queries
        stats_docs = await retrieve_stats_docs(user_request, k=10)
        logging.info(f"Retrieved {len(stats_docs)} relevant pulsar stats docs from vector store for user request.")
        await websocket_manager.send_log_message(f"Retrieved {len(stats_docs)} relevant pulsar stats docs from vector store for the user request.", user_thread_id)
        
        # Extract tool information from docs
        tool_context = []
        for doc in relevant_docs:
            tool_name = doc["metadata"].get("tool_name", "unknown")
            tool_context.append({
                "tool_name": tool_name,
                "content": doc["page_content"][:500]  # Shorter for single tool
            })
        
        # Extract stats context
        stats_context = []
        for doc in stats_docs:
            stats_context.append({
                "source": doc["metadata"].get("source", "unknown"),
                "content": doc["page_content"][:500]
            })
        
        llm = LLM()
        
        system_prompt = f"""
        You are a Pulsar admin assistant. Create a single-step execution plan for the user's request.
        
        Available tool context from documentation:
        {json.dumps(tool_context, indent=2)}
        
        Available Pulsar stats context (use if user is asking about topic stats or specific metrics):
        {json.dumps(stats_context, indent=2)}
        
        If the user is asking about Pulsar topic statistics, metrics, or specific stat fields (like msgRateIn, storageSize, backlogSize, etc.), 
        use pulsar_admin_topic as the action and deduce the description from the Available Pulsar stats context above to understand what information is available and structure your steps accordingly.
        
        Corner cases for topic statistics:
        1. If multiple specific properties are relevant to the user's request, mention all relevant properties in the desc (e.g., "Get topic stats for msgRateIn, msgRateOut, and storageSize")
        2. If you cannot determine the exact field from the stats context and user request, OR if the user explicitly asks for "all stats" or "all fields", then use a comprehensive description like: "Get all topic statistics - topic stats include comprehensive metrics about a topic including message rates, throughput, storage, backlog, publishers, subscriptions, and consumers. User should specify any particular property/metrics/statistics about the topic for focused analysis"
        
        IMPORTANT - Use ONLY these exact tool names as action (no additional suffixes):
        - pulsar_admin_topic
        - pulsar_admin_tenant
        - pulsar_admin_namespace
        - pulsar_admin_subscription
        - pulsar_admin_cluster
        - pulsar_client_consume
        - pulsar_client_produce
        - pulsar_admin_broker_stats
        - pulsar_admin_brokers 
        - pulsar_admin_functions_worker
        - pulsar_admin_functions
        - pulsar_admin_namespace_policy
        - pulsar_admin_nsisolationpolicy
        - pulsar_admin_package
        - pulsar_admin_resourcequota
        - pulsar_admin_schema
        - pulsar_admin_sinks
        - pulsar_admin_sources
        - pulsar_admin_topic_policy
        
        DO NOT append operations like .topics.list or .create - just use the base tool name.
        The tool will determine the specific operation based on the user request.
        
        Guidelines:
        - For topic operations (stats, info, create, delete, etc.), use pulsar_admin_topic
        - For broker-level stats, use pulsar_admin_broker_stats  
        - For namespace operations, use pulsar_admin_namespace
        - For subscription operations (list subscriptions, manage subscriptions), use pulsar_admin_subscription
        - For function operations, use pulsar_admin_functions
        - For producing/consuming messages, use pulsar_client_produce/pulsar_client_consume
        
        Create a JSON object with a single step (NO analyze step needed):
        {{"action": "tool_name", "desc": "Direct action description"}}
        
        If the user's request cannot be handled by any of the available tools, or if the question is irrelevant to Pulsar administration, respond with {{"action": "unknown", "desc": "Cannot handle this request"}}.
        
        Respond with ONLY the JSON object, nothing else.
        """
        
        user_prompt = f"User request: {user_request}\n\nCreate a single-step operation:"
        
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        # Parse the JSON response
        step_dict = json.loads(response.strip())
        logging.info(f"Single tool selection response: {step_dict}")
        await websocket_manager.send_log_message(f"Single tool selection response: {step_dict}", user_thread_id)
        return step_dict
            
    except Exception as e:
        logging.error(f"Tool selection failed: {e}")
        return None
