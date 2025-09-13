from typing import List, Dict, Any, Optional
from langchain_core.messages import AnyMessage
from llm_model.llm import LLM
from jsonpath_ng import parse
import json

def extract_stats_from_json(messages: List[AnyMessage], tool_result: str) -> Optional[Dict[str, Any]]:
    """Helper method to extract specific data from stats JSON using LLM-determined JSONPaths"""
    
    # Get user request from messages - prioritize AI message desc, fallback to human message
    # As in supervisor node already extracted actual stats field from user req and stored in the additional_kwargs['desc']
    user_request = ""
    
    # First try to get from last AI message's additional_kwargs['desc']
    for msg in reversed(messages):
        if hasattr(msg, 'type') and msg.type == "ai":
            if hasattr(msg, 'additional_kwargs') and msg.additional_kwargs.get('desc'):
                user_request = msg.additional_kwargs['desc']
                break
    
    # Fallback to last human message if no desc found
    if not user_request:
        for msg in reversed(messages):
            if hasattr(msg, 'type') and msg.type == "human":
                user_request = msg.content
                break
    
    if not user_request:
        return None
    
    # Parse the stats JSON
    try:
        stats_json = json.loads(tool_result)
    except json.JSONDecodeError:
        return None
    
    # Step 1: Ask LLM for JSONPaths based on user query
    jsonpaths = _get_jsonpaths_from_llm(user_request) # type: ignore
    
    if not jsonpaths:
        return None
    
    # Handle special case for all fields
    if jsonpaths == ["*"]:
        return {"all_stats": stats_json}
    
    # Step 2: Extract data using each JSONPath
    result = {}
    for jsonpath in jsonpaths:
        extracted_data = _extract_with_jsonpath(stats_json, jsonpath)
        if extracted_data is not None:
            result[jsonpath] = extracted_data
    
    return result if result else None

def _get_jsonpaths_from_llm(user_request: str) -> List[str]:
    """Step 1: Get list of JSONPaths from LLM based on user query and stats schema"""
    
    llm = LLM()
    
    system_prompt = """
    You are a Pulsar stats JSON expert. Based on the user's query and the Pulsar topic stats JSON schema, 
    provide the exact JSONPath expressions to extract the requested data.
    
    Pulsar Topic Stats JSON Schema:
    {
      "msgRateIn": ...,
      "msgThroughputIn": ...,
      "msgRateOut": ...,
      "msgThroughputOut": ...,
      "averageMsgSize": ...,
      "storageSize": ...,
      "publishers": [
        {
          "msgRateIn": ...,
          "msgThroughputIn": ...,
          "averageMsgSize": ...,
          "producerId": ...,
          "producerName": ...,
          "address": ...,
          "connectedSince": ...,
          "chunkedMessageRate": ...,
        }
      ],
      "subscriptions": {
        "subscription-name": {
          "msgRateOut": ...,
          "msgThroughputOut": ...,
          "bytesOutCounter": ...,
          "msgOutCounter": ...,
          "msgRateRedeliver": ...,
          "chuckedMessageRate": ...,
          "chunkedMessageRate": ...,
          "msgBacklog": ...,
          "msgBacklogNoDelayed": ...,
          "blockedSubscriptionOnUnackedMsgs": ...,
          "msgDelayed": ...,
          "unackedMessages": ...,
          "msgRateExpired": ...,
          "lastExpireTimestamp": ...,
          "lastConsumedFlowTimestamp": ...,
          "lastConsumedTimestamp": ...,
          "lastAckedTimestamp": ...,
          "consumers": [
            {
              "msgRateOut": ...,
              "msgThroughputOut": ...,
              "availablePermits": ...,
              "consumerName": ...,
              "address": ...,
              "connectedSince": ...
            }
          ],
          "isDurable": ...,
          "isReplicated": ...
        }
      },
      "replication": {},
      "metadata": {
        "partitions": ...
      },
      "partitions": {}
    }
    
    Common JSONPath patterns:
    - Topic message rates: $.msgRateIn, $.msgRateOut
    - Topic throughput: $.msgThroughputIn, $.msgThroughputOut
    - Storage and backlog: $.storageSize, $.backlogSize
    - Message counters: $.msgInCounter, $.msgOutCounter, $.bytesInCounter, $.bytesOutCounter
    - Publisher stats: $.publishers[*].msgRateIn, $.publishers[*].chunkedMessageRate
    - Subscription backlog: $.subscriptions.*.msgBacklog, $.subscriptions.*.msgBacklogNoDelayed
    - Subscription stats: $.subscriptions.*.msgRateOut, $.subscriptions.*.unackedMessages
    - All subscription names: $.subscriptions.*~
    - Consumer stats: $.subscriptions.*.consumers[*].msgRateOut
    - Partition count: $.metadata.partitions
    - Specific subscription: $.subscriptions['my-subscription'].msgBacklog
    
    Respond with ONLY a JSON array of JSONPath expressions, nothing else.
    Examples: ["$.msgRateIn", "$.msgRateOut"] or ["$.subscriptions.*.msgBacklog", "$.storageSize"]
    """
    
    user_prompt = f"User query: {user_request}\n\nWhat JSONPaths should I use?\n\nNote: If the user is asking for all stats/fields/metrics, return [\"*\"] to indicate all fields should be extracted."
    
    try:
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ])
        
        # Parse the JSON array response
        jsonpaths = json.loads(response.strip())
        return jsonpaths if isinstance(jsonpaths, list) else []
        
    except (json.JSONDecodeError, Exception) as e:
        print(f"LLM JSONPath extraction failed: {e}")
        return []

def _extract_with_jsonpath(data: dict, jsonpath_expr: str):
    """Step 2: Extract data using jsonpath-ng"""
    
    try:
        parsed_expr = parse(jsonpath_expr)
        matches = parsed_expr.find(data)
        
        if not matches:
            return None
        
        # Return single value or list based on matches
        if len(matches) == 1:
            return matches[0].value
        else:
            return [match.value for match in matches]
            
    except Exception as e:
        print(f"JSONPath extraction failed: {e}")
        return None

