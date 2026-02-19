"""Memory extraction logic - identifies high-signal facts from conversations"""

from typing import List, Dict
from langchain_core.messages import BaseMessage
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
import json

from src.config import OLLAMA_MODEL, OLLAMA_BASE_URL


# Initialize LLM (lazy loaded)
_llm = None


def get_llm():
    """Get or create Ollama LLM instance"""
    global _llm
    if _llm is None:
        _llm = OllamaLLM(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL
        )
    return _llm


def extract_memory_candidates(
    messages: List[BaseMessage],
    query: str,
    answer: str
) -> List[Dict]:
    """
    Extract high-signal facts from conversation that should be remembered.
    
    Rules:
    - Selective (no transcript dumping)
    - High-signal and reusable
    - Avoid secrets/PII
    
    Args:
        messages: Conversation history
        query: Current query
        answer: Current answer
        
    Returns:
        List of memory candidate dictionaries
    """
    # Only extract if conversation has meaningful content
    # Need at least: user message + assistant answer
    if not messages or len(messages) < 2:
        return []
    
    # Also check if we have both query and answer (even if messages count is low)
    # This handles the case where messages might not be fully populated
    if not query or not answer:
        # If we don't have query/answer, we can't extract meaningful memory
        return []
    
    # Build conversation context (last few messages)
    # Also include query and answer directly for better extraction
    conversation_parts = []
    
    # Add messages if available
    if messages:
        for msg in messages[-4:]:  # Last 4 messages
            role = "User" if isinstance(msg, BaseMessage) and hasattr(msg, 'content') else "Assistant"
            content = msg.content if hasattr(msg, 'content') else str(msg)
            conversation_parts.append(f"{role}: {content}")
    
    # Also add query and answer directly (in case messages aren't fully set up)
    if query:
        conversation_parts.append(f"User: {query}")
    if answer:
        conversation_parts.append(f"Assistant: {answer}")
    
    conversation_text = "\n".join(conversation_parts)
    
    # Use LLM to extract memory-worthy facts
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a memory extraction system. Analyze the conversation and identify high-signal facts worth remembering.

Rules:
1. Extract ONLY facts that are:
   - User preferences (e.g., "prefers weekly summaries on Mondays", "likes bullet points", "needs detailed explanations")
   - User role/context (e.g., "User is a Project Finance Analyst", "User is a data scientist")
   - Reusable patterns (e.g., "Asset Management interfaces with Project Finance")
   - Important workflows or bottlenecks

2. DO NOT extract:
   - Raw conversation transcripts
   - Secrets, passwords, or sensitive data
   - Temporary or context-specific information
   - Questions without answers
   - The actual question being asked (only extract preferences/role/patterns mentioned)

3. For each fact, classify as:
   - "user_preference" or "user_role" -> target: "USER"
   - "workflow" or "pattern" -> target: "COMPANY"

4. Only include facts with should_write: true (high confidence and high-signal)

5. IMPORTANT: Extract facts from the QUERY itself if it contains user information. For example:
   - "I'm a data scientist..." -> Extract: "User is a data scientist"
   - "I like detailed explanations..." -> Extract: "User prefers detailed explanations"
   - "I need bullet points..." -> Extract: "User prefers bullet points over paragraphs"

Return JSON array with format (use double curly braces to escape):
[
  {{
    "should_write": true/false,
    "target": "USER" | "COMPANY",
    "summary": "Brief fact summary",
    "confidence": 0.0-1.0
  }}
]

Only return facts where should_write is true. If no high-signal facts found, return empty array [].

IMPORTANT: Return valid JSON only, no markdown code blocks or extra text. """),
        ("human", f"""Conversation:
{conversation_text}

Current Query: {query}
Current Answer: {answer}

IMPORTANT: Extract facts from BOTH the query and the conversation. The query itself may contain user preferences, role information, or organizational patterns that should be remembered.""")
    ])
    
    try:
        llm = get_llm()
        chain = prompt | llm
        response = chain.invoke({})
        
        # Parse response
        response_text = response if isinstance(response, str) else (response.content if hasattr(response, 'content') else str(response))
        
        # Try to extract JSON from response
        # LLM might wrap JSON in markdown code blocks or return text with JSON
        json_text = None
        
        # Method 1: Look for JSON in markdown code blocks
        if "```json" in response_text:
            json_start = response_text.find("```json") + 7
            json_end = response_text.find("```", json_start)
            if json_end > json_start:
                json_text = response_text[json_start:json_end].strip()
        elif "```" in response_text:
            json_start = response_text.find("```") + 3
            json_end = response_text.find("```", json_start)
            if json_end > json_start:
                json_text = response_text[json_start:json_end].strip()
        
        # Method 2: Look for JSON array pattern [ ... ]
        if not json_text:
            # Find first [ and matching ]
            start_idx = response_text.find('[')
            if start_idx != -1:
                # Find matching closing bracket
                bracket_count = 0
                end_idx = start_idx
                for i in range(start_idx, len(response_text)):
                    if response_text[i] == '[':
                        bracket_count += 1
                    elif response_text[i] == ']':
                        bracket_count -= 1
                        if bracket_count == 0:
                            end_idx = i + 1
                            break
                if end_idx > start_idx:
                    json_text = response_text[start_idx:end_idx].strip()
        
        # Method 3: Try parsing the whole response
        if not json_text:
            json_text = response_text.strip()
        
        # Parse JSON
        candidates = []
        if json_text:
            try:
                parsed = json.loads(json_text)
                if isinstance(parsed, list):
                    candidates = parsed
                elif isinstance(parsed, dict) and "candidates" in parsed:
                    candidates = parsed["candidates"]
                elif isinstance(parsed, dict):
                    # Single candidate object
                    candidates = [parsed]
            except json.JSONDecodeError:
                # Try to extract JSON objects manually
                import re
                # Look for JSON-like objects
                json_pattern = r'\{[^{}]*"summary"[^{}]*\}'
                matches = re.findall(json_pattern, response_text, re.DOTALL)
                for match in matches:
                    try:
                        candidate = json.loads(match)
                        if isinstance(candidate, dict):
                            candidates.append(candidate)
                    except:
                        pass
        
        # Filter: only include candidates with should_write=true and confidence > 0.7
        filtered = []
        for c in candidates:
            # Check if it's a valid candidate
            if not isinstance(c, dict):
                continue
            
            # Check should_write (default to True if not present, but confidence must be high)
            should_write = c.get("should_write", True)
            confidence = c.get("confidence", 0.0)
            
            # Only include if should_write is True and confidence is high
            if should_write and confidence > 0.7:
                # Ensure required fields
                if c.get("target") in ("USER", "COMPANY") and c.get("summary"):
                    # Normalize target to uppercase
                    c["target"] = c["target"].upper()
                    filtered.append(c)
        
        return filtered
        
    except Exception as e:
        # On error, return empty (don't break the flow)
        print(f"Memory extraction error: {e}")
        return []
