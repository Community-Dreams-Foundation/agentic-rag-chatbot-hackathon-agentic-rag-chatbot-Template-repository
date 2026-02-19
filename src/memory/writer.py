"""Memory writing - writes to USER_MEMORY.md and COMPANY_MEMORY.md"""

from typing import List, Dict, Literal
from pathlib import Path
from datetime import datetime


def write_memory(
    target: Literal["USER", "COMPANY"],
    memory_candidates: List[Dict]
):
    """
    Write memory candidates to appropriate markdown file.
    
    Args:
        target: "USER" or "COMPANY"
        memory_candidates: List of memory dictionaries with "summary" and "type"
    """
    if not memory_candidates:
        return
    
    # Determine file path
    if target == "USER":
        file_path = Path("USER_MEMORY.md")
    elif target == "COMPANY":
        file_path = Path("COMPANY_MEMORY.md")
    else:
        raise ValueError(f"Invalid memory target: {target}")
    
    # Read existing content (if file exists)
    existing_content = ""
    if file_path.exists():
        existing_content = file_path.read_text(encoding="utf-8")
    
    # Prepare new entries
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_entries = []
    
    for candidate in memory_candidates:
        summary = candidate.get("summary", "").strip()
        confidence = candidate.get("confidence", 0.0)
        should_write = candidate.get("should_write", True)
        
        # Only write if should_write is true (should already be filtered, but double-check)
        if not (summary and should_write):
            continue

        # Filter out entries containing "greeting" or "no specific question" (case-insensitive)
        summary_lower = summary.lower()
        if "greeting" in summary_lower or "no specific question" in summary_lower:
            continue

        # Deduplicate: if an entry with the same summary already exists in this file,
        # skip writing it again. This keeps USER/COMPANY memory concise and avoids repeats.
        if summary and summary in existing_content:
            # Summary (or a very close variant) is already present; skip duplicate.
            continue

        entry = f"- **{timestamp}**: {summary} (confidence: {confidence:.2f})\n"
        new_entries.append(entry)
    
    # Append new entries
    if new_entries:
        # Add header if file is new
        if not existing_content or "# " not in existing_content[:100]:
            header = f"# {target} Memory\n\n"
            header += "This file contains selective, high-signal facts extracted from conversations.\n\n"
            header += "---\n\n"
            existing_content = header + existing_content
        
        # Append new entries
        existing_content += "\n".join(new_entries) + "\n"
        
        # Write to file
        file_path.write_text(existing_content, encoding="utf-8")
        print(f"✅ Written {len(new_entries)} memory entries to {file_path}")


def read_memory(target: Literal["USER", "COMPANY"]) -> str:
    """
    Read memory from file.
    
    Args:
        target: "USER" or "COMPANY"
        
    Returns:
        File content as string
    """
    if target == "USER":
        file_path = Path("USER_MEMORY.md")
    elif target == "COMPANY":
        file_path = Path("COMPANY_MEMORY.md")
    else:
        raise ValueError(f"Invalid memory target: {target}")
    
    if file_path.exists():
        return file_path.read_text(encoding="utf-8")
    return ""
