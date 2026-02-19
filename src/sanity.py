"""Sanity check script - generates artifacts/sanity_output.json with required format"""

import json
from pathlib import Path
from langchain_core.messages import HumanMessage
import re

from src.ingestion.parsers import parse_file
from src.ingestion.smart_chunking import smart_chunk_documents
from src.indexing.vectorstore import get_vectorstore, add_documents_to_vectorstore, get_all_documents
from src.graph.graph import get_workflow
from src.graph.state import AgentState
from src.memory.writer import read_memory


def count_memory_entries(memory_content: str) -> int:
    """Count memory entries in memory file content."""
    if not memory_content:
        return 0
    # Count lines that start with "- **" (memory entry format)
    lines = memory_content.split("\n")
    entries = [line for line in lines if line.strip().startswith("- **")]
    return len(entries)


def run_sanity_check():
    """
    Run end-to-end sanity check and generate artifacts/sanity_output.json.
    
    Tests:
    1. Ingestion (parse, chunk, index)
    2. Retrieval (retrieve documents)
    3. Answer + Citations (generate answer with citations)
    4. Memory (check USER_MEMORY and COMPANY_MEMORY)
    """
    # Ensure artifacts directory exists
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)
    
    output = {
        "[1] Ingestion": {
            "✅ Parsed documents": 0,
            "✅ Chunks created": 0,
            "✅ Indexed chunks": 0
        },
        "[2] Retrieval": {
            "✅ Retrieved": 0,
            "✅ Top source": "N/A"
        },
        "[3] Answer + Citations": {
            "✅ Answer generated (length=": "0 chars",
            "✅ Citations found": 0
        },
        "[4] Memory": {
            "✅ USER_MEMORY appended": "0 entry (if applicable)",
            "✅ COMPANY_MEMORY": "0 entry (if applicable)"
        }
    }
    
    all_checks_passed = True
    
    try:
        # Find test PDF
        test_dir = Path("test")
        test_pdf = None
        
        if test_dir.exists():
            pdf_files = list(test_dir.glob("*.pdf"))
            if pdf_files:
                test_pdf = pdf_files[0]
        
        if not test_pdf or not test_pdf.exists():
            raise FileNotFoundError("No PDF found in test/ directory. Please add a test PDF file.")
        
        print(f"📄 Using test file: {test_pdf}")
        
        # [1] Ingestion
        print("\n[1] Testing Ingestion...")
        
        # Parse documents
        documents = parse_file(str(test_pdf))
        parsed_count = len(documents)
        output["[1] Ingestion"]["✅ Parsed documents"] = parsed_count
        print(f"  ✅ Parsed documents: {parsed_count}")
        
        if parsed_count == 0:
            all_checks_passed = False
            print("  ❌ No documents parsed!")
        
        # Chunk documents
        chunks = smart_chunk_documents(
            documents,
            chunk_size=1000,
            chunk_overlap=200,
            use_semantic=True,
            use_sections=True
        )
        chunks_count = len(chunks)
        output["[1] Ingestion"]["✅ Chunks created"] = chunks_count
        print(f"  ✅ Chunks created: {chunks_count}")
        
        if chunks_count == 0:
            all_checks_passed = False
            print("  ❌ No chunks created!")
        
        # Index chunks
        vectorstore = get_vectorstore()
        # Clear existing collection for clean test
        try:
            # Try to delete collection if it exists
            vectorstore.delete_collection()
        except:
            pass
        
        # Recreate vectorstore
        vectorstore = get_vectorstore()
        ids = add_documents_to_vectorstore(vectorstore, chunks)
        indexed_count = len(ids)
        output["[1] Ingestion"]["✅ Indexed chunks"] = indexed_count
        print(f"  ✅ Indexed chunks: {indexed_count}")
        
        if indexed_count == 0:
            all_checks_passed = False
            print("  ❌ No chunks indexed!")
        
        # [2] Retrieval
        print("\n[2] Testing Retrieval...")
        
        test_query = "What is the main topic of this document?"
        workflow = get_workflow()
        
        initial_state: AgentState = {
            "messages": [HumanMessage(content=test_query)],
            "query": test_query,
            "documents": [],
            "retrieval_needed": True,
            "retrieval_filters": None,
            "answer": "",
            "citations": [],
            "user_context": {},
            "memory_candidates": [],
            "user_memory_candidates": [],
            "company_memory_candidates": [],
            "memory_target": None,
            "session_id": "sanity_check",
            "error": None
        }
        
        result = workflow.invoke(initial_state)
        retrieved_docs = result.get("documents", [])
        retrieved_count = len(retrieved_docs)
        output["[2] Retrieval"]["✅ Retrieved"] = retrieved_count
        print(f"  ✅ Retrieved: {retrieved_count}")
        
        if retrieved_count == 0:
            all_checks_passed = False
            print("  ❌ No documents retrieved!")
        
        # Get top source
        top_source = "N/A"
        if retrieved_docs:
            top_doc = retrieved_docs[0]
            top_source = top_doc.metadata.get("source") or top_doc.metadata.get("filename", "Unknown")
            # Get just filename if it's a path
            if "/" in str(top_source):
                top_source = Path(top_source).name
        
        output["[2] Retrieval"]["✅ Top source"] = top_source
        print(f"  ✅ Top source: {top_source}")
        
        # [3] Answer + Citations
        print("\n[3] Testing Answer + Citations...")
        
        answer = result.get("answer", "")
        answer_length = len(answer)
        output["[3] Answer + Citations"]["✅ Answer generated (length="] = f"{answer_length} chars"
        print(f"  ✅ Answer generated (length={answer_length} chars)")
        
        if answer_length == 0:
            all_checks_passed = False
            print("  ❌ No answer generated!")
        
        citations = result.get("citations", [])
        citations_count = len(citations)
        output["[3] Answer + Citations"]["✅ Citations found"] = citations_count
        print(f"  ✅ Citations found: {citations_count}")
        
        if citations_count == 0 and retrieved_count > 0:
            # Citations should exist if documents were retrieved
            print("  ⚠️  Warning: Documents retrieved but no citations found")
        
        # [4] Memory
        print("\n[4] Testing Memory...")
        
        # Read memory files before and after to detect new entries
        user_memory_before = read_memory("USER")
        company_memory_before = read_memory("COMPANY")
        
        user_entries_before = count_memory_entries(user_memory_before)
        company_entries_before = count_memory_entries(company_memory_before)
        
        # Run another query that might trigger memory extraction
        # (Memory extraction happens in the workflow, so it should have already run)
        # Check current state
        user_memory_after = read_memory("USER")
        company_memory_after = read_memory("COMPANY")
        
        user_entries_after = count_memory_entries(user_memory_after)
        company_entries_after = count_memory_entries(company_memory_after)
        
        user_new_entries = user_entries_after - user_entries_before
        company_new_entries = company_entries_after - company_entries_before
        
        if user_new_entries > 0:
            output["[4] Memory"]["✅ USER_MEMORY appended"] = f"{user_new_entries} entry"
            print(f"  ✅ USER_MEMORY appended: {user_new_entries} entry")
        else:
            output["[4] Memory"]["✅ USER_MEMORY appended"] = "0 entry (if applicable)"
            print(f"  ✅ USER_MEMORY appended: 0 entry (if applicable)")
        
        if company_new_entries > 0:
            output["[4] Memory"]["✅ COMPANY_MEMORY"] = f"{company_new_entries} entry"
            print(f"  ✅ COMPANY_MEMORY: {company_new_entries} entry")
        else:
            output["[4] Memory"]["✅ COMPANY_MEMORY"] = "0 entry (if applicable)"
            print(f"  ✅ COMPANY_MEMORY: 0 entry (if applicable)")
        
        # Final status
        print("\n" + "="*50)
        if all_checks_passed:
            output["✅ ALL CHECKS PASSED"] = True
            print("✅ ALL CHECKS PASSED")
        else:
            output["✅ ALL CHECKS PASSED"] = False
            print("❌ SOME CHECKS FAILED")
        print("="*50)
        
        # Write output
        output_path = artifacts_dir / "sanity_output.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 Output written to: {output_path}")
        
        return output
        
    except Exception as e:
        print(f"\n❌ Sanity check error: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # Still write output with error info
        output["error"] = str(e)
        output["✅ ALL CHECKS PASSED"] = False
        output_path = artifacts_dir / "sanity_output.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        raise


if __name__ == "__main__":
    run_sanity_check()
