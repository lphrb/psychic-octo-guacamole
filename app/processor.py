"""
Query Processing Module - CrewAI with Ollama
Two agents: Analyzer (checks facts) and Formatter (creates responses)
"""
import logging

from crewai import LLM, Agent, Crew, Task

from app.options import GENERATION_MODEL, OLLAMA_HOST, RETRIEVE_LIMIT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_llm(model):
    """Build LLM for CrewAI pointing to Ollama"""
    return LLM(
        model=f"ollama/{model or GENERATION_MODEL}",
        base_url=OLLAMA_HOST
    )


def build_analyzer_agent(llm):
    """Agent that checks facts from retrieved documents"""
    return Agent(
        role="Data Analyst",
        goal="Examine and verify information from source documents",
        backstory="You carefully review documents to confirm facts are correct. You compare different sources to find the truth and check if information matches.",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )


def build_formatter_agent(llm):
    """Agent that creates responses with source references"""
    return Agent(
        role="Content Formatter",
        goal="Structure verified information into clear answers with source references",
        backstory="You organize checked facts into complete responses. You always include source markers like [1][2][3] to show where information comes from.",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )


def prepare_documents(docs):
    """Prepare documents for agent context"""
    if not docs:
        return "No documents available"

    formatted = []
    for i, doc in enumerate(docs, 1):
        text = doc.get("text", "")
        score = doc.get("score", 0.0)
        source = doc.get("source", doc.get("metadata", {}).get("source_file", "unknown"))
        source_filename = source.split('/')[-1] if '/' in source else source

        formatted.append(
            f"Source {i} [File: {source_filename}, Match Score: {score:.2f}]:\n{text}"
        )

    return "\n\n" + "=" * 50 + "\n\n".join(formatted)


def execute_pipeline(model, user_query, retrieved_docs):
    """Execute query processing pipeline with CrewAI agents"""
    logger.info(f"[PROCESSOR] Starting pipeline execution for query: {user_query[:50]}...")

    if not retrieved_docs:
        logger.warning("[PROCESSOR] No documents retrieved")
        return {
            'response': 'No relevant information found.',
            'query': user_query,
            'sources': [],
            'count': 0
        }

    try:
        logger.info(f"[PROCESSOR] Retrieved {len(retrieved_docs)} documents")
        logger.info("[PROCESSOR] Step 1: Building LLM...")
        llm = build_llm(model)

        logger.info("[PROCESSOR] Step 2: Preparing document context...")
        context = prepare_documents(retrieved_docs)

        logger.info("[PROCESSOR] Step 3: Building agents...")
        analyzer = build_analyzer_agent(llm)
        formatter = build_formatter_agent(llm)

        logger.info("[PROCESSOR] Step 4: Creating tasks...")
        analysis_task = Task(
            description=f"Check and confirm facts for: '{user_query}'\n\nSource Documents:\n{context}",
            agent=analyzer,
            expected_output="Verified facts summary"
        )

        source_files = []
        seen_sources = set()
        for i, doc in enumerate(retrieved_docs, 1):
            source = doc.get('source', doc.get('metadata', {}).get('source_file', 'unknown'))
            if source != 'unknown' and source not in seen_sources:
                source_filename = source.split('/')[-1] if '/' in source else source
                source_files.append(f"[{i}] {source_filename}")
                seen_sources.add(source)
        sources_info = "\n".join(source_files) if source_files else "No sources available"

        formatting_task = Task(
            description=f"""Build final response for: '{user_query}' with source markers.

Source files used:
{sources_info}

Write a complete answer using verified information. Include source markers in format [1][2][3] throughout your response. At the end, list which source files you used.""",
            agent=formatter,
            expected_output="Full answer with source markers [1][2][3] and mention source file names with extensions at the end",
            context=[analysis_task]
        )

        logger.info("[PROCESSOR] Step 5: Running Crew with Analyzer and Formatter agents...")
        crew = Crew(
            agents=[analyzer, formatter],
            tasks=[analysis_task, formatting_task],
            verbose=True
        )

        logger.info("[PROCESSOR] Analyzer agent: Checking facts...")
        result = crew.kickoff()
        logger.info("[PROCESSOR] Formatter agent: Creating answer with source markers...")
        logger.info("[PROCESSOR] Pipeline execution completed successfully")

        sources = [
            {
                'id': str(d.get('document_id', i)),
                'text': d['text'][:200],
                'score': d['score'],
                'source': d.get('source', 'unknown'),
                'metadata': d.get('metadata', {})
            }
            for i, d in enumerate(retrieved_docs[:RETRIEVE_LIMIT], 1)
        ]

        return {
            'response': str(result),
            'query': user_query,
            'sources': sources,
            'count': len(sources)
        }

    except Exception as e:
        logger.error(f"[PROCESSOR] Error during execution: {e}", exc_info=True)

        response_text = f"Based on retrieved information: {retrieved_docs[0]['text'][:300]}..."
        sources = [
            {'id': str(i), 'text': d['text'][:200], 'score': d['score']}
            for i, d in enumerate(retrieved_docs[:RETRIEVE_LIMIT], 1)
        ]

        return {
            'response': response_text,
            'query': user_query,
            'sources': sources,
            'count': len(sources),
            'error': str(e)
        }
