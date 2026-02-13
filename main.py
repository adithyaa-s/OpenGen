"""
OpenGen V1 - Agentic RAG for Code Generation
Main entry point for the application.
"""

# ── pkg_resources shim ────────────────────────────────────────────────────────
# milvus-lite internally does `from pkg_resources import ...` which was removed
# in Python 3.12+. We provide a minimal shim using importlib.metadata before
# any milvus import happens. Must be the very first thing in the file.
import sys
try:
    import pkg_resources  # noqa: F401 — already installed, nothing to do
except ModuleNotFoundError:
    import importlib.metadata
    import types

    _shim = types.ModuleType("pkg_resources")

    def _get_distribution(name: str):
        class _Dist:
            def __init__(self, n):
                try:
                    self.version = importlib.metadata.version(n)
                except Exception:
                    self.version = "0.0.0"
        return _Dist(name)

    class _DistributionNotFound(Exception):
        pass

    _shim.get_distribution = _get_distribution
    _shim.DistributionNotFound = _DistributionNotFound
    sys.modules["pkg_resources"] = _shim
# ─────────────────────────────────────────────────────────────────────────────

from typing import List

from utils import logger, setup_logger
from config import settings
from scraper import DocScraper, DocChunker
from vector_db import MilvusClient, DocumentRetriever
from agents import OrchestratorAgent, PlannerAgent, CoderAgent


class OpenGen:
    """Main application class for OpenGen."""

    def __init__(self):
        """Initialize OpenGen system."""
        logger.info("Initializing OpenGen V1...")

        self.milvus_client = None
        self.retriever = None

        self.orchestrator = OrchestratorAgent()
        self.planner = PlannerAgent()
        self.coder = CoderAgent()

        logger.info("OpenGen initialized successfully")

    def scrape_and_index(self, doc_url: str, max_depth: int = 3, max_pages: int = 100):
        """Scrape documentation and index into vector DB."""
        logger.info(f"Starting scrape and index for: {doc_url}")

        # Step 1: Scrape
        scraper = DocScraper(doc_url, max_depth=max_depth, max_pages=max_pages)
        scraped_docs = scraper.scrape()

        if not scraped_docs:
            logger.error("No documents scraped!")
            return

        stats = scraper.get_stats()
        logger.info(f"Scraping stats: {stats}")

        # Step 2: Chunk
        chunker = DocChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
        chunks = chunker.chunk_multiple_documents(scraped_docs)
        logger.info(f"Created {len(chunks)} chunks from {len(scraped_docs)} documents")

        # Step 3: Embed + index into Milvus Lite
        self.milvus_client = MilvusClient()
        index = self.milvus_client.load_documents(chunks)
        logger.info("Documents indexed successfully!")

        # Step 4: Create retriever
        self.retriever = DocumentRetriever(index, top_k=5)

        db_stats = self.milvus_client.get_stats()
        logger.info(f"Vector DB stats: {db_stats}")

    def load_existing_index(self):
        """Load existing vector DB index."""
        logger.info("Loading existing vector DB index...")

        self.milvus_client = MilvusClient()
        index = self.milvus_client.get_index()

        if index is None:
            logger.error("No existing index found! Please run scrape_and_index first.")
            return False

        self.retriever = DocumentRetriever(index, top_k=5)
        logger.info("Index loaded successfully")
        return True

    def generate_code(self, user_request: str) -> str:
        """Generate code based on user request."""
        if self.retriever is None:
            logger.error("Retriever not initialized! Load or create index first.")
            return "Error: Vector DB not initialized"

        logger.info(f"Processing request: {user_request}")

        # Step 1: Orchestrator analyzes request
        analysis = self.orchestrator.analyze_request(user_request)
        logger.info(f"Request analysis: {analysis}")

        # Step 2: Generate search queries
        queries = self.orchestrator.generate_search_queries(analysis)
        logger.info(f"Search queries: {queries}")

        # Step 3: Retrieve relevant documentation
        results = self.retriever.retrieve_multiple_queries(queries, top_k=3)
        context = self.retriever.format_results_for_context(results)

        retrieval_stats = self.retriever.get_retrieval_stats(results)
        logger.info(f"Retrieved {retrieval_stats['count']} docs (avg score: {retrieval_stats['avg_score']:.3f})")

        # Step 4: Planner creates implementation plan
        plan = self.planner.create_plan(user_request, analysis, context)
        logger.info("Implementation plan created")

        # Step 5: Coder generates code
        code = self.coder.generate_code(user_request, plan, context)
        logger.info("Code generated")

        # Step 6: Orchestrator synthesizes final response
        final_response = self.orchestrator.synthesize_response(user_request, plan, code)

        return final_response

    def close(self):
        """Clean up resources."""
        if self.milvus_client:
            self.milvus_client.close()
        logger.info("OpenGen closed")


def main():
    """Main function for CLI usage."""
    setup_logger(level="INFO")

    if len(sys.argv) < 2:
        print("""
Usage:
  python main.py scrape <url> [max_depth] [max_pages]
  python main.py generate "<request>"

Examples:
  python main.py scrape https://react.dev/reference/react 2 50
  python main.py generate "build a loading spinner component"
""")
        return

    command = sys.argv[1]
    opengen = OpenGen()

    try:
        if command == "scrape":
            if len(sys.argv) < 3:
                print("Error: Please provide URL to scrape")
                return

            url = sys.argv[2]
            max_depth = int(sys.argv[3]) if len(sys.argv) > 3 else 3
            max_pages = int(sys.argv[4]) if len(sys.argv) > 4 else 100

            opengen.scrape_and_index(url, max_depth, max_pages)
            print("\n✓ Documentation scraped and indexed successfully!")

        elif command == "generate":
            if len(sys.argv) < 3:
                print("Error: Please provide a code generation request")
                return

            request = sys.argv[2]

            if not opengen.load_existing_index():
                print("Error: No index found. Please run 'scrape' first.")
                return

            response = opengen.generate_code(request)
            print("\n" + "=" * 80)
            print("RESPONSE:")
            print("=" * 80)
            print(response)
            print("=" * 80)

        else:
            print(f"Unknown command: {command}")

    finally:
        opengen.close()


if __name__ == "__main__":
    main()