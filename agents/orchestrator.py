"""
Orchestrator agent - coordinates the entire workflow.
"""

from typing import Dict, List
from .base_agent import BaseAgent
from config import ORCHESTRATOR_PROMPT, settings
from utils import logger


class OrchestratorAgent(BaseAgent):
    """Orchestrator agent for managing the code generation workflow."""
    
    def __init__(self):
        """Initialize orchestrator with Gemini model."""
        super().__init__(
            model_name=settings.orchestrator_model,
            provider="gemini"
        )
    
    def get_system_prompt(self) -> str:
        """Return orchestrator system prompt."""
        return ORCHESTRATOR_PROMPT
    
    def analyze_request(self, user_request: str) -> Dict:
        """
        Analyze user request and create high-level plan.
        
        Args:
            user_request: User's code generation request
            
        Returns:
            Dict with analysis results
        """
        prompt = f"""
Analyze this code generation request:

USER REQUEST: {user_request}

Provide:
1. Tech stack/framework identified
2. Components/features needed
3. Key documentation topics to retrieve
4. Complexity assessment (simple/medium/complex)

Format as JSON:
{{
    "tech_stack": "...",
    "components": ["...", "..."],
    "doc_topics": ["...", "..."],
    "complexity": "...",
    "summary": "..."
}}
"""
        
        response = self.generate(prompt)
        
        # Parse JSON response
        try:
            # Extract JSON from response (handle markdown code blocks)
            import json
            import re
            
            # Try to find JSON in code blocks
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Try to find JSON without code blocks
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                json_str = json_match.group(0) if json_match else response
            
            analysis = json.loads(json_str)
            logger.info(f"Analysis complete: {analysis.get('complexity', 'unknown')} complexity")
            return analysis
            
        except Exception as e:
            logger.error(f"Failed to parse orchestrator response: {e}")
            # Return fallback
            return {
                "tech_stack": "unknown",
                "components": [user_request],
                "doc_topics": [user_request],
                "complexity": "medium",
                "summary": user_request
            }
    
    def generate_search_queries(self, analysis: Dict) -> List[str]:
        """
        Generate search queries for vector DB retrieval.
        
        Args:
            analysis: Analysis from analyze_request
            
        Returns:
            List of search queries
        """
        prompt = f"""
Based on this analysis, generate 3-5 specific search queries to find relevant documentation:

ANALYSIS:
- Tech Stack: {analysis.get('tech_stack', 'unknown')}
- Components: {', '.join(analysis.get('components', []))}
- Topics: {', '.join(analysis.get('doc_topics', []))}

Generate queries that will find:
- API references
- Code examples
- Best practices
- Component documentation

Output as JSON array: ["query1", "query2", "query3"]
"""
        
        response = self.generate(prompt)
        
        try:
            import json
            import re
            
            # Extract JSON array
            json_match = re.search(r'\[.*?\]', response, re.DOTALL)
            if json_match:
                queries = json.loads(json_match.group(0))
                logger.info(f"Generated {len(queries)} search queries")
                return queries
            else:
                logger.warning("Could not parse search queries, using default")
                return analysis.get('doc_topics', [])
                
        except Exception as e:
            logger.error(f"Failed to parse search queries: {e}")
            return analysis.get('doc_topics', [])
    
    def synthesize_response(self, user_request: str, plan: str, code: str) -> str:
        """
        Create final response to user with code and explanation.
        
        Args:
            user_request: Original user request
            plan: Implementation plan
            code: Generated code
            
        Returns:
            Final response to user
        """
        prompt = f"""
Create a concise response for the user including:
1. Brief explanation of what was built
2. The generated code
3. How to use it

USER REQUEST: {user_request}

IMPLEMENTATION PLAN:
{plan}

GENERATED CODE:
{code}

Keep it practical and helpful. Format the code in markdown code blocks.
"""
        
        return self.generate(prompt)