"""
Planner agent - creates implementation plans based on documentation.
"""

from typing import Dict, List
from .base_agent import BaseAgent
from config import PLANNER_PROMPT, settings
from utils import logger


class PlannerAgent(BaseAgent):
    """Planner agent for creating implementation plans."""
    
    def __init__(self):
        """Initialize planner with Gemini model."""
        super().__init__(
            model_name=settings.orchestrator_model,
            provider="gemini"
        )
    
    def get_system_prompt(self) -> str:
        """Return planner system prompt."""
        return PLANNER_PROMPT
    
    def create_plan(self, user_request: str, analysis: Dict, context: str) -> str:
        """
        Create detailed implementation plan.
        
        Args:
            user_request: Original user request
            analysis: Analysis from orchestrator
            context: Retrieved documentation context
            
        Returns:
            Detailed implementation plan
        """
        prompt = f"""
Create a detailed implementation plan for this request.

USER REQUEST:
{user_request}

ANALYSIS:
- Tech Stack: {analysis.get('tech_stack', 'unknown')}
- Components: {', '.join(analysis.get('components', []))}
- Complexity: {analysis.get('complexity', 'medium')}

RELEVANT DOCUMENTATION:
{context}

Create a step-by-step plan that:
1. Breaks down the implementation into clear steps
2. Identifies specific APIs and components to use (from the docs)
3. Suggests code structure
4. Notes any edge cases or important considerations

Format as a structured plan with:
- Implementation Steps (numbered)
- Key APIs/Components
- Code Structure
- Important Notes
"""
        
        logger.info("Creating implementation plan...")
        plan = self.generate(prompt)
        logger.info("Plan created successfully")
        
        return plan
    
    def refine_plan(self, plan: str, feedback: str) -> str:
        """
        Refine plan based on feedback.
        
        Args:
            plan: Original plan
            feedback: Feedback for refinement
            
        Returns:
            Refined plan
        """
        prompt = f"""
Refine this implementation plan based on the feedback:

ORIGINAL PLAN:
{plan}

FEEDBACK:
{feedback}

Provide an improved plan addressing the feedback.
"""
        
        return self.generate(prompt)