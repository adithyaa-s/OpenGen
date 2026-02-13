"""
Heuristic filters to verify if scraped content is actual documentation.
"""

import re
from typing import Dict
from bs4 import BeautifulSoup


class DocFilter:
    """Filters to validate documentation pages."""
    
    @staticmethod
    def is_documentation(html_content: str, url: str) -> Dict[str, any]:
        """
        Use heuristics to determine if content is documentation.
        
        Args:
            html_content: HTML content of the page
            url: URL of the page
            
        Returns:
            Dict with 'is_doc' boolean and 'score' float
        """
        soup = BeautifulSoup(html_content, 'lxml')
        text = soup.get_text()
        
        score = 0
        signals = []
        
        # URL-based signals
        doc_url_patterns = ['/docs/', '/documentation/', '/api/', '/guide/', '/tutorial/', '/reference/']
        if any(pattern in url.lower() for pattern in doc_url_patterns):
            score += 30
            signals.append("doc_url_pattern")
        
        # Code blocks presence
        code_blocks = soup.find_all(['pre', 'code'])
        if len(code_blocks) > 3:
            score += 25
            signals.append(f"code_blocks_{len(code_blocks)}")
        
        # Heading structure (good docs have clear hierarchy)
        headings = soup.find_all(['h1', 'h2', 'h3', 'h4'])
        if len(headings) >= 3:
            score += 20
            signals.append(f"headings_{len(headings)}")
        
        # API-like keywords
        api_keywords = [
            'function', 'method', 'class', 'parameter', 'returns', 'example',
            'usage', 'import', 'props', 'attributes', 'arguments', 'syntax'
        ]
        keyword_count = sum(1 for keyword in api_keywords if keyword in text.lower())
        if keyword_count >= 3:
            score += 15
            signals.append(f"api_keywords_{keyword_count}")
        
        # Code examples with imports
        import_patterns = [
            r'import\s+\w+',
            r'from\s+\w+\s+import',
            r'require\([\'"]',
            r'#include\s*<'
        ]
        if any(re.search(pattern, text) for pattern in import_patterns):
            score += 10
            signals.append("import_statements")
        
        # Navigation elements (docs usually have good nav)
        nav_elements = soup.find_all(['nav', 'aside'])
        if len(nav_elements) > 0:
            score += 5
            signals.append("navigation")
        
        # Negative signals
        # Excessive marketing/promotional language
        promo_keywords = ['buy now', 'subscribe', 'sign up', 'free trial', 'pricing']
        promo_count = sum(1 for keyword in promo_keywords if keyword in text.lower())
        if promo_count > 3:
            score -= 15
            signals.append(f"promo_keywords_{promo_count}")
        
        # Too short (likely not substantive documentation)
        if len(text.strip()) < 200:
            score -= 20
            signals.append("too_short")
        
        # Decision threshold
        is_doc = score >= 40
        
        return {
            "is_doc": is_doc,
            "score": score,
            "signals": signals,
            "content_length": len(text),
            "code_blocks": len(code_blocks),
            "headings": len(headings)
        }
    
    @staticmethod
    def should_follow_link(url: str, base_domain: str) -> bool:
        """
        Determine if a link should be followed during scraping.
        
        Args:
            url: URL to check
            base_domain: Base domain to stay within
            
        Returns:
            Boolean indicating if link should be followed
        """
        # Stay within the same domain
        if base_domain not in url:
            return False
        
        # Skip common non-documentation patterns
        skip_patterns = [
            '/blog/', '/news/', '/press/', '/about/',
            '/contact/', '/careers/', '/jobs/',
            '.pdf', '.zip', '.tar', '.gz',
            '/search', '/login', '/signup'
        ]
        
        if any(pattern in url.lower() for pattern in skip_patterns):
            return False
        
        return True