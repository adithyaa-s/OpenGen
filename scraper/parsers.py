"""
Parsers to convert HTML documentation to clean, structured text.
"""

from bs4 import BeautifulSoup, NavigableString, Tag
import html2text
from typing import Dict, List
import re


class DocParser:
    """Parse HTML documentation into structured format."""
    
    def __init__(self):
        self.html2text = html2text.HTML2Text()
        self.html2text.ignore_links = False
        self.html2text.ignore_images = True
        self.html2text.ignore_emphasis = False
        self.html2text.body_width = 0  # Don't wrap lines
    
    def parse_html(self, html_content: str, url: str) -> Dict:
        """
        Parse HTML content into structured documentation.
        
        Args:
            html_content: Raw HTML string
            url: Source URL
            
        Returns:
            Dict with parsed content and metadata
        """
        soup = BeautifulSoup(html_content, 'lxml')
        
        # Remove navigation, footer, ads, etc.
        for element in soup.find_all(['nav', 'footer', 'header', 'aside', 'script', 'style']):
            element.decompose()
        
        # Extract title
        title = self._extract_title(soup)
        
        # Extract main content
        main_content = self._extract_main_content(soup)
        
        # Extract code blocks separately for better preservation
        code_blocks = self._extract_code_blocks(soup)
        
        # Convert to markdown
        markdown_content = self.html2text.handle(str(main_content))
        
        # Clean up the markdown
        markdown_content = self._clean_markdown(markdown_content)
        
        return {
            "url": url,
            "title": title,
            "content": markdown_content,
            "code_blocks": code_blocks,
            "metadata": {
                "word_count": len(markdown_content.split()),
                "code_block_count": len(code_blocks)
            }
        }
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title."""
        # Try <title> tag first
        if soup.title:
            return soup.title.string.strip()
        
        # Fallback to first h1
        h1 = soup.find('h1')
        if h1:
            return h1.get_text().strip()
        
        return "Untitled"
    
    def _extract_main_content(self, soup: BeautifulSoup) -> Tag:
        """Extract main content area."""
        # Try common main content selectors
        main_selectors = [
            'main',
            'article',
            '[role="main"]',
            '.content',
            '.documentation',
            '.doc-content',
            '#content',
            '#main-content'
        ]
        
        for selector in main_selectors:
            main = soup.select_one(selector)
            if main:
                return main
        
        # Fallback to body
        return soup.body if soup.body else soup
    
    def _extract_code_blocks(self, soup: BeautifulSoup) -> List[Dict]:
        """Extract code blocks with language info."""
        code_blocks = []
        
        for idx, pre in enumerate(soup.find_all('pre')):
            code = pre.find('code')
            if code:
                # Try to detect language
                language = self._detect_language(code)
                code_text = code.get_text()
            else:
                language = 'text'
                code_text = pre.get_text()
            
            code_blocks.append({
                "id": idx,
                "language": language,
                "code": code_text.strip()
            })
        
        return code_blocks
    
    def _detect_language(self, code_tag: Tag) -> str:
        """Detect programming language from code tag."""
        # Check class attributes
        classes = code_tag.get('class', [])
        for cls in classes:
            if isinstance(cls, str):
                # Common patterns: 'language-python', 'lang-js', 'python', etc.
                if 'language-' in cls:
                    return cls.replace('language-', '')
                if 'lang-' in cls:
                    return cls.replace('lang-', '')
                # Check if it's a known language
                known_langs = ['python', 'javascript', 'typescript', 'jsx', 'tsx', 
                              'java', 'cpp', 'c', 'go', 'rust', 'ruby', 'php', 
                              'swift', 'kotlin', 'bash', 'shell', 'html', 'css']
                if cls.lower() in known_langs:
                    return cls.lower()
        
        return 'text'
    
    def _clean_markdown(self, markdown: str) -> str:
        """Clean up markdown content."""
        # Remove excessive newlines
        markdown = re.sub(r'\n{3,}', '\n\n', markdown)
        
        # Remove empty links
        markdown = re.sub(r'\[\]\([^)]*\)', '', markdown)
        
        # Trim whitespace
        markdown = markdown.strip()
        
        return markdown