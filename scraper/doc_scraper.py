"""
Main documentation scraper with BFS traversal.
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import Set, List, Dict
from collections import deque
import time
from tenacity import retry, stop_after_attempt, wait_exponential

from utils import logger
from config import settings
from .filters import DocFilter
from .parsers import DocParser


class DocScraper:
    """Scrape documentation websites intelligently."""
    
    def __init__(self, base_url: str, max_depth: int = None, max_pages: int = None):
        """
        Initialize scraper.
        
        Args:
            base_url: Starting URL for documentation
            max_depth: Maximum depth to crawl (default from settings)
            max_pages: Maximum pages to scrape (default from settings)
        """
        self.base_url = base_url
        self.max_depth = max_depth or settings.max_depth
        self.max_pages = max_pages or settings.max_pages
        
        # Parse base domain
        parsed = urlparse(base_url)
        self.base_domain = f"{parsed.scheme}://{parsed.netloc}"
        
        # Initialize components
        self.filter = DocFilter()
        self.parser = DocParser()
        
        # Tracking
        self.visited_urls: Set[str] = set()
        self.scraped_docs: List[Dict] = []
        
        # Session for connection pooling
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': settings.user_agent
        })
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _fetch_url(self, url: str) -> str:
        """
        Fetch URL content with retry logic.
        
        Args:
            url: URL to fetch
            
        Returns:
            HTML content
        """
        logger.info(f"Fetching: {url}")
        response = self.session.get(url, timeout=settings.request_timeout)
        response.raise_for_status()
        return response.text
    
    def scrape(self) -> List[Dict]:
        """
        Scrape documentation using BFS.
        
        Returns:
            List of scraped and parsed documents
        """
        logger.info(f"Starting scrape of {self.base_url}")
        logger.info(f"Max depth: {self.max_depth}, Max pages: {self.max_pages}")
        
        # BFS queue: (url, depth)
        queue = deque([(self.base_url, 0)])
        self.visited_urls.add(self.base_url)
        
        while queue and len(self.scraped_docs) < self.max_pages:
            url, depth = queue.popleft()
            
            # Check depth limit
            if depth > self.max_depth:
                continue
            
            try:
                # Fetch page
                html_content = self._fetch_url(url)
                
                # Check if it's documentation
                filter_result = self.filter.is_documentation(html_content, url)
                
                logger.info(f"Filter result for {url}: {filter_result['is_doc']} (score: {filter_result['score']})")
                
                if filter_result['is_doc']:
                    # Parse the documentation
                    parsed_doc = self.parser.parse_html(html_content, url)
                    self.scraped_docs.append(parsed_doc)
                    logger.info(f"✓ Scraped doc {len(self.scraped_docs)}/{self.max_pages}: {parsed_doc['title']}")
                
                # Extract links for next level (only if within depth limit)
                if depth < self.max_depth:
                    links = self._extract_links(html_content, url)
                    for link in links:
                        if link not in self.visited_urls and len(self.visited_urls) < self.max_pages * 2:
                            if self.filter.should_follow_link(link, self.base_domain):
                                self.visited_urls.add(link)
                                queue.append((link, depth + 1))
                
                # Rate limiting
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Error scraping {url}: {e}")
                continue
        
        logger.info(f"Scraping complete! Scraped {len(self.scraped_docs)} documents")
        return self.scraped_docs
    
    def _extract_links(self, html_content: str, current_url: str) -> Set[str]:
        """
        Extract all links from HTML.
        
        Args:
            html_content: HTML content
            current_url: Current page URL for resolving relative links
            
        Returns:
            Set of absolute URLs
        """
        soup = BeautifulSoup(html_content, 'lxml')
        links = set()
        
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            
            # Skip anchors and javascript
            if href.startswith('#') or href.startswith('javascript:'):
                continue
            
            # Convert to absolute URL
            absolute_url = urljoin(current_url, href)
            
            # Remove fragments
            absolute_url = absolute_url.split('#')[0]
            
            links.add(absolute_url)
        
        return links
    
    def get_stats(self) -> Dict:
        """Get scraping statistics."""
        return {
            "total_docs": len(self.scraped_docs),
            "total_visited": len(self.visited_urls),
            "total_words": sum(doc['metadata']['word_count'] for doc in self.scraped_docs),
            "total_code_blocks": sum(doc['metadata']['code_block_count'] for doc in self.scraped_docs)
        }