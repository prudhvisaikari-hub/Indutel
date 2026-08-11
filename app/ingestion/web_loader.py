import requests
from bs4 import BeautifulSoup
import logging

logger = logging.getLogger(__name__)

def extract_url_text(url: str) -> list[str]:
    """
    Fetches a webpage and extracts its text content.
    Returns a list with a single string containing the text (treating the page as one 'document page').
    """
    try:
        # A simple header to avoid basic 403s
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove scripts, styles, and other non-visible elements
        for script in soup(["script", "style", "noscript", "meta", "head", "title", "nav", "footer"]):
            script.extract()
            
        text = soup.get_text(separator=' ', strip=True)
        
        if not text:
            logger.warning(f"No text extracted from URL: {url}")
            return []
            
        # Return as a single "page" for compatibility with the chunking pipeline
        return [text]
    except Exception as e:
        logger.error(f"Failed to extract text from URL {url}: {e}")
        raise ValueError(f"Failed to extract text from URL: {str(e)}")
