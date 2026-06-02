import abc
import json
import logging
import urllib.request
import urllib.parse

logger = logging.getLogger("visiontext.translation_service")

class BaseTranslationProvider(abc.ABC):
    """
    Abstract Base Class for translation providers.
    All future translation engines (Google Translate, DeepL, LLMs, etc.) should inherit from this.
    """
    @abc.abstractmethod
    def translate(self, text: str, target_lang: str) -> str:
        """
        Translates the given text into the target language.
        Args:
            text: The text to translate.
            target_lang: The target language code (e.g. 'es', 'fr').
        Returns:
            The translated text string.
        """
        pass

class MyMemoryTranslationProvider(BaseTranslationProvider):
    """
    MyMemory free translation provider.
    Includes text chunking logic to stay within MyMemory's length limits.
    """
    def translate(self, text: str, target_lang: str) -> str:
        if not text.strip() or not target_lang:
            return text
            
        target_lang = target_lang.strip().lower()
        paragraphs = text.split('\n')
        translated_paragraphs = []
        
        for para in paragraphs:
            if not para.strip():
                translated_paragraphs.append("")
                continue
                
            # MyMemory free API has a query limit of 500 characters.
            # We break each paragraph into chunks of ~400 characters to be safe.
            chunks = []
            words = para.split()
            current_chunk = []
            current_len = 0
            
            for word in words:
                if current_len + len(word) + 1 > 400:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = [word]
                    current_len = len(word)
                else:
                    current_chunk.append(word)
                    current_len += len(word) + 1
            if current_chunk:
                chunks.append(" ".join(current_chunk))
                
            translated_chunks = []
            for chunk in chunks:
                try:
                    url = f"https://api.mymemory.translated.net/get?q={urllib.parse.quote(chunk)}&langpair=en|{target_lang}"
                    req = urllib.request.Request(
                        url,
                        headers={'User-Agent': 'Mozilla/5.0'}
                    )
                    with urllib.request.urlopen(req, timeout=8) as response:
                        res_data = json.loads(response.read().decode('utf-8'))
                        translated_text = res_data.get("responseData", {}).get("translatedText", chunk)
                        if not translated_text or "MATCH" in translated_text:
                            translated_text = chunk
                        translated_chunks.append(translated_text)
                except Exception as e:
                    logger.warning(f"Translation failed for chunk: {str(e)}")
                    translated_chunks.append(chunk)  # Fallback to original text on failure
                    
            translated_paragraphs.append(" ".join(translated_chunks))
            
        return "\n".join(translated_paragraphs)

# Active translation provider
_active_provider = MyMemoryTranslationProvider()

def get_translation_provider() -> BaseTranslationProvider:
    """
    Get the currently active translation provider.
    """
    return _active_provider

def set_translation_provider(provider: BaseTranslationProvider):
    """
    Set a different translation provider (e.g. for testing or switching engines).
    """
    global _active_provider
    _active_provider = provider
