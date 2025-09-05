import logging
import requests
import json
from typing import Optional, Dict, Any, List

logger = logging.getLogger(__name__)


class OllamaService:
    """
    Service for interacting with local Ollama LLM
    """
    
    def __init__(self, base_url: str = "http://localhost:11434", model_name: str = "mistral:7b-instruct"):
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        self.timeout = 60  # seconds
    
    def generate_response(self, prompt: str, context: Optional[List[str]] = None) -> str:
        """
        Generate response using Ollama LLM with optional context
        """
        try:
            logger.info(f"Generating response using Ollama model: {self.model_name}")
            
            # Build the full prompt with context if provided
            full_prompt = self._build_rag_prompt(prompt, context) if context else prompt
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "num_ctx": 4096,
                        "stop": ["Human:", "Assistant:", "\n\nHuman:", "\n\nAssistant:"]
                    }
                },
                timeout=self.timeout
            )
            response.raise_for_status()
            
            result = response.json()
            generated_text = result.get("response", "").strip()
            
            if not generated_text:
                raise ValueError("Empty response from Ollama")
            
            logger.info(f"Response generated successfully, length: {len(generated_text)} characters")
            return generated_text
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama request error: {str(e)}")
            raise RuntimeError(f"Failed to connect to Ollama: {str(e)}")
        except Exception as e:
            logger.error(f"Ollama generation error: {str(e)}")
            raise RuntimeError(f"Failed to generate response: {str(e)}")
    
    def _build_rag_prompt(self, question: str, context_chunks: List[str]) -> str:
        """
        Build a RAG prompt with context chunks
        """
        # Limit context to avoid token limits
        context_text = "\n\n".join(context_chunks[:5])  # Take top 5 chunks
        
        prompt_template = """Based on the following context, please answer the question. If the answer is not in the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""
        
        return prompt_template.format(context=context_text, question=question)
    
    def chat_completion(self, messages: List[Dict[str, str]], context: Optional[List[str]] = None) -> str:
        """
        Generate response using chat completion format
        """
        try:
            # Build a proper RAG prompt if context is provided
            if context and len(context) > 0:
                logger.info(f"Using {len(context)} context chunks for chat completion")
                
                # Build context-aware prompt
                context_text = "\n\n".join(context[:3])  # Limit to top 3 chunks
                
                # Get the last user message
                last_user_message = ""
                for message in reversed(messages):
                    if message.get("role") == "user":
                        last_user_message = message.get("content", "")
                        break
                
                # Use a strong RAG prompt
                prompt = f"""Based on the following documents, please answer the user's question. Use only the information from the documents. If the answer is not in the documents, say "I don't have information about that in the provided documents."

Documents:
{context_text}

User Question: {last_user_message}

Answer based on the documents:"""
                
                logger.info(f"Built context-aware prompt: {prompt[:200]}...")
            else:
                # Convert messages to a single prompt without context
                prompt_parts = []
                for message in messages:
                    role = message.get("role", "user")
                    content = message.get("content", "")
                    if role == "system":
                        prompt_parts.append(f"System: {content}")
                    elif role == "user":
                        prompt_parts.append(f"Human: {content}")
                    elif role == "assistant":
                        prompt_parts.append(f"Assistant: {content}")
                
                prompt = "\n\n".join(prompt_parts) + "\n\nAssistant:"
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.8,
                        "num_ctx": 4096
                    }
                },
                timeout=self.timeout
            )
            response.raise_for_status()
            
            result = response.json()
            generated_text = result.get("response", "").strip()
            
            logger.info(f"Chat completion generated, length: {len(generated_text)} characters")
            return generated_text
            
        except Exception as e:
            logger.error(f"Chat completion error: {str(e)}")
            raise RuntimeError(f"Failed to generate chat response: {str(e)}")
    
    def check_model_availability(self) -> bool:
        """
        Check if the specified model is available
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            response.raise_for_status()
            
            models = response.json().get("models", [])
            available_models = [model.get("name", "") for model in models]
            
            is_available = self.model_name in available_models
            logger.info(f"Model {self.model_name} availability: {is_available}")
            
            return is_available
            
        except Exception as e:
            logger.error(f"Model availability check error: {str(e)}")
            return False
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the current model
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/show",
                json={"name": self.model_name},
                timeout=10
            )
            response.raise_for_status()
            
            model_info = response.json()
            
            return {
                "model_name": self.model_name,
                "available": True,
                "parameters": model_info.get("details", {}),
                "modified_at": model_info.get("modified_at"),
                "size": model_info.get("size")
            }
            
        except Exception as e:
            logger.error(f"Model info retrieval error: {str(e)}")
            return {
                "model_name": self.model_name,
                "available": False,
                "error": str(e)
            }
    
    def get_service_health(self) -> Dict[str, Any]:
        """
        Check Ollama service health
        """
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            response.raise_for_status()
            
            is_model_available = self.check_model_availability()
            
            return {
                "ollama_connected": True,
                "model_available": is_model_available,
                "model_name": self.model_name,
                "base_url": self.base_url,
                "status": "healthy" if is_model_available else "model_unavailable"
            }
            
        except Exception as e:
            logger.error(f"Ollama health check error: {str(e)}")
            return {
                "ollama_connected": False,
                "model_available": False,
                "model_name": self.model_name,
                "base_url": self.base_url,
                "status": "unhealthy",
                "error": str(e)
            }