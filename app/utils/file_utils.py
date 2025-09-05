import logging
from typing import Optional
from io import BytesIO
import PyPDF2

logger = logging.getLogger(__name__)

class FileUtils:
    """
    Utility class for file validation operations
    """
    
    @staticmethod
    def validate_pdf_file(filename: str, content: bytes) -> bool:
        """
        Checks if the PDF file is valid
        """
        try:
            # Filename validation
            if not filename.lower().endswith('.pdf'):
                logger.warning(f"Invalid file extension: {filename}")
                return False
            
            # Content validation
            if len(content) == 0:
                logger.warning("Empty file content")
                return False
            
            # PDF header validation
            if not content.startswith(b'%PDF-'):
                logger.warning("Invalid PDF header")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"File validation error: {str(e)}")
            return False
    
    @staticmethod
    def validate_filename(filename: Optional[str]) -> bool:
        """
        Checks if the filename is valid
        """
        if not filename:
            return False
        
        if not filename.strip():
            return False
        
        # Check for dangerous characters
        dangerous_chars = ['..', '/', '\\', '<', '>', ':', '"', '|', '?', '*']
        for char in dangerous_chars:
            if char in filename:
                logger.warning(f"Dangerous character in filename: {char}")
                return False
        
        return True
    
    @staticmethod
    def get_file_size_mb(content: bytes) -> float:
        """
        Returns file size in MB
        """
        return len(content) / (1024 * 1024)
    
    @staticmethod
    def validate_file_size(content: bytes, max_size_mb: float = 50.0) -> bool:
        """
        Checks if file size exceeds the limit
        """
        size_mb = FileUtils.get_file_size_mb(content)
        
        if size_mb > max_size_mb:
            logger.warning(f"File too large: {size_mb:.2f}MB > {max_size_mb}MB")
            return False
        
        return True

    @staticmethod
    def extract_text_from_pdf(pdf_content: bytes) -> str:
        """
        Extract text from PDF content
        """
        try:
            pdf_stream = BytesIO(pdf_content)
            pdf_reader = PyPDF2.PdfReader(pdf_stream)

            text = ""
            for page_num, page in enumerate(pdf_reader.pages):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n"
                        text += page_text + "\n"
                except Exception as e:
                    logger.warning(f"Error processing page {page_num + 1}: {str(e)}")
                    continue

            if not text.strip():
                raise ValueError("Could not extract text from PDF")

            return text.strip()

        except Exception as e:
            logger.error(f"PDF processing error: {str(e)}")
            raise ValueError(f"Could not process PDF: {str(e)}")