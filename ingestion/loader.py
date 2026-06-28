import os
import time
import io
from typing import List
from PIL import Image
import fitz  # PyMuPDF
from google import genai

class DocumentLoader:
    def __init__(self):
        # Initialize the Gemini client using the API key from environment
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    def load_file(self, filepath: str) -> str:
        """
        Loads document content. Handles the Hybrid Triage logic for PDFs.
        """
        if filepath.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
        elif filepath.endswith(".pdf"):
            return self._process_pdf_hybrid(filepath)
        else:
            raise ValueError("Unsupported file format. Please upload PDF or TXT.")

    def _process_pdf_hybrid(self, filepath: str) -> str:
        """
        Hybrid Triage Logic:
        1. Quick Scan: Count pages and images.
        2. Threshold Check: If images < pages, use local fast extraction.
        3. Fallback: If heavy on images, use Gemini Vision page-by-page.
        """
        doc = fitz.open(filepath)
        num_pages = len(doc)
        total_images = 0

        # Quick Scan
        for i in range(num_pages):
            page = doc[i]
            images = page.get_images()
            total_images += len(images)

        print(f"[{filepath}] Scanned: {num_pages} pages, {total_images} images.")

        # Threshold Rule: Are there fewer images than pages?
        if total_images < num_pages:
            print(f"[{filepath}] Images < Pages. Using FAST TRACK (Local Text Extraction)...")
            return self._fast_track_extract(doc)
        else:
            print(f"[{filepath}] Heavy image density detected. Using AI TRACK (Gemini Vision)...")
            return self._ai_track_extract(doc)

    def _fast_track_extract(self, doc: fitz.Document) -> str:
        """Extracts text locally using PyMuPDF for free and instantly."""
        full_text = ""
        for page in doc:
            full_text += page.get_text() + "\n\n"
        return full_text

    def _ai_track_extract(self, doc: fitz.Document) -> str:
        """Converts pages to images and uses Gemini for OCR and diagram parsing."""
        full_text = ""
        prompt = (
            "You are an expert document parser. Carefully look at this page image and extract all the information. "
            "1. Extract all standard text perfectly. "
            "2. If there is messy handwriting, transcribe it. "
            "3. If there are any tables, reconstruct them using Markdown table formatting. "
            "4. If there are diagrams or charts, write a detailed text description. "
            "Ignore page numbers and headers."
        )

        for i in range(len(doc)):
            print(f"Processing page {i+1}/{len(doc)} with Gemini Vision...")
            page = doc[i]
            
            # Render page to an image (Pixmap)
            pix = page.get_pixmap(dpi=150) # Moderate DPI for good OCR balance
            img_bytes = pix.tobytes("png")
            pil_img = Image.open(io.BytesIO(img_bytes))

            # Send to Gemini
            try:
                response = self.client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=[prompt, pil_img]
                )
                if response.text:
                    full_text += response.text + "\n\n"
            except Exception as e:
                print(f"Error processing page {i+1} with Gemini: {e}")
                print(f"-> Falling back to fast local text extraction for page {i+1}...")
                full_text += page.get_text() + "\n\n"

            # Rate Limit Protection: Wait 4 seconds between API calls for the free tier
            if i < len(doc) - 1:
                time.sleep(4)

        return full_text
