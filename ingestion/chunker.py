# Text chunking module
from typing import List

class TextChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # The separators we will try, in order of priority (Paragraph -> Sentence -> Word -> Char)
        self.separators = ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> List[str]:
        """
        Splits text into overlapping chunks using the recursive character method.
        This mirrors the logic of LangChain's RecursiveCharacterTextSplitter.
        """
        return self._split_text(text, self.separators)

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        """Recursive helper function."""
        # Base case: if text is smaller than chunk size, it's a single chunk
        if len(text) <= self.chunk_size:
            return [text]

        # Find the best separator to use for this text block
        separator = separators[-1]
        new_separators = []
        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break
            if sep in text:
                separator = sep
                new_separators = separators[i + 1:]
                break

        # Split the text using the chosen separator
        splits = self._split_with_separator(text, separator)
        
        # Merge the splits back into chunks of the appropriate size
        good_splits = []
        _separator = separator if separator is not None else ""
        for split in splits:
            if len(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if new_separators:
                    # If a split is STILL too big, recursively chop it with a smaller separator
                    good_splits.extend(self._split_text(split, new_separators))
                else:
                    good_splits.append(split)

        return self._merge_splits(good_splits, _separator)

    def _split_with_separator(self, text: str, separator: str) -> List[str]:
        if separator:
            return text.split(separator)
        return list(text)

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Merges small splits together until they hit the chunk_size limit, preserving overlap."""
        docs = []
        current_doc = []
        total = 0

        for split in splits:
            _len = len(split) + (len(separator) if current_doc else 0)
            
            # If adding this split exceeds our chunk size, save the current chunk and start a new one
            if total + _len > self.chunk_size:
                if total > 0:
                    docs.append(separator.join(current_doc))
                
                # Now we need to handle the overlap! Keep some of the old splits for the new chunk
                while total > self.chunk_overlap or (
                    total + _len > self.chunk_size and total > 0
                ):
                    total -= len(current_doc[0]) + (len(separator) if len(current_doc) > 1 else 0)
                    current_doc.pop(0)

            current_doc.append(split)
            total += _len

        if current_doc:
            docs.append(separator.join(current_doc))

        return docs

# Example usage:
if __name__ == "__main__":
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    sample_text = "This is a paragraph.\n\nThis is another paragraph. It is quite long and we might need to split it by sentences if it gets too big. Let's see what happens!"
    chunks = chunker.split_text(sample_text)
    for i, c in enumerate(chunks):
        print(f"--- Chunk {i} ---\n{c}\n")
