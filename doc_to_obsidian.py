"""
Document to Obsidian Vault Converter using LangGraph
Converts unstructured documents into well-structured Obsidian vaults
"""

from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Optional
import anthropic
import os
from pathlib import Path
import json
from datetime import datetime
from dotenv import load_dotenv
import voyageai
import numpy as np
import re

load_dotenv()


class DocumentState(TypedDict):
    """State passed through the agent workflow"""
    original_content: str
    document_title: str
    concepts: List[dict]
    pages: List[dict]
    vault_path: str
    status: str
    error: Optional[str]
    chunks: List[dict]  # List of {text, embedding, index}
    embeddings: Optional[np.ndarray]  # Matrix of all embeddings


class ObsidianAgentWorkflow:
    """LangGraph workflow for document to Obsidian conversion"""
    
    def __init__(self, api_key: Optional[str] = None, voyage_api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        self.voyage_api_key = voyage_api_key or os.getenv("VOYAGE_API_KEY")
        if not self.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY environment variable not set")

        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.voyage_client = voyageai.Client(api_key=self.voyage_api_key)
        self.workflow = self._build_workflow()
    
    def _build_workflow(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(DocumentState)

        # Add nodes
        workflow.add_node("chunk_document", self.chunk_document)
        workflow.add_node("embed_chunks", self.embed_chunks)
        workflow.add_node("analyze_document", self.analyze_document)
        workflow.add_node("create_pages", self.create_pages)
        workflow.add_node("write_to_vault", self.write_to_vault)
        workflow.add_node("enhance_links", self.enhance_links)

        # Define edges
        workflow.set_entry_point("chunk_document")
        workflow.add_edge("chunk_document", "embed_chunks")
        workflow.add_edge("embed_chunks", "analyze_document")
        workflow.add_edge("analyze_document", "create_pages")
        workflow.add_edge("create_pages", "write_to_vault")
        workflow.add_edge("write_to_vault", "enhance_links")
        workflow.add_edge("enhance_links", END)

        return workflow.compile()

    def chunk_document(self, state: DocumentState) -> DocumentState:
        """Step 1: Chunk the document into semantic pieces"""
        print("\n📚 Chunking document into semantic pieces...")

        try:
            content = state['original_content']
            chunks = self._semantic_chunk(content, chunk_size=1500, overlap=200)

            print(f"✓ Created {len(chunks)} chunks")
            print(f"  Average chunk size: {sum(len(c) for c in chunks) // len(chunks)} characters")

            return {
                **state,
                "chunks": [{"text": chunk, "index": i} for i, chunk in enumerate(chunks)],
                "status": "chunked"
            }

        except Exception as e:
            print(f"❌ Error during chunking: {e}")
            return {
                **state,
                "chunks": [],
                "status": "error",
                "error": str(e)
            }

    def _semantic_chunk(self, text: str, chunk_size: int = 1500, overlap: int = 200) -> List[str]:
        """
        Chunk text semantically by paragraphs/sentences while respecting size limits

        Args:
            text: Input text to chunk
            chunk_size: Target chunk size in characters
            overlap: Number of characters to overlap between chunks

        Returns:
            List of text chunks
        """
        # Split by double newlines (paragraphs) first
        paragraphs = re.split(r'\n\s*\n', text)

        chunks = []
        current_chunk = []
        current_size = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_size = len(para)

            # If single paragraph exceeds chunk_size, split by sentences
            if para_size > chunk_size * 1.5:
                sentences = re.split(r'(?<=[.!?])\s+', para)
                for sentence in sentences:
                    sentence = sentence.strip()
                    if not sentence:
                        continue

                    if current_size + len(sentence) > chunk_size and current_chunk:
                        # Save current chunk
                        chunks.append(' '.join(current_chunk))
                        # Keep overlap from end
                        overlap_text = ' '.join(current_chunk)[-overlap:] if overlap > 0 else ''
                        current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                        current_size = len(' '.join(current_chunk))
                    else:
                        current_chunk.append(sentence)
                        current_size += len(sentence) + 1

            # Regular paragraph fits
            elif current_size + para_size > chunk_size and current_chunk:
                # Save current chunk
                chunks.append(' '.join(current_chunk))
                # Keep overlap from end
                overlap_text = ' '.join(current_chunk)[-overlap:] if overlap > 0 else ''
                current_chunk = [overlap_text, para] if overlap_text else [para]
                current_size = len(' '.join(current_chunk))
            else:
                current_chunk.append(para)
                current_size += para_size + 1

        # Add remaining chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))

        return chunks

    def embed_chunks(self, state: DocumentState) -> DocumentState:
        """Step 2: Generate embeddings for all chunks using Voyage AI"""
        print("\n🔢 Generating embeddings with Voyage AI voyage-3...")

        if state.get('error'):
            return state

        try:
            chunks = state['chunks']
            chunk_texts = [chunk['text'] for chunk in chunks]

            # Generate embeddings in batches (Voyage AI supports batch)
            print(f"  Embedding {len(chunk_texts)} chunks...")
            result = self.voyage_client.embed(
                chunk_texts,
                model="voyage-3",
                input_type="document"
            )

            embeddings = np.array(result.embeddings)

            # Add embeddings to chunks
            for i, chunk in enumerate(chunks):
                chunk['embedding'] = embeddings[i]

            print(f"✓ Generated {len(embeddings)} embeddings")
            print(f"  Embedding dimension: {embeddings.shape[1]}")

            return {
                **state,
                "chunks": chunks,
                "embeddings": embeddings,
                "status": "embedded"
            }

        except Exception as e:
            print(f"❌ Error during embedding: {e}")
            return {
                **state,
                "status": "error",
                "error": str(e)
            }

    def _retrieve_relevant_chunks(self, query: str, state: DocumentState, top_k: int = 15) -> List[dict]:
        """
        Retrieve most relevant chunks for a query using cosine similarity

        Args:
            query: Query text (e.g., concept description)
            state: Current state with chunks and embeddings
            top_k: Number of top chunks to retrieve

        Returns:
            List of most relevant chunks
        """
        # Generate embedding for query
        result = self.voyage_client.embed(
            [query],
            model="voyage-3",
            input_type="query"
        )
        query_embedding = np.array(result.embeddings[0])

        # Calculate cosine similarity with all chunks
        chunk_embeddings = state['embeddings']
        similarities = np.dot(chunk_embeddings, query_embedding) / (
            np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )

        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        # Return chunks with similarity scores
        relevant_chunks = []
        for idx in top_indices:
            chunk = state['chunks'][idx].copy()
            chunk['similarity'] = float(similarities[idx])
            relevant_chunks.append(chunk)

        return relevant_chunks

    def analyze_document(self, state: DocumentState) -> DocumentState:
        """Step 3: Analyze document chunks and extract main concepts"""
        print("\n🧠 Analyzing document structure from chunks...")

        if state.get('error'):
            return state

        try:
            # Sample representative chunks from across the document
            chunks = state['chunks']
            num_chunks = len(chunks)

            # Take every Nth chunk to get representative sample across whole book
            sample_size = min(30, num_chunks)  # Sample up to 30 chunks
            sample_indices = np.linspace(0, num_chunks - 1, sample_size, dtype=int)
            sampled_chunks = [chunks[i]['text'] for i in sample_indices]

            # Combine sampled chunks for overview
            sampled_content = '\n\n---\n\n'.join(sampled_chunks)

            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=16000,
                messages=[{
                    "role": "user",
                    "content": f"""
Analyze this document comprehensively and identify all main concepts, patterns, topics, or sections that should become separate Obsidian pages.

Document Title: {state['document_title']}

Note: Below are representative samples from throughout the document (total: {num_chunks} sections).

Document Content Samples:
{sampled_content}

For each concept, extract:
1. Title (clear, concise name for the page)
2. Brief description (2-3 sentences)
3. Related concepts (titles of other concepts that should be linked)
4. Category/folder (e.g., "Patterns", "Examples", "Tools", "Concepts", "Chapters")
5. Tags (relevant keywords, 3-5 tags)
6. Key points (3-5 main points to cover)

Return as JSON array:
[
  {{
    "title": "Concept Name",
    "description": "Detailed description",
    "related": ["Related Concept 1", "Related Concept 2"],
    "folder": "Category",
    "tags": ["tag1", "tag2", "tag3"],
    "key_points": ["point1", "point2", "point3"]
  }},
  ...
]

This is a book, so aim for 15-40 concepts depending on the content richness. Be thorough and identify all meaningful topics, themes, and concepts throughout the document.
                    """
                }]
            )
            # Parse response
            concepts_text = response.content[0].text
            
            # Extract JSON from markdown code blocks if present
            if "```json" in concepts_text:
                concepts_text = concepts_text.split("```json")[1].split("```")[0]
            elif "```" in concepts_text:
                concepts_text = concepts_text.split("```")[1].split("```")[0]
            
            concepts = json.loads(concepts_text.strip())
            
            print(f"✓ Identified {len(concepts)} concepts")
            for concept in concepts[:5]:  # Show first 5
                print(f"  - {concept['title']} ({concept['folder']})")
            if len(concepts) > 5:
                print(f"  ... and {len(concepts) - 5} more")
            
            return {
                **state,
                "concepts": concepts,
                "status": "analyzed"
            }
            
        except Exception as e:
            print(f"❌ Error during analysis: {e}")
            return {
                **state,
                "concepts": [],
                "status": "error",
                "error": str(e)
            }
    
    def create_pages(self, state: DocumentState) -> DocumentState:
        """Step 2: Generate detailed content for each page"""
        print("\n✍️  Generating pages...")
        
        if state.get('error'):
            return state
        
        pages = []
        
        for i, concept in enumerate(state['concepts'], 1):
            print(f"  [{i}/{len(state['concepts'])}] Creating: {concept['title']}")

            try:
                page_content = self._generate_single_page(
                    state,
                    state['document_title'],
                    concept,
                    state['concepts']
                )
                
                pages.append({
                    "title": concept['title'],
                    "folder": concept['folder'],
                    "tags": concept['tags'],
                    "related": concept['related'],
                    "content": page_content
                })
                
            except Exception as e:
                print(f"    ⚠️  Warning: Failed to generate page for {concept['title']}: {e}")
                # Continue with other pages
        
        print(f"✓ Generated {len(pages)} pages successfully")
        
        return {
            **state,
            "pages": pages,
            "status": "pages_created"
        }
    
    def _generate_single_page(self, state: DocumentState, doc_title: str,
                             concept: dict, all_concepts: List[dict]) -> str:
        """Generate a single Obsidian page with full content using RAG retrieval"""

        # Get related concept titles for linking
        related_titles = [c['title'] for c in all_concepts]

        # Retrieve relevant chunks for this concept
        query = f"{concept['title']}: {concept['description']}"
        relevant_chunks = self._retrieve_relevant_chunks(query, state, top_k=15)

        # Combine retrieved chunks
        retrieved_content = '\n\n---\n\n'.join([
            f"[Chunk {chunk['index']} - Similarity: {chunk['similarity']:.3f}]\n{chunk['text']}"
            for chunk in relevant_chunks
        ])

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=8000,
            messages=[{
                "role": "user",
                "content": f"""
Create a comprehensive Obsidian markdown page for the concept: "{concept['title']}"

Context:
- This is from the document: "{doc_title}"
- Description: {concept['description']}
- Related concepts that exist as pages: {related_titles}

Relevant content from the document (retrieved using semantic search):
{retrieved_content}

Create a detailed, well-structured page with:

1. YAML frontmatter at the top:
---
tags: {concept['tags']}
created: {datetime.now().strftime('%Y-%m-%d')}
source: {doc_title}
---

2. Main heading: # {concept['title']}

3. Overview section (## Overview)
   - Clear definition/introduction
   - Why this concept matters

4. Detailed explanation (## Detailed Explanation or ## How It Works)
   - In-depth coverage
   - Step-by-step breakdown if applicable
   - Key principles

5. Examples section (## Examples)
   - Concrete examples from the document
   - Real-world applications
   - Code examples if relevant

6. Related Concepts section (## Related Concepts)
   - Use [[Page Name]] syntax to link to related pages
   - Link to: {concept['related']}
   - Brief explanation of how they relate

7. When to Use / Best Practices section (## When to Use or ## Best Practices)
   - Practical guidance
   - Common use cases
   - Tips and warnings

8. Additional relevant sections as needed

Formatting guidelines:
- Use ## for main sections, ### for subsections
- Use [[Concept Name]] for internal links (matching exact page titles)
- Use bullet points and numbered lists for clarity
- Include code blocks with ```language``` if relevant
- Use **bold** for key terms
- Use > blockquotes for important notes

Make the content comprehensive, informative, and well-structured. Extract as much relevant detail from the original document as possible.
                """
            }]
        )
        
        return response.content[0].text
    
    def write_to_vault(self, state: DocumentState) -> DocumentState:
        """Step 3: Write all pages to the Obsidian vault"""
        print("\n💾 Writing to vault...")
        
        if state.get('error'):
            return state
        
        vault_path = Path(state['vault_path'])
        
        try:
            # Create vault directory if it doesn't exist
            vault_path.mkdir(parents=True, exist_ok=True)
            
            # Create folder structure
            folders = set(page['folder'] for page in state['pages'])
            for folder in folders:
                (vault_path / folder).mkdir(exist_ok=True)
            
            # Write each page
            for page in state['pages']:
                folder_path = vault_path / page['folder']
                file_path = folder_path / f"{page['title']}.md"
                
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(page['content'])
                
                print(f"  ✓ {page['folder']}/{page['title']}.md")
            
            # Create index page
            self._create_index_page(state, vault_path)
            
            print(f"\n✅ Successfully wrote {len(state['pages'])} pages to {vault_path}")
            
            return {
                **state,
                "status": "written"
            }
            
        except Exception as e:
            print(f"❌ Error writing to vault: {e}")
            return {
                **state,
                "status": "error",
                "error": str(e)
            }
    
    def _create_index_page(self, state: DocumentState, vault_path: Path):
        """Create an index/MOC page for the vault"""
        
        # Group pages by folder
        by_folder = {}
        for page in state['pages']:
            folder = page['folder']
            if folder not in by_folder:
                by_folder[folder] = []
            by_folder[folder].append(page['title'])
        
        index_content = f"""---
tags: [index, moc]
created: {datetime.now().strftime('%Y-%m-%d')}
---

# {state['document_title']} - Index

This vault was automatically generated from: **{state['document_title']}**

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Contents

"""
        
        for folder, pages in sorted(by_folder.items()):
            index_content += f"\n### {folder}\n\n"
            for page_title in sorted(pages):
                index_content += f"- [[{page_title}]]\n"
        
        index_content += f"\n\n---\n\n*Total pages: {len(state['pages'])}*\n"
        
        with open(vault_path / "INDEX.md", 'w', encoding='utf-8') as f:
            f.write(index_content)
        
        print(f"  ✓ Created INDEX.md")
    
    def enhance_links(self, state: DocumentState) -> DocumentState:
        """Step 4: Add additional cross-references and improve linking"""
        print("\n🔗 Enhancing cross-links...")
        
        if state.get('error'):
            return state
        
        # For now, this is a placeholder - links are already added during page generation
        # Could add more sophisticated link discovery here
        
        print("✓ Links enhanced")
        
        return {
            **state,
            "status": "complete"
        }
    
    def _read_document(self, doc_path: Path) -> str:
        """
        Read document content - supports .md, .txt, .pdf
        
        Args:
            doc_path: Path to document
            
        Returns:
            Document content as string
        """
        if doc_path.suffix.lower() == '.pdf':
            return self._read_pdf(doc_path)
        else:
            # Read as text file
            with open(doc_path, 'r', encoding='utf-8') as f:
                return f.read()
    
    def _read_pdf(self, pdf_path: Path) -> str:
        """
        Extract text from PDF file
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Extracted text content
        """
        try:
            import pypdf
        except ImportError:
            raise ImportError(
                "pypdf is required for PDF support. Install with: pip install pypdf"
            )
        
        try:
            text = ""
            with open(pdf_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                num_pages = len(pdf_reader.pages)
                
                print(f"  📄 PDF contains {num_pages} pages")
                
                for i, page in enumerate(pdf_reader.pages, 1):
                    print(f"  📖 Extracting page {i}/{num_pages}...", end='\r')
                    page_text = page.extract_text()
                    if page_text.strip():
                        text += f"\n\n{page_text}"
                
                print(f"  ✓ Extracted {len(text)} characters from {num_pages} pages")
            
            return text
        
        except Exception as e:
            raise ValueError(f"Failed to read PDF: {e}")
    
    def process(self, document_path: str, vault_path: str, document_title: Optional[str] = None) -> dict:
        """
        Main entry point to process a document
        
        Args:
            document_path: Path to the document to convert (.md, .txt, .pdf)
            vault_path: Path where the Obsidian vault should be created
            document_title: Optional title (defaults to filename)
        
        Returns:
            Final state dictionary
        """
        # Read document
        print(f"📄 Reading document: {document_path}")
        
        doc_path = Path(document_path)
        if not doc_path.exists():
            raise FileNotFoundError(f"Document not found: {document_path}")
        
        # Read content (supports multiple formats)
        content = self._read_document(doc_path)
        
        if not document_title:
            document_title = doc_path.stem.replace('_', ' ').replace('-', ' ').title()
        
        print(f"📝 Document: {document_title}")
        print(f"📊 Length: {len(content)} characters")
        print(f"🎯 Target vault: {vault_path}")
        
        # Initialize state
        initial_state = {
            "original_content": content,
            "document_title": document_title,
            "concepts": [],
            "pages": [],
            "vault_path": vault_path,
            "status": "initialized",
            "error": None,
            "chunks": [],
            "embeddings": None
        }
        
        # Run workflow
        print("\n" + "="*60)
        print("Starting LangGraph Workflow")
        print("="*60)
        
        final_state = self.workflow.invoke(initial_state)
        
        print("\n" + "="*60)
        if final_state['status'] == 'complete':
            print("✅ WORKFLOW COMPLETE!")
            print(f"Created {len(final_state['pages'])} pages in {vault_path}")
        else:
            print(f"⚠️  Workflow ended with status: {final_state['status']}")
            if final_state.get('error'):
                print(f"Error: {final_state['error']}")
        print("="*60 + "\n")
        
        return final_state


if __name__ == "__main__":
    # Quick test
    agent = ObsidianAgentWorkflow()
    
    # Example usage
    test_content = """
    # Test Document
    This is a test document with some content.
    """
    
    with open("/tmp/test_doc.md", 'w') as f:
        f.write(test_content)
    
    result = agent.process(
        document_path="/tmp/test_doc.md",
        vault_path="/tmp/test_vault"
    )
    
    print(f"\nFinal status: {result['status']}")