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
    concepts: List[dict]  # Flat list of ALL concepts (all levels)
    pages: List[dict]
    vault_path: str
    status: str
    error: Optional[str]
    chunks: List[dict]  # List of {text, embedding, index}
    embeddings: Optional[np.ndarray]  # Matrix of all embeddings

    # Hierarchical processing fields
    concepts_to_process: List[dict]  # Queue of concepts awaiting sub-concept extraction
    current_depth: int  # Current recursion depth
    max_depth: int  # Maximum depth to recurse
    min_relevance: float  # Minimum RAG similarity for sub-concepts
    max_sub_concepts: int  # Maximum sub-concepts per parent


class ObsidianAgentWorkflow:
    """LangGraph workflow for document to Obsidian conversion"""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        voyage_api_key: Optional[str] = None,
        max_depth: int = 3,
        min_relevance: float = 0.5,
        max_sub_concepts: int = 8,
        intro_chunk_percentage: float = 0.2
    ):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        self.voyage_api_key = voyage_api_key or os.getenv("VOYAGE_API_KEY")
        if not self.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY environment variable not set")

        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.voyage_client = voyageai.Client(api_key=self.voyage_api_key)

        # Hierarchical extraction configuration
        self.max_depth = max_depth
        self.min_relevance = min_relevance
        self.max_sub_concepts = max_sub_concepts
        self.intro_chunk_percentage = intro_chunk_percentage

        self.workflow = self._build_workflow()
    
    def _build_workflow(self):
        """Build the hierarchical LangGraph workflow"""
        workflow = StateGraph(DocumentState)

        # Phase 1: Document preparation
        workflow.add_node("chunk_document", self.chunk_document)
        workflow.add_node("embed_chunks", self.embed_chunks)

        # Phase 2: Initial concept extraction (from intro/summary)
        workflow.add_node("extract_top_level_concepts", self.extract_top_level_concepts)

        # Phase 3: Recursive sub-concept extraction
        workflow.add_node("process_concept_queue", self.process_concept_queue)
        workflow.add_node("extract_sub_concepts", self.extract_sub_concepts)

        # Phase 4: Page generation and writing
        workflow.add_node("create_pages", self.create_pages)
        workflow.add_node("write_to_vault", self.write_to_vault)
        workflow.add_node("enhance_links", self.enhance_links)

        # Define edges
        workflow.set_entry_point("chunk_document")
        workflow.add_edge("chunk_document", "embed_chunks")
        workflow.add_edge("embed_chunks", "extract_top_level_concepts")
        workflow.add_edge("extract_top_level_concepts", "process_concept_queue")

        # Conditional edge: Keep processing or move to page creation?
        workflow.add_conditional_edges(
            "process_concept_queue",
            self.should_continue_extracting,
            {
                "extract_more": "extract_sub_concepts",
                "done": "create_pages"
            }
        )

        workflow.add_edge("extract_sub_concepts", "process_concept_queue")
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

    def extract_top_level_concepts(self, state: DocumentState) -> DocumentState:
        """Extract high-level concepts from document intro/summary/ToC"""
        print("\n🧠 Extracting top-level concepts from document intro...")

        if state.get('error'):
            return state

        try:
            chunks = state['chunks']
            num_chunks = len(chunks)

            # Take first N% of chunks (where intro/ToC/summary typically are)
            intro_size = max(10, int(num_chunks * self.intro_chunk_percentage))
            intro_size = min(intro_size, 40)  # Cap at 40 chunks
            intro_chunks = [chunks[i]['text'] for i in range(min(intro_size, num_chunks))]

            # Combine intro chunks
            intro_content = '\n\n---\n\n'.join(intro_chunks)

            print(f"  Analyzing first {len(intro_chunks)} chunks (intro/summary section)")

            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=16000,
                messages=[{
                    "role": "user",
                    "content": f"""
Analyze the introduction/summary section of this document and identify the main high-level concepts, topics, or themes.

Document Title: {state['document_title']}

Document Intro/Summary (first {len(intro_chunks)} of {num_chunks} sections):
{intro_content}

Instructions:
1. Extract ONLY the top-level, major concepts (not detailed sub-topics yet)
2. Focus on concepts explicitly mentioned in the intro/summary/table of contents
3. These will be the main organizational categories

For each top-level concept, extract:
1. Title (clear, concise name)
2. Brief description (2-3 sentences)
3. Related top-level concepts (other main concepts that connect)
4. Tags (relevant keywords, 3-5 tags)
5. Key points (3-5 main themes to explore)

Return as JSON array:
[
  {{
    "title": "Concept Name",
    "description": "Detailed description",
    "related": ["Related Concept 1", "Related Concept 2"],
    "tags": ["tag1", "tag2", "tag3"],
    "key_points": ["point1", "point2", "point3"]
  }},
  ...
]

Aim for 8-20 top-level concepts depending on document complexity.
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

            # Add hierarchy metadata to top-level concepts
            for i, concept in enumerate(concepts):
                concept['id'] = f"L1-{i}"
                concept['parent_id'] = None
                concept['level'] = 1
                concept['folder'] = "Level-1-Concepts"
                concept['has_children'] = False

            print(f"✓ Identified {len(concepts)} top-level concepts")
            for concept in concepts[:5]:
                print(f"  - {concept['title']}")
            if len(concepts) > 5:
                print(f"  ... and {len(concepts) - 5} more")

            return {
                **state,
                "concepts": concepts,
                "concepts_to_process": concepts.copy(),
                "current_depth": 1,
                "status": "top_level_extracted"
            }

        except Exception as e:
            print(f"❌ Error during top-level extraction: {e}")
            return {
                **state,
                "concepts": [],
                "concepts_to_process": [],
                "current_depth": 0,
                "status": "error",
                "error": str(e)
            }

    def process_concept_queue(self, state: DocumentState) -> DocumentState:
        """Process the queue of concepts awaiting sub-concept extraction"""
        print(f"\n📋 Concepts in queue: {len(state['concepts_to_process'])}")
        print(f"   Current depth: {state['current_depth']}/{state['max_depth']}")

        # Just pass through - the conditional edge will decide next step
        return state

    def should_continue_extracting(self, state: DocumentState) -> str:
        """
        Decide whether to continue extracting sub-concepts or move to page creation

        Returns:
            "extract_more" if there are concepts to process and depth < max_depth
            "done" if queue is empty or max depth reached
        """
        has_concepts_to_process = len(state['concepts_to_process']) > 0
        within_depth_limit = state['current_depth'] < state['max_depth']

        if has_concepts_to_process and within_depth_limit:
            return "extract_more"
        else:
            print("\n✓ Concept extraction complete")
            print(f"  Total concepts: {len(state['concepts'])}")
            print(f"  Max depth reached: {state['current_depth']}")
            return "done"

    def extract_sub_concepts(self, state: DocumentState) -> DocumentState:
        """
        For each concept in the queue:
        1. Use RAG to retrieve relevant chunks
        2. Analyze content + chunks to extract sub-concepts
        3. Add sub-concepts to concepts list and queue
        """
        print(f"\n🔍 Extracting sub-concepts at depth {state['current_depth'] + 1}...")

        if state.get('error'):
            return state

        current_concepts = state['concepts_to_process']
        new_sub_concepts = []
        all_concepts = state['concepts'].copy()

        for parent_concept in current_concepts:
            print(f"  Processing: {parent_concept['title']}")

            # Step 1: Retrieve relevant chunks using RAG
            query = f"{parent_concept['title']}: {parent_concept['description']}"
            relevant_chunks = self._retrieve_relevant_chunks(
                query,
                state,
                top_k=20  # More chunks for sub-concept extraction
            )

            # Step 2: Ask Claude to identify sub-concepts
            sub_concepts = self._extract_sub_concepts_from_chunks(
                parent_concept,
                relevant_chunks,
                state
            )

            if sub_concepts:
                print(f"    → Found {len(sub_concepts)} sub-concepts")
                parent_concept['has_children'] = True

                # Update parent in all_concepts
                for concept in all_concepts:
                    if concept['id'] == parent_concept['id']:
                        concept['has_children'] = True
                        break

                # Add metadata to sub-concepts
                for i, sub_concept in enumerate(sub_concepts):
                    sub_concept['id'] = f"{parent_concept['id']}-{i}"
                    sub_concept['parent_id'] = parent_concept['id']
                    sub_concept['level'] = parent_concept['level'] + 1
                    sub_concept['folder'] = f"Level-{sub_concept['level']}-Concepts/{parent_concept['title']}"
                    sub_concept['has_children'] = False

                new_sub_concepts.extend(sub_concepts)
                all_concepts.extend(sub_concepts)
            else:
                print(f"    → No sub-concepts (atomic concept)")

        return {
            **state,
            "concepts": all_concepts,
            "concepts_to_process": new_sub_concepts,  # Next iteration processes these
            "current_depth": state['current_depth'] + 1,
            "status": f"extracted_level_{state['current_depth'] + 1}"
        }

    def _extract_sub_concepts_from_chunks(
        self,
        parent_concept: dict,
        relevant_chunks: List[dict],
        state: DocumentState
    ) -> List[dict]:
        """
        Use Claude to analyze retrieved chunks and extract sub-concepts

        Returns:
            List of sub-concept dictionaries, or empty list if no sub-concepts found
        """

        # Combine chunks
        chunk_content = '\n\n---\n\n'.join([
            f"[Relevance: {chunk['similarity']:.3f}]\n{chunk['text']}"
            for chunk in relevant_chunks
        ])

        # Calculate average relevance to determine if we have enough content
        avg_relevance = sum(c['similarity'] for c in relevant_chunks) / len(relevant_chunks)

        # If relevance is too low, this concept doesn't have enough supporting material
        if avg_relevance < state['min_relevance']:
            print(f"    ⚠️  Low relevance ({avg_relevance:.2f}) - skipping sub-concepts")
            return []

        try:
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=8000,
                messages=[{
                    "role": "user",
                    "content": f"""
Analyze the following content about "{parent_concept['title']}" and identify meaningful sub-concepts that should become separate pages.

Parent Concept: {parent_concept['title']}
Description: {parent_concept['description']}

Retrieved Content from Document:
{chunk_content}

Instructions:
1. Identify 3-{state['max_sub_concepts']} distinct sub-concepts within this parent concept
2. Each sub-concept should:
   - Be substantial enough to warrant its own page (has multiple key points)
   - Be clearly discussed in the retrieved content
   - Be more specific than the parent concept
   - Not overlap significantly with sibling concepts

3. ONLY extract sub-concepts if there is sufficient detail in the content
4. If the parent concept is already atomic (no meaningful sub-divisions), return an empty array

Return as JSON array:
[
  {{
    "title": "Sub-Concept Name",
    "description": "Brief 2-3 sentence description",
    "related": ["Sibling Concept 1"],
    "tags": ["tag1", "tag2"],
    "key_points": ["point1", "point2", "point3"]
  }},
  ...
]

Return [] if no sub-concepts should be extracted.
                    """
                }]
            )

            # Parse response
            concepts_text = response.content[0].text.strip()

            # Extract JSON
            if "```json" in concepts_text:
                concepts_text = concepts_text.split("```json")[1].split("```")[0]
            elif "```" in concepts_text:
                concepts_text = concepts_text.split("```")[1].split("```")[0]

            sub_concepts = json.loads(concepts_text.strip())
            return sub_concepts if sub_concepts else []

        except json.JSONDecodeError:
            print(f"    ⚠️  Failed to parse sub-concepts JSON")
            return []
        except Exception as e:
            print(f"    ⚠️  Error extracting sub-concepts: {e}")
            return []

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
        """Generate a single Obsidian page with full content using RAG retrieval and hierarchy navigation"""

        # Find parent and children concepts
        parent = None
        children = []
        siblings = []

        for c in all_concepts:
            if c.get('id') == concept.get('parent_id'):
                parent = c
            if c.get('parent_id') == concept.get('id'):
                children.append(c)
            if c.get('parent_id') == concept.get('parent_id') and c.get('id') != concept.get('id'):
                siblings.append(c)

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

        # Build hierarchy navigation section
        nav_section = ""
        if parent:
            nav_section += f"> **↑ Parent**: [[{parent['title']}]]\n\n"
        if children:
            nav_section += "> **↓ Sub-concepts**:\n"
            for child in children:
                nav_section += f"> - [[{child['title']}]]\n"
            nav_section += "\n"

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
- Hierarchy Level: {concept.get('level', 1)}
- Parent concept: {parent['title'] if parent else 'None (top-level)'}
- Has sub-concepts: {'Yes (' + str(len(children)) + ')' if children else 'No (atomic concept)'}
- Related concepts that exist as pages: {related_titles[:20]}  # Limit to first 20

Relevant content from the document (retrieved using semantic search):
{retrieved_content}

Create a detailed, well-structured page with:

1. YAML frontmatter at the top:
---
tags: {concept['tags']}
created: {datetime.now().strftime('%Y-%m-%d')}
source: {doc_title}
level: {concept.get('level', 1)}
---

2. Main heading: # {concept['title']}

3. Hierarchy Navigation (immediately after the heading):
{nav_section if nav_section else '(No hierarchy navigation - top level concept)'}

4. Overview section (## Overview)
   - Clear definition/introduction
   - Why this concept matters
   - How it relates to parent concept (if applicable)

5. Detailed explanation (## Detailed Explanation or ## How It Works)
   - In-depth coverage
   - Step-by-step breakdown if applicable
   - Key principles

6. Examples section (## Examples)
   - Concrete examples from the document
   - Real-world applications
   - Code examples if relevant

7. Related Concepts section (## Related Concepts)
   - Use [[Page Name]] syntax to link to related pages
   - Link to: {concept.get('related', [])}
   - Brief explanation of how they relate

8. When to Use / Best Practices section (## When to Use or ## Best Practices)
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
        """Write all pages to the Obsidian vault with hierarchical folder structure"""
        print("\n💾 Writing to vault...")

        if state.get('error'):
            return state

        vault_path = Path(state['vault_path'])

        try:
            # Create vault directory if it doesn't exist
            vault_path.mkdir(parents=True, exist_ok=True)

            # Create hierarchical folder structure
            # Folders may contain slashes for nested structure (e.g., "Level-2-Concepts/Neural-Networks")
            folders = set(page['folder'] for page in state['pages'])
            for folder in folders:
                folder_path = vault_path / folder
                folder_path.mkdir(parents=True, exist_ok=True)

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
        """Create hierarchical index/MOC page for the vault"""

        # Find all top-level concepts
        top_level = [c for c in state['concepts'] if c.get('level') == 1]

        # Calculate statistics by level
        by_level = {}
        for concept in state['concepts']:
            level = concept.get('level', 1)
            by_level[level] = by_level.get(level, 0) + 1

        index_content = f"""---
tags: [index, moc]
created: {datetime.now().strftime('%Y-%m-%d')}
---

# {state['document_title']} - Hierarchical Index

This vault was automatically generated from: **{state['document_title']}**

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}

## Concept Hierarchy

Navigate from top-level concepts down to detailed sub-concepts:

"""

        def render_concept_tree(concept, depth=0):
            """Recursively render concept tree"""
            indent = "  " * depth
            content = f"{indent}- [[{concept['title']}]]"

            if concept.get('has_children'):
                content += " ↓\n"
                # Find children
                children = [c for c in state['concepts'] if c.get('parent_id') == concept.get('id')]
                for child in sorted(children, key=lambda x: x['title']):
                    content += render_concept_tree(child, depth + 1)
            else:
                content += "\n"

            return content

        for concept in sorted(top_level, key=lambda x: x['title']):
            index_content += render_concept_tree(concept)

        # Add statistics
        index_content += f"\n\n## Statistics\n\n"
        index_content += f"- **Total concepts**: {len(state['concepts'])}\n"
        for level in sorted(by_level.keys()):
            index_content += f"- **Level {level}**: {by_level[level]} concepts\n"
        index_content += f"- **Max depth**: {max(c.get('level', 1) for c in state['concepts'])}\n"
        index_content += f"- **Total pages**: {len(state['pages'])}\n"

        index_content += f"\n\n---\n\n*Generated by Vault Forge with hierarchical concept extraction*\n"

        with open(vault_path / "INDEX.md", 'w', encoding='utf-8') as f:
            f.write(index_content)

        print(f"  ✓ Created hierarchical INDEX.md")
    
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

        # Create a folder named after the document inside vault_path
        # Sanitize document title for folder name
        folder_name = document_title.replace(' ', '-').replace('/', '-').replace('\\', '-')
        actual_vault_path = str(Path(vault_path) / folder_name)

        print(f"📝 Document: {document_title}")
        print(f"📊 Length: {len(content)} characters")
        print(f"🎯 Target vault: {actual_vault_path}")
        
        # Initialize state
        initial_state = {
            "original_content": content,
            "document_title": document_title,
            "concepts": [],
            "pages": [],
            "vault_path": actual_vault_path,
            "status": "initialized",
            "error": None,
            "chunks": [],
            "embeddings": None,
            # Hierarchical processing fields
            "concepts_to_process": [],
            "current_depth": 0,
            "max_depth": self.max_depth,
            "min_relevance": self.min_relevance,
            "max_sub_concepts": self.max_sub_concepts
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