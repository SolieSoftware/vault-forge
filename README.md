# Document to Obsidian Vault Converter

Transform your documents into beautifully structured Obsidian vaults using AI.

**Powered by Claude 4 Sonnet + LangGraph**

## Features

✨ **Automatic Structure Detection** - AI identifies main concepts and creates separate pages
📑 **Smart Linking** - Adds `[[internal links]]` between related concepts
🏷️ **Auto-tagging** - Categorizes and tags content automatically
📊 **Folder Organization** - Groups pages into logical folders
📚 **Index Generation** - Creates overview page with all links
🔄 **LangGraph Workflow** - Reliable multi-step processing

## Installation

### 1. Clone or Download

```bash
# Option A: If you have git
git clone <repo-url>
cd doc-to-obsidian

# Option B: Or just download the files
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set API Keys

Get your API keys from:
- Anthropic: https://console.anthropic.com/
- Voyage AI: https://dash.voyageai.com/

```bash
# Set as environment variables (recommended)
export ANTHROPIC_API_KEY='sk-ant-...'
export VOYAGE_API_KEY='pa-...'

# Or pass them directly when running (see below)
```

## Usage

### Option 1: Terminal CLI (Quick & Easy)

```bash
# Basic usage
python cli.py your_document.md ./output_vault

# With custom title
python cli.py document.md ./my_vault --title "Agentic Design Patterns"

# Pass API key directly
python cli.py document.md ./my_vault --api-key sk-ant-...

# Show help
python cli.py --help
```

**Example:**

```bash
python cli.py agentic_patterns.md ./agentic_vault --title "Agentic Design Patterns"
```

**Output:**
```
╔═══════════════════════════════════════════════════════╗
║   Document to Obsidian Vault Converter               ║
║   Powered by Claude + LangGraph                       ║
╚═══════════════════════════════════════════════════════╝

📄 Reading document: agentic_patterns.md
📝 Document: Agentic Design Patterns
📊 Length: 12458 characters
🎯 Target vault: ./agentic_vault

============================================================
Starting LangGraph Workflow
============================================================

🧠 Analyzing document structure...
✓ Identified 8 concepts
  - ReAct Pattern (Patterns)
  - Planning Pattern (Patterns)
  - Tool Use Pattern (Patterns)
  - AutoGPT (Examples)
  - LangChain Agents (Examples)
  ... and 3 more

✍️  Generating pages...
  [1/8] Creating: ReAct Pattern
  [2/8] Creating: Planning Pattern
  ...
✓ Generated 8 pages successfully

💾 Writing to vault...
  ✓ Patterns/ReAct Pattern.md
  ✓ Patterns/Planning Pattern.md
  ✓ Patterns/Tool Use Pattern.md
  ✓ Examples/AutoGPT.md
  ✓ Examples/LangChain Agents.md
  ...
  ✓ Created INDEX.md

✅ Successfully wrote 8 pages to ./agentic_vault

🔗 Enhancing cross-links...
✓ Links enhanced

============================================================
✅ WORKFLOW COMPLETE!
Created 8 pages in ./agentic_vault
============================================================

🎉 SUCCESS! Your Obsidian vault is ready.

📁 Location: /path/to/agentic_vault
📄 Pages created: 8

📊 Breakdown by folder:
   Examples: 2 pages
   Patterns: 3 pages
   Tools: 3 pages

💡 Next steps:
   1. Open /path/to/agentic_vault in Obsidian
   2. Start with INDEX.md to see all pages
   3. Explore the [[linked]] pages
```

### Option 2: Web UI (Visual & Interactive)

```bash
# Launch the UI
python ui.py
```

Then open your browser to: **http://localhost:7860**

**Features:**
- 📤 Drag & drop document upload
- 🎯 Custom vault naming
- 🔑 API key input (or use environment variable)
- 📊 Real-time status updates
- ⬇️ Download vault as ZIP

**Screenshot:**
```
┌─────────────────────────────────────────────┐
│  📚 Document to Obsidian Vault Converter    │
├─────────────────────────────────────────────┤
│                                             │
│  📄 Input               📊 Output           │
│  ┌─────────────┐       ┌─────────────┐     │
│  │Upload Doc   │       │Status:      │     │
│  │             │       │✅ SUCCESS!  │     │
│  │[Choose File]│       │             │     │
│  └─────────────┘       │Created 8    │     │
│                        │pages...     │     │
│  Vault Name:           └─────────────┘     │
│  [my_vault    ]                            │
│                        📦 Download ZIP      │
│  Document Title:       [Download]          │
│  [Optional    ]                            │
│                                             │
│  API Key:                                  │
│  [sk-ant-... ]                             │
│                                             │
│  [🚀 Generate Vault]                       │
│                                             │
└─────────────────────────────────────────────┘
```

### Option 3: Python Script (Programmatic)

```python
from doc_to_obsidian import ObsidianAgentWorkflow

# Initialize agent
agent = ObsidianAgentWorkflow(api_key="sk-ant-...")

# Process document
result = agent.process(
    document_path="your_document.md",
    vault_path="./output_vault",
    document_title="Optional Custom Title"
)

# Check result
if result['status'] == 'complete':
    print(f"✅ Created {len(result['pages'])} pages")
    for page in result['pages']:
        print(f"  - {page['title']}")
else:
    print(f"❌ Error: {result.get('error')}")
```

## What Gets Generated

### File Structure

```
my_vault/
├── INDEX.md                    # Overview page with all links
├── Patterns/
│   ├── ReAct Pattern.md
│   ├── Planning Pattern.md
│   └── Tool Use Pattern.md
├── Examples/
│   ├── AutoGPT.md
│   └── LangChain Agents.md
└── Tools/
    └── Function Calling.md
```

### Example Page Format

```markdown
---
tags: [agentic, react, reasoning]
created: 2025-01-07
source: Agentic Design Patterns
---

# ReAct Pattern

## Overview

The ReAct pattern combines reasoning and acting in an iterative loop...

## How It Works

1. **Think** - Reason about the current state
2. **Act** - Take an action based on reasoning
3. **Observe** - See the results
4. **Repeat** - Continue until goal achieved

## Examples

### AutoGPT
AutoGPT uses the ReAct pattern to autonomously complete tasks...

### LangChain Agents
LangChain implements ReAct through its agent framework...

## Related Concepts

- [[Tool Use Pattern]] - ReAct often involves tool usage
- [[Planning Pattern]] - Contrast with upfront planning
- [[AutoGPT]] - Implementation example

## When to Use

- Dynamic environments requiring feedback
- Uncertain outcomes
- Need for iterative problem-solving

## Code Example

```python
def react_loop(problem, max_iterations=10):
    for i in range(max_iterations):
        thought = reason(problem)
        action = decide_action(thought)
        observation = execute(action)
        
        if is_solved(observation):
            return observation
        
        problem = update_problem(observation)
```

---

*This page is part of the [[INDEX|Agentic Design Patterns]] vault.*
```

## Tips for Best Results

### Document Format
- **Markdown (.md)** works best
- **Plain text (.txt)** also supported
- Longer documents (2000+ words) work better
- Well-structured content produces better organization

### What Works Well
- ✅ Technical documentation
- ✅ Design patterns
- ✅ Tutorial content
- ✅ Research papers
- ✅ Knowledge base articles
- ✅ Concept explanations

### Vault Organization
- Choose descriptive vault names (no spaces recommended)
- Add custom titles to improve concept extraction
- The agent will automatically:
  - Create folder structure
  - Add YAML frontmatter
  - Link related concepts
  - Generate index page

## How It Works

### LangGraph Workflow with RAG

```
┌─────────────────────┐
│ 1. Chunk Document   │
│   - Semantic split  │
│   - 1500 char chunks│
│   - 200 char overlap│
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ 2. Generate         │
│    Embeddings       │
│   - Voyage AI       │
│   - voyage-3 model  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ 3. Analyze Document │
│   - Sample chunks   │
│   - Extract concepts│
│   - Identify topics │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ 4. Generate Pages   │
│   - RAG retrieval   │
│   - Top-15 chunks   │
│   - Create content  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ 5. Write to Vault   │
│   - Save files      │
│   - Create folders  │
│   - Generate index  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ 6. Enhance Links    │
│   - Add cross-refs  │
│   - Verify structure│
└─────────────────────┘
```

### AI Processing (RAG Architecture)
1. **Semantic chunking** splits the book into ~1500 character chunks
2. **Voyage AI** generates embeddings for all chunks (~$0.01 per book)
3. **Claude samples** chunks across the book to identify main concepts
4. **For each concept**, retrieves the 15 most relevant chunks using similarity search
5. **Claude generates** detailed pages from retrieved chunks only
6. **Adds internal links** using `[[Page Name]]` syntax
7. **Creates index** for easy navigation

**Why RAG?** This approach handles books of any size by retrieving only relevant sections for each concept, ensuring complete coverage while staying within token limits.

## Costs

Using Claude 4 Sonnet API + Voyage AI:
- **Books (200-400 pages / 50,000-100,000 words)**:
  - Embeddings (Voyage AI): ~$0.01-0.02 (often free tier)
  - Claude analysis & generation: ~$2.00-5.00
  - **Total: ~$2-5 per book**
- **Shorter documents (< 20,000 words)**:
  - Embeddings: ~$0.01 (free tier)
  - Claude: ~$0.50-2.00
  - **Total: ~$0.50-2.00**

*Actual costs depend on document length and number of concepts identified. Embedding costs are negligible compared to Claude API usage.*

## Troubleshooting

### "ANTHROPIC_API_KEY not set" or "VOYAGE_API_KEY not set"
```bash
export ANTHROPIC_API_KEY='sk-ant-...'
export VOYAGE_API_KEY='pa-...'
# Or pass with --api-key and --voyage-key flags
```

### "Document not found"
- Check file path is correct
- Use absolute path if relative doesn't work
- Ensure file has .md or .txt extension

### "Error during analysis"
- Check your API key is valid
- Ensure you have API credits
- Try with a smaller document first

### Output vault is empty
- Check the console for errors
- Verify write permissions for output directory
- Try a different output path

## Advanced Usage

### Custom Folder Structure

The agent automatically determines folder structure, but you can influence it by organizing your input document with clear sections:

```markdown
# Main Topic

## Category 1: Patterns
Content about patterns...

## Category 2: Examples
Content about examples...

## Category 3: Tools
Content about tools...
```

### Processing Multiple Documents

```python
from doc_to_obsidian import ObsidianAgentWorkflow

agent = ObsidianAgentWorkflow()

documents = [
    "design_patterns.md",
    "best_practices.md",
    "case_studies.md"
]

for doc in documents:
    # Each creates separate vault
    agent.process(doc, f"./vault_{doc.stem}")

# Or merge into one vault by using same vault_path
for doc in documents:
    agent.process(doc, "./combined_vault")
```

## Roadmap

Completed features:
- [x] Support for PDF input
- [x] RAG-based architecture for books
- [x] Semantic chunking with embeddings

Planned features:
- [ ] Custom templates
- [ ] Batch processing UI
- [ ] Graph visualization of concepts
- [ ] Export to other formats (Notion, Confluence)
- [ ] Incremental updates to existing vaults
- [ ] Support for other embedding providers (OpenAI, local models)

## Contributing

Contributions welcome! Areas for improvement:
- Better concept extraction prompts
- Additional document format support
- UI enhancements
- Testing suite

## License

MIT License - feel free to use and modify

## Support

Issues? Questions?
- Open an issue on GitHub
- Check the troubleshooting section above
- Review the examples in the code

---

**Built with ❤️ using Claude 4 Sonnet + LangGraph**
