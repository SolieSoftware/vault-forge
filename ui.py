"""
Gradio UI for Document to Obsidian Converter

Launch with: python ui.py
Then open http://localhost:7860 in your browser
"""

import gradio as gr
import os
from pathlib import Path
import tempfile
import shutil
from doc_to_obsidian import ObsidianAgentWorkflow


def process_document(document_file, vault_name, document_title, api_key):
    """
    Process uploaded document and create Obsidian vault
    
    Returns:
        - Status message
        - Download link to vault (as zip)
    """
    
    if not document_file:
        return "❌ Please upload a document", None
    
    if not vault_name:
        return "❌ Please provide a vault name", None
    
    # Use API key from input or environment
    if api_key:
        os.environ['ANTHROPIC_API_KEY'] = api_key
    
    if not os.getenv('ANTHROPIC_API_KEY'):
        return "❌ Please provide an Anthropic API key", None
    
    try:
        # Create temporary directory for vault
        temp_dir = tempfile.mkdtemp()
        vault_path = Path(temp_dir) / vault_name
        
        # Initialize agent
        agent = ObsidianAgentWorkflow()
        
        # Process document
        result = agent.process(
            document_path=document_file.name,
            vault_path=str(vault_path),
            document_title=document_title if document_title else None
        )
        
        if result['status'] != 'complete':
            error_msg = result.get('error', 'Unknown error')
            return f"❌ Error: {error_msg}", None
        
        # Create zip file of vault
        zip_path = Path(temp_dir) / f"{vault_name}.zip"
        shutil.make_archive(
            str(zip_path.with_suffix('')),
            'zip',
            vault_path
        )
        
        # Success message
        success_msg = f"""
✅ SUCCESS! Your Obsidian vault is ready.

📊 Summary:
- Total pages created: {len(result['pages'])}
- Vault name: {vault_name}

📁 Folder breakdown:
"""
        
        # Count pages by folder
        folders = {}
        for page in result['pages']:
            folder = page['folder']
            folders[folder] = folders.get(folder, 0) + 1
        
        for folder, count in sorted(folders.items()):
            success_msg += f"\n  • {folder}: {count} pages"
        
        success_msg += f"""

💡 Next steps:
1. Download the vault using the button below
2. Extract the zip file
3. Open the folder in Obsidian (File → Open Vault)
4. Start with INDEX.md to explore all pages
        """
        
        return success_msg, str(zip_path)
    
    except Exception as e:
        return f"❌ Error: {str(e)}", None


def create_ui():
    """Create and configure Gradio UI"""
    
    with gr.Blocks(title="Document to Obsidian Converter", theme=gr.themes.Soft()) as app:
        
        gr.Markdown("""
# 📚 Document to Obsidian Vault Converter
        
Transform your documents into beautifully structured Obsidian vaults using AI.
        
Powered by **Claude + LangGraph**
        """)
        
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📄 Input")
                
                document_input = gr.File(
                    label="Upload Document",
                    file_types=[".md", ".txt", ".mdx"],
                    type="filepath"
                )
                
                vault_name_input = gr.Textbox(
                    label="Vault Name",
                    placeholder="my_obsidian_vault",
                    value="my_vault"
                )
                
                document_title_input = gr.Textbox(
                    label="Document Title (optional)",
                    placeholder="Leave empty to use filename"
                )
                
                api_key_input = gr.Textbox(
                    label="Anthropic API Key (optional if set in environment)",
                    placeholder="sk-ant-...",
                    type="password"
                )
                
                process_btn = gr.Button("🚀 Generate Vault", variant="primary", size="lg")
            
            with gr.Column():
                gr.Markdown("### 📊 Output")
                
                status_output = gr.Textbox(
                    label="Status",
                    lines=15,
                    interactive=False
                )
                
                download_output = gr.File(
                    label="Download Vault (ZIP)"
                )
        
        # Add examples
        gr.Markdown("### 📝 Example Documents")
        gr.Markdown("""
Try uploading a document about:
- Design patterns (software, AI, architecture)
- Technical documentation
- Research papers
- Tutorial content
- Knowledge base articles

The AI will automatically:
- ✨ Identify main concepts
- 📑 Create separate pages for each
- 🔗 Add internal links between related topics
- 🏷️ Tag and categorize content
- 📚 Generate an index page
        """)
        
        # Wire up the button
        process_btn.click(
            fn=process_document,
            inputs=[
                document_input,
                vault_name_input,
                document_title_input,
                api_key_input
            ],
            outputs=[status_output, download_output]
        )
        
        # Add tips
        with gr.Accordion("💡 Tips for Best Results", open=False):
            gr.Markdown("""
**Document Format:**
- Markdown (.md) works best
- Plain text (.txt) also supported
- Keep documents focused and well-structured

**Vault Settings:**
- Choose a descriptive vault name (no spaces recommended)
- Add a custom title to improve concept extraction
- Longer documents will create more pages

**After Download:**
1. Extract the ZIP file
2. In Obsidian: File → Open folder as vault
3. Select the extracted folder
4. Start exploring from INDEX.md

**API Key:**
- Get your key from: https://console.anthropic.com/
- Or set ANTHROPIC_API_KEY environment variable
            """)
        
        gr.Markdown("---")
        gr.Markdown("*Built with Claude 4 Sonnet + LangGraph*")
    
    return app


if __name__ == "__main__":
    app = create_ui()
    
    print("🚀 Starting Document to Obsidian Converter UI")
    print("📍 Open your browser to: http://localhost:7860")
    print()
    
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
