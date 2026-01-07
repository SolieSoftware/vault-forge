#!/usr/bin/env python3
"""
Command-line interface for Document to Obsidian Converter

Usage:
    python cli.py /path/to/document.md /path/to/vault --title "My Document"
"""

import argparse
import sys
import os
from pathlib import Path
from doc_to_obsidian import ObsidianAgentWorkflow


def main():
    parser = argparse.ArgumentParser(
        description="Convert documents to structured Obsidian vaults using AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
                Examples:
                # Basic usage
                python cli.py document.md ./my_vault
                
                # With custom title
                python cli.py document.md ./my_vault --title "Agentic Design Patterns"
                
                # Using API key from command line
                python cli.py document.md ./my_vault --api-key sk-ant-...
                
                # Show verbose output
                python cli.py document.md ./my_vault --verbose

                Environment variables:
                ANTHROPIC_API_KEY - Your Anthropic API key (required if not passed via --api-key)

                """
    )
    
    parser.add_argument(
        'document',
        type=str,
        help='Path to the document to convert (markdown, txt, etc.)'
    )
    
    parser.add_argument(
        'vault',
        type=str,
        help='Path where the Obsidian vault should be created'
    )
    
    parser.add_argument(
        '--title',
        type=str,
        default=None,
        help='Title for the document (defaults to filename)'
    )
    
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='Anthropic API key (or set ANTHROPIC_API_KEY env var)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Show verbose output'
    )
    
    args = parser.parse_args()
    
    # Validate document exists
    doc_path = Path(args.document)
    if not doc_path.exists():
        print(f"❌ Error: Document not found: {args.document}")
        sys.exit(1)
    
    if not doc_path.is_file():
        print(f"❌ Error: Not a file: {args.document}")
        sys.exit(1)
    
    # Create vault path if needed
    vault_path = Path(args.vault)
    
    # Banner
    print("╔═══════════════════════════════════════════════════════╗")
    print("║   Document to Obsidian Vault Converter               ║")
    print("║   Powered by Claude + LangGraph                       ║")
    print("╚═══════════════════════════════════════════════════════╝")
    print()
    
    try:
        # Initialize agent
        agent = ObsidianAgentWorkflow(api_key=args.api_key)
        
        # Process document
        result = agent.process(
            document_path=str(doc_path),
            vault_path=str(vault_path),
            document_title=args.title
        )
        
        # Show results
        if result['status'] == 'complete':
            print("\n🎉 SUCCESS! Your Obsidian vault is ready.\n")
            print(f"📁 Location: {vault_path.absolute()}")
            print(f"📄 Pages created: {len(result['pages'])}")
            
            # Show folder breakdown
            folders = {}
            for page in result['pages']:
                folder = page['folder']
                folders[folder] = folders.get(folder, 0) + 1
            
            print("\n📊 Breakdown by folder:")
            for folder, count in sorted(folders.items()):
                print(f"   {folder}: {count} pages")
            
            print("\n💡 Next steps:")
            print(f"   1. Open {vault_path.absolute()} in Obsidian")
            print(f"   2. Start with INDEX.md to see all pages")
            print(f"   3. Explore the [[linked]] pages\n")
            
            sys.exit(0)
        else:
            print(f"\n⚠️  Workflow ended with status: {result['status']}")
            if result.get('error'):
                print(f"❌ Error: {result['error']}")
            sys.exit(1)
    
    except ValueError as e:
        if "ANTHROPIC_API_KEY" in str(e):
            print("\n❌ Error: API key not found")
            print("\nPlease either:")
            print("  1. Set environment variable: export ANTHROPIC_API_KEY='your-key'")
            print("  2. Pass via command line: --api-key 'your-key'\n")
            sys.exit(1)
        else:
            print(f"\n❌ Error: {e}\n")
            sys.exit(1)
    
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}\n")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
