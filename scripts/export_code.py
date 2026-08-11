import os
from pathlib import Path

def generate_export():
    root = Path(r"c:\Users\prudh\OneDrive\Apps\induintel")
    out_file = Path(r"C:\Users\prudh\.gemini\antigravity-ide\brain\97f5d3f6-08dd-4ae3-9692-1ee946819613\complete_source_code.md")
    
    files_to_include = []
    
    # Recursively find all python files in app and frontend
    for directory in ["app", "frontend", "scripts"]:
        dir_path = root / directory
        if dir_path.exists():
            for filepath in dir_path.rglob("*.py"):
                if "__pycache__" not in str(filepath):
                    files_to_include.append(filepath)
                    
    # Add important root files
    for root_file in ["Dockerfile", "docker-compose.yml", "requirements.txt", "README.md"]:
        p = root / root_file
        if p.exists():
            files_to_include.append(p)
            
    with out_file.open("w", encoding="utf-8") as out:
        out.write("# Complete Project Source Code\n\n")
        out.write("Below is the complete implementation of the InduIntel project, bundled into a single file for your review.\n\n")
        
        for f in sorted(files_to_include):
            try:
                rel_path = f.relative_to(root)
                out.write(f"## `{rel_path}`\n\n")
                
                # Determine language for markdown syntax highlighting
                lang = ""
                if f.suffix == ".py": lang = "python"
                elif f.suffix == ".yml": lang = "yaml"
                elif f.name == "Dockerfile": lang = "dockerfile"
                elif f.suffix == ".md": lang = "markdown"
                
                out.write(f"```{lang}\n")
                out.write(f.read_text(encoding="utf-8"))
                out.write("\n```\n\n")
            except Exception as e:
                out.write(f"Error reading file: {e}\n\n")
                
if __name__ == "__main__":
    generate_export()
