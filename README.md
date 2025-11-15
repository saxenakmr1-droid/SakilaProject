# Code Analyzer with LLM Integration

A tool to analyze codebases and extract structured knowledge using LangChain and Large Language Models.

## Features

- Reads and processes Java codebases efficiently
- Manages token limits to work within LLM constraints
- Extracts classes, methods, and code structure
- Uses LangChain for LLM integration
- Generates enhanced descriptions and insights using GPT models
- Outputs structured JSON with comprehensive analysis

## Requirements

- Python 3.8+
- OpenAI API key

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install langchain langchain-openai langchain-text-splitters langchain-core python-dotenv tiktoken
```

2. Create a `.env` file with your OpenAI API key:
```bash
OPENAI_API_KEY=your_api_key_here
```

## Usage

Run the analyzer:
```bash
python analyzer.py
```

You'll be prompted for:
- Project path (directory to analyze)
- Project name
- Output filename
- Whether to use LLM enhancement (requires API key)

## How It Works

### 1. Code Reading
The `CodebaseReader` class scans the project directory and reads all code files (`.java`, `.py`, `.js`, `.ts`).

### 2. Token Management
The `TokenManager` class uses `tiktoken` to accurately count tokens and chunk text to stay within model limits (default: 3000 tokens per chunk).

### 3. Code Parsing
The `CodeParser` class extracts basic structure:
- Classes and their types (Controller, Service, Entity, etc.)
- Methods and their signatures
- Complexity estimates

### 4. LLM Knowledge Extraction
The `LLMKnowledgeExtractor` class uses LangChain to:
- Generate project overview and purpose
- Identify architecture patterns
- Extract key technical insights
- Enhance class and method descriptions

### 5. Structured Output
Results are saved as JSON containing:
- Project metadata and statistics
- File information
- Class details with descriptions and responsibilities
- Method signatures and complexity
- Technology stack identification
- Key insights and recommendations

## Output Structure

```json
{
  "project_name": "MyProject",
  "overview": "High-level project description",
  "purpose": "Business purpose of the application",
  "architecture_pattern": "Layered Architecture (MVC)",
  "technology_stack": ["Java", "Spring Boot", "JPA"],
  "total_files": 45,
  "total_lines": 3200,
  "files": [...],
  "classes": [
    {
      "name": "UserController",
      "type": "Controller",
      "description": "Handles HTTP requests for user operations",
      "responsibilities": [
        "Process user registration requests",
        "Handle user authentication",
        "Manage user profile updates"
      ],
      "methods": ["register", "login", "updateProfile"],
      "file": "controller/UserController.java"
    }
  ],
  "methods": [...],
  "complexity_summary": {
    "total_methods": 230,
    "low_complexity": 180,
    "medium_complexity": 45,
    "high_complexity": 5
  },
  "key_insights": [...]
}
```

## Best Practices Implemented

1. **Token Management**: Uses tiktoken for accurate token counting and RecursiveCharacterTextSplitter for intelligent chunking

2. **Efficient Processing**: Parses code structure locally first, then uses LLM only for high-level insights to minimize API calls

3. **Error Handling**: Gracefully falls back to basic analysis if LLM is unavailable

4. **Structured Prompts**: Uses LangChain PromptTemplate for consistent, well-formatted LLM queries

5. **Rate Limiting**: Limits LLM calls (e.g., enhances only first 10 classes) to control costs

## Limitations

- Currently optimized for Java codebases (Spring Boot projects)
- LLM enhancement requires OpenAI API key and incurs costs
- Very large codebases may require multiple LLM calls
- Method body analysis is not included (only signatures)

## Architecture

```
analyzer.py
├── CodebaseReader      # File I/O and code reading
├── TokenManager        # Token counting and text chunking
├── CodeParser          # Static code structure parsing
├── LLMKnowledgeExtractor  # LangChain-based LLM integration
└── CodeAnalyzer        # Main orchestrator
```

## Example

```bash
$ python analyzer.py

Code Analyzer with LLM Integration

Enter project path: C:\projects\my-app\src
Enter project name: MyApp
Enter output file: analysis.json
Use LLM for enhanced analysis? (y/n, default: y): y

Analyzing project: MyApp
Path: C:\projects\my-app\src

Step 1: Reading codebase...
Found 45 files

Step 2: Parsing code structure...
Found 38 classes
Found 215 methods

Step 3: Extracting knowledge...
Generating project overview with LLM...
Determining project purpose with LLM...
Identifying architecture pattern with LLM...
Extracting key insights with LLM...
Enhancing class descriptions...

Analysis complete!

Analysis saved to: analysis.json
```

## Technologies Used

- **LangChain**: Framework for LLM application development
- **OpenAI GPT**: For natural language understanding and generation
- **tiktoken**: Accurate token counting for OpenAI models
- **python-dotenv**: Environment variable management
