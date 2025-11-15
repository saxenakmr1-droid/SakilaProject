# Code Analyzer - Technical Documentation

## Overview

This project implements a code analysis tool that leverages Large Language Models (LLMs) through LangChain to extract structured knowledge from codebases. The tool reads source code, processes it within token limits, and generates comprehensive insights in a structured JSON format.

## Approach and Methodology

### 1. Architecture Design

The solution follows a modular architecture with clear separation of concerns:

- **CodebaseReader**: Handles file I/O operations
- **TokenManager**: Manages token counting and text chunking
- **CodeParser**: Performs static code analysis
- **LLMKnowledgeExtractor**: Orchestrates LLM interactions via LangChain
- **CodeAnalyzer**: Main coordinator that ties everything together

### 2. Code Reading and Processing

#### File Discovery
The system recursively scans the target directory for code files based on configurable extensions (`.java`, `.py`, `.js`, `.ts`, etc.).

#### Static Analysis
Before involving the LLM, the tool performs static analysis to extract:
- Class declarations and types
- Method signatures
- Basic complexity metrics
- File metadata (lines, size, etc.)

This approach minimizes LLM API calls and costs while providing a solid structural foundation.

### 3. Token Management Strategy

#### Challenge
LLMs have token limits (e.g., GPT-3.5-turbo: ~4096 tokens). Large codebases can easily exceed these limits.

#### Solution
```python
TokenManager class:
- Uses tiktoken for accurate token counting
- Implements RecursiveCharacterTextSplitter from LangChain
- Chunks text intelligently at natural boundaries (functions, classes)
- Default chunk size: 3000 tokens (leaving room for prompts and responses)
```

#### Best Practices Applied
1. **Summarization First**: Create concise summaries of code structure before LLM processing
2. **Selective Enhancement**: Only enhance critical elements (e.g., first 10 classes) to control costs
3. **Chunking Strategy**: Split at semantic boundaries (class/method level) rather than arbitrary character counts

### 4. LLM Integration with LangChain

#### Why LangChain?
- Provides abstractions for LLM interactions
- Built-in prompt management with PromptTemplate
- Easy model switching and configuration
- Chain composition for complex workflows

#### Implementation Details

**LLMChain Usage**:
```python
prompt = PromptTemplate(
    input_variables=["code_summary"],
    template="Analyze this code: {code_summary}"
)
chain = LLMChain(llm=self.llm, prompt=prompt)
result = chain.run(code_summary=summary)
```

**Model Configuration**:
- Default: GPT-3.5-turbo (cost-effective, good performance)
- Temperature: 0.3 (balanced between creativity and consistency)
- Can be easily switched to GPT-4 for better results

#### Prompt Engineering

Each extraction task uses carefully crafted prompts:

1. **Project Overview**: Asks for 2-3 sentence summary
2. **Purpose Extraction**: Focuses on business domain
3. **Architecture Identification**: Requests specific pattern names
4. **Insights Generation**: Requests 4-5 technical observations
5. **Class Enhancement**: Structured format for description + responsibilities

### 5. Knowledge Extraction Process

#### Multi-Stage Pipeline

**Stage 1: Structural Extraction (No LLM)**
- Parse all files
- Extract classes, methods, signatures
- Calculate basic metrics
- Identify technology patterns (Spring, JPA, etc.)

**Stage 2: Summary Creation**
- Aggregate findings into concise summary
- Stay within token limits
- Include most relevant information

**Stage 3: LLM Enhancement**
- Generate high-level overview
- Determine business purpose
- Identify architecture patterns
- Extract key insights
- Enhance class descriptions

**Stage 4: Output Structuring**
- Combine static and LLM-generated data
- Format as structured JSON
- Ensure consistency and completeness

### 6. Output Structure

The JSON output follows a well-defined schema:

```
ProjectAnalysis
├── Metadata (name, overview, purpose)
├── Architecture (pattern, tech stack)
├── Statistics (files, lines, complexity)
├── Files[] (path, name, extension, lines, size)
├── Classes[] (name, type, description, methods, responsibilities)
├── Methods[] (name, signature, complexity, location)
└── Insights[] (key technical observations)
```

## Best Practices Implemented

### 1. Efficient Token Usage
- Static analysis first, LLM second
- Summarize before sending to LLM
- Limit enhancement to critical elements
- Use appropriate chunk sizes

### 2. Error Handling
- Graceful fallback if API key missing
- Continue analysis if LLM fails
- Handle file reading errors
- Validate input paths

### 3. Cost Optimization
- Minimize API calls
- Use cheaper models where appropriate
- Cache results where possible
- Selective enhancement strategy

### 4. Code Quality
- Type hints throughout
- Dataclasses for structured data
- Clear separation of concerns
- Comprehensive docstrings

### 5. Extensibility
- Easy to add new file types
- Pluggable LLM providers
- Configurable analysis depth
- Modular architecture

## Assumptions and Limitations

### Assumptions

1. **Primary Language**: Optimized for Java (Spring Boot) projects but extensible to other languages
2. **File Encoding**: Assumes UTF-8 encoding for all source files
3. **API Access**: Requires OpenAI API key for enhanced analysis
4. **Project Structure**: Assumes standard project layouts (src/main/java, etc.)

### Limitations

1. **Language Support**: Full parsing currently only for Java; other languages get basic analysis
2. **Method Bodies**: Only analyzes signatures, not implementation details
3. **API Costs**: LLM enhancement incurs OpenAI API costs
4. **Token Limits**: Very large files may need additional chunking
5. **Accuracy**: LLM insights depend on model quality and may vary
6. **Performance**: Large codebases take time due to file I/O and API calls

### Known Edge Cases

1. **Obfuscated Code**: May not parse correctly
2. **Non-Standard Syntax**: Custom annotations or macros may be missed
3. **Generated Code**: May produce less meaningful insights
4. **Mixed Languages**: Multi-language projects analyzed separately

## Future Enhancements

1. **Support More Languages**: Add parsers for Python, JavaScript, TypeScript, Go
2. **Deeper Analysis**: Analyze method bodies, control flow, dependencies
3. **Caching Layer**: Cache LLM responses to avoid redundant API calls
4. **Incremental Analysis**: Only analyze changed files
5. **Visualization**: Generate diagrams (class diagrams, call graphs)
6. **Custom Models**: Support local LLMs (Llama, Mistral) via LangChain
7. **Batch Processing**: Analyze multiple projects in one run
8. **Quality Metrics**: Add code quality scores, test coverage analysis

## Usage Recommendations

### For Small Projects (<50 files)
- Use full LLM enhancement
- Enhance all classes and methods
- Run complete analysis

### For Medium Projects (50-200 files)
- Use selective enhancement (default)
- Enhance top 10-20 classes
- Focus on critical components

### For Large Projects (>200 files)
- Use basic analysis first
- Run LLM enhancement on specific modules
- Consider breaking into sub-projects

### Cost Considerations

Approximate costs (GPT-3.5-turbo):
- Small project: $0.01 - $0.05
- Medium project: $0.05 - $0.20
- Large project: $0.20 - $1.00

Use `use_llm=False` for free basic analysis.

## Testing Approach

### Manual Testing
1. Test with sample Java project
2. Verify JSON output structure
3. Check LLM insights quality
4. Validate token management

### Recommended Test Cases
1. Empty project
2. Single file project
3. Large project (>1000 files)
4. Project with parsing errors
5. Mixed language project

## Troubleshooting

### "OpenAI API key required"
- Create `.env` file with `OPENAI_API_KEY=your_key`
- Or set environment variable

### "Token limit exceeded"
- Reduce chunk size in TokenManager
- Use selective enhancement
- Split large files

### "No files found"
- Check project path
- Verify file extensions
- Check permissions

### Poor LLM Results
- Try GPT-4 instead of GPT-3.5
- Adjust temperature parameter
- Improve prompt templates

## Conclusion

This code analyzer demonstrates a practical approach to combining static analysis with LLM-powered insights. By carefully managing tokens, using LangChain for abstraction, and structuring output properly, it provides valuable knowledge extraction from codebases while remaining cost-effective and maintainable.

