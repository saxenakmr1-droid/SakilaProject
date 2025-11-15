"""
Code Analyzer with LLM Integration
Analyzes codebases and extracts structured knowledge using LangChain
"""

import os
import json
import pathlib
from typing import List, Dict, Any
from dataclasses import dataclass, asdict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import tiktoken


load_dotenv()


@dataclass
class FileInfo:
    path: str
    name: str
    extension: str
    lines: int
    size: int


@dataclass
class MethodInfo:
    name: str
    signature: str
    description: str
    complexity: str
    file: str
    line_number: int


@dataclass
class ClassInfo:
    name: str
    type: str
    description: str
    methods: List[str]
    file: str
    responsibilities: List[str]


@dataclass
class ProjectAnalysis:
    project_name: str
    overview: str
    purpose: str
    technology_stack: List[str]
    architecture_pattern: str
    total_files: int
    total_lines: int
    files: List[Dict]
    classes: List[Dict]
    methods: List[Dict]
    complexity_summary: Dict[str, Any]
    key_insights: List[str]


class TokenManager:
    """Manages token counting and text chunking"""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo", max_tokens: int = 3000):
        self.model_name = model_name
        self.max_tokens = max_tokens
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except:
            self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def count_tokens(self, text: str) -> int:
        """Count actual tokens in text"""
        return len(self.encoding.encode(text))
    
    def chunk_text(self, text: str, chunk_size: int = None) -> List[str]:
        """Split text into chunks respecting token limits"""
        if chunk_size is None:
            chunk_size = self.max_tokens
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size * 4,  # Approximate character count
            chunk_overlap=200,
            length_function=self.count_tokens,
            separators=["\n\n", "\n", " ", ""]
        )
        
        return splitter.split_text(text)


class CodebaseReader:
    """Reads and processes codebase files"""
    
    def __init__(self, root_path: str, extensions: List[str] = None):
        self.root_path = pathlib.Path(root_path)
        self.extensions = extensions or ['.java', '.py', '.js', '.ts', '.jsx', '.tsx']
    
    def read_codebase(self) -> Dict[str, str]:
        """Read all code files from directory"""
        code_files = {}
        
        for ext in self.extensions:
            for file_path in self.root_path.rglob(f'*{ext}'):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        relative_path = file_path.relative_to(self.root_path)
                        code_files[str(relative_path)] = content
                except Exception as e:
                    print(f"Error reading {file_path}: {e}")
        
        return code_files
    
    def get_file_info(self, file_path: str, content: str) -> FileInfo:
        """Extract metadata from file"""
        path_obj = pathlib.Path(file_path)
        return FileInfo(
            path=file_path,
            name=path_obj.name,
            extension=path_obj.suffix,
            lines=len(content.splitlines()),
            size=len(content)
        )


class CodeParser:
    """Parses code structure without LLM"""
    
    def parse_java_file(self, file_path: str, content: str) -> Dict[str, Any]:
        """Basic parsing of Java files"""
        classes = []
        methods = []
        lines = content.split('\n')
        current_class = None
        
        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            
            # Detect class declarations
            if 'class ' in stripped and not stripped.startswith('//'):
                class_name = self._extract_class_name(stripped)
                if class_name:
                    class_type = self._determine_class_type(stripped)
                    current_class = {
                        'name': class_name,
                        'type': class_type,
                        'file': file_path,
                        'methods': [],
                        'line': i
                    }
                    classes.append(current_class)
            
            # Detect method declarations
            if self._is_method(stripped) and current_class:
                method_name = self._extract_method_name(stripped)
                if method_name:
                    complexity = self._estimate_complexity(stripped)
                    method = {
                        'name': method_name,
                        'signature': stripped,
                        'complexity': complexity,
                        'file': file_path,
                        'line': i
                    }
                    methods.append(method)
                    current_class['methods'].append(method_name)
        
        return {'classes': classes, 'methods': methods}
    
    def _extract_class_name(self, line: str) -> str:
        parts = line.split()
        for i, part in enumerate(parts):
            if part == 'class' and i + 1 < len(parts):
                name = parts[i + 1]
                return name.split('{')[0].split('<')[0].strip()
        return ""
    
    def _determine_class_type(self, line: str) -> str:
        if 'Controller' in line:
            return 'Controller'
        elif 'Service' in line:
            return 'Service'
        elif '@Entity' in line or '@Table' in line:
            return 'Entity'
        elif 'Repository' in line:
            return 'Repository'
        elif 'interface' in line:
            return 'Interface'
        return 'Class'
    
    def _is_method(self, line: str) -> bool:
        if line.startswith('//') or line.startswith('*'):
            return False
        keywords = ['public', 'private', 'protected']
        has_keyword = any(kw in line for kw in keywords)
        has_parentheses = '(' in line and ')' in line
        is_not_class = 'class ' not in line
        return has_keyword and has_parentheses and is_not_class
    
    def _extract_method_name(self, line: str) -> str:
        try:
            paren_index = line.find('(')
            if paren_index == -1:
                return ""
            before_paren = line[:paren_index].strip()
            parts = before_paren.split()
            return parts[-1] if len(parts) >= 2 else ""
        except:
            return ""
    
    def _estimate_complexity(self, line: str) -> str:
        param_count = line.count(',') + (1 if '(' in line and line.find('(') < line.find(')') - 1 else 0)
        if param_count == 0:
            return 'Low'
        elif param_count <= 3:
            return 'Medium'
        else:
            return 'High'


class LLMKnowledgeExtractor:
    """Extracts knowledge using LangChain and LLM"""
    
    def __init__(self, api_key: str = None, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY in .env file")
        
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.3,
            openai_api_key=self.api_key
        )
        self.token_manager = TokenManager(model)
    
    def extract_project_overview(self, code_summary: str) -> str:
        """Generate project overview using LLM"""
        prompt = PromptTemplate(
            input_variables=["code_summary"],
            template="""You are a senior software architect. Analyze this codebase summary and provide a concise 2-3 sentence overview of the project.

Codebase Summary:
{code_summary}

Overview:"""
        )
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"code_summary": code_summary})
        return result.strip()
    
    def extract_project_purpose(self, code_summary: str) -> str:
        """Determine project purpose using LLM"""
        prompt = PromptTemplate(
            input_variables=["code_summary"],
            template="""Based on this codebase summary, what is the main business purpose or domain of this application? Answer in one clear sentence.

Codebase Summary:
{code_summary}

Purpose:"""
        )
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"code_summary": code_summary})
        return result.strip()
    
    def extract_architecture_pattern(self, code_summary: str) -> str:
        """Identify architecture pattern using LLM"""
        prompt = PromptTemplate(
            input_variables=["code_summary"],
            template="""What software architecture pattern is this codebase using? Answer with just the pattern name (e.g., MVC, Layered Architecture, Microservices, etc.)

Codebase Summary:
{code_summary}

Architecture Pattern:"""
        )
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"code_summary": code_summary})
        return result.strip()
    
    def extract_key_insights(self, code_summary: str) -> List[str]:
        """Generate key insights using LLM"""
        prompt = PromptTemplate(
            input_variables=["code_summary"],
            template="""Analyze this codebase and provide 4-5 key technical insights. Return only the insights, one per line, without numbering.

Codebase Summary:
{code_summary}

Key Insights:"""
        )
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"code_summary": code_summary})
        insights = [line.strip('- ').strip() for line in result.strip().split('\n') if line.strip()]
        return insights[:5]
    
    def enhance_method_description(self, method_name: str, signature: str, context: str) -> str:
        """Generate method description using LLM"""
        prompt = PromptTemplate(
            input_variables=["method_name", "signature", "context"],
            template="""Describe what this method does in one concise sentence.

Method: {method_name}
Signature: {signature}
Context: {context}

Description:"""
        )
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"method_name": method_name, "signature": signature, "context": context})
        return result.strip()
    
    def enhance_class_description(self, class_name: str, class_type: str, methods: List[str]) -> Dict[str, Any]:
        """Generate class description and responsibilities using LLM"""
        methods_str = ", ".join(methods[:10])
        
        prompt = PromptTemplate(
            input_variables=["class_name", "class_type", "methods"],
            template="""Analyze this class and provide:
1. A one-sentence description of its purpose
2. Its main responsibilities (2-3 bullet points)

Class: {class_name}
Type: {class_type}
Methods: {methods}

Format your response as:
Description: [one sentence]
Responsibilities:
- [responsibility 1]
- [responsibility 2]
- [responsibility 3]"""
        )
        
        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"class_name": class_name, "class_type": class_type, "methods": methods_str})
        
        # Parse response
        lines = result.strip().split('\n')
        description = ""
        responsibilities = []
        
        for line in lines:
            if line.startswith('Description:'):
                description = line.replace('Description:', '').strip()
            elif line.strip().startswith('-'):
                responsibilities.append(line.strip('- ').strip())
        
        return {
            'description': description or f"{class_type} for {class_name}",
            'responsibilities': responsibilities
        }


class CodeAnalyzer:
    """Main analyzer orchestrating the analysis process"""
    
    def __init__(self, project_path: str, use_llm: bool = True):
        self.project_path = project_path
        self.reader = CodebaseReader(project_path)
        self.parser = CodeParser()
        self.use_llm = use_llm
        
        if use_llm:
            try:
                self.llm_extractor = LLMKnowledgeExtractor()
            except ValueError as e:
                print(f"Warning: {e}")
                print("Continuing without LLM enhancement...")
                self.use_llm = False
    
    def analyze(self, project_name: str) -> ProjectAnalysis:
        """Perform complete project analysis"""
        print(f"\nAnalyzing project: {project_name}")
        print(f"Path: {self.project_path}\n")
        
        # Step 1: Read codebase
        print("Step 1: Reading codebase...")
        code_files = self.reader.read_codebase()
        print(f"Found {len(code_files)} files")
        
        # Step 2: Parse code structure
        print("\nStep 2: Parsing code structure...")
        all_classes = []
        all_methods = []
        all_files = []
        total_lines = 0
        
        for file_path, content in code_files.items():
            file_info = self.reader.get_file_info(file_path, content)
            all_files.append(asdict(file_info))
            total_lines += file_info.lines
            
            if file_path.endswith('.java'):
                result = self.parser.parse_java_file(file_path, content)
                all_classes.extend(result['classes'])
                all_methods.extend(result['methods'])
        
        print(f"Found {len(all_classes)} classes")
        print(f"Found {len(all_methods)} methods")
        
        # Step 3: Extract knowledge with LLM
        print("\nStep 3: Extracting knowledge...")
        
        if self.use_llm:
            code_summary = self._create_code_summary(all_files, all_classes, all_methods, total_lines)
            
            print("Generating project overview with LLM...")
            overview = self.llm_extractor.extract_project_overview(code_summary)
            
            print("Determining project purpose with LLM...")
            purpose = self.llm_extractor.extract_project_purpose(code_summary)
            
            print("Identifying architecture pattern with LLM...")
            architecture = self.llm_extractor.extract_architecture_pattern(code_summary)
            
            print("Extracting key insights with LLM...")
            insights = self.llm_extractor.extract_key_insights(code_summary)
            
            # Enhance class descriptions (limit to avoid too many API calls)
            print("Enhancing class descriptions...")
            for cls in all_classes[:10]:
                enhanced = self.llm_extractor.enhance_class_description(
                    cls['name'], cls['type'], cls['methods']
                )
                cls['description'] = enhanced['description']
                cls['responsibilities'] = enhanced['responsibilities']
        else:
            overview = f"Java application with {len(all_files)} files and {total_lines} lines of code"
            purpose = "Business application for managing domain entities"
            architecture = self._identify_architecture_basic(all_classes)
            insights = self._generate_basic_insights(all_classes, all_methods)
            
            for cls in all_classes:
                cls['description'] = f"{cls['type']} for {cls['name']}"
                cls['responsibilities'] = []
        
        # Identify tech stack
        tech_stack = self._identify_tech_stack(all_classes)
        
        # Calculate complexity
        complexity_summary = self._calculate_complexity(all_methods)
        
        print("\nAnalysis complete!")
        
        return ProjectAnalysis(
            project_name=project_name,
            overview=overview,
            purpose=purpose,
            technology_stack=tech_stack,
            architecture_pattern=architecture,
            total_files=len(all_files),
            total_lines=total_lines,
            files=all_files,
            classes=all_classes,
            methods=all_methods,
            complexity_summary=complexity_summary,
            key_insights=insights
        )
    
    def _create_code_summary(self, files: List[Dict], classes: List[Dict], 
                            methods: List[Dict], total_lines: int) -> str:
        """Create concise summary for LLM"""
        summary = f"""Project Statistics:
- Total Files: {len(files)}
- Total Lines: {total_lines}
- Total Classes: {len(classes)}
- Total Methods: {len(methods)}

Classes:
"""
        for cls in classes[:20]:
            summary += f"- {cls['name']} ({cls['type']}) in {cls['file']}\n"
        
        summary += "\nSample Methods:\n"
        for method in methods[:30]:
            summary += f"- {method['name']} (Complexity: {method['complexity']})\n"
        
        return summary
    
    def _identify_tech_stack(self, classes: List[Dict]) -> List[str]:
        """Identify technologies used"""
        tech_stack = set()
        
        for cls in classes:
            if 'Controller' in cls['type']:
                tech_stack.add('Spring MVC')
            if 'Service' in cls['type']:
                tech_stack.add('Spring Boot')
            if 'Repository' in cls['type']:
                tech_stack.add('Spring Data JPA')
            if 'Entity' in cls['type']:
                tech_stack.add('JPA/Hibernate')
        
        if tech_stack:
            tech_stack.update(['Java', 'Maven'])
        
        return sorted(list(tech_stack))
    
    def _identify_architecture_basic(self, classes: List[Dict]) -> str:
        """Basic architecture identification without LLM"""
        has_controller = any('Controller' in c['type'] for c in classes)
        has_service = any('Service' in c['type'] for c in classes)
        has_repository = any('Repository' in c['type'] for c in classes)
        
        if has_controller and has_service and has_repository:
            return 'Layered Architecture (MVC)'
        elif has_controller and has_service:
            return 'MVC with Service Layer'
        else:
            return 'Modular Architecture'
    
    def _generate_basic_insights(self, classes: List[Dict], methods: List[Dict]) -> List[str]:
        """Generate basic insights without LLM"""
        insights = []
        
        class_types = {}
        for cls in classes:
            class_types[cls['type']] = class_types.get(cls['type'], 0) + 1
        
        if class_types:
            insights.append(f"Project has {len(classes)} classes: " + 
                          ", ".join([f"{count} {type}" for type, count in class_types.items()]))
        
        complexity_counts = {'Low': 0, 'Medium': 0, 'High': 0}
        for method in methods:
            complexity_counts[method['complexity']] += 1
        
        if methods:
            low_med = complexity_counts['Low'] + complexity_counts['Medium']
            insights.append(f"Code quality: {low_med} of {len(methods)} methods have low-medium complexity")
        
        return insights
    
    def _calculate_complexity(self, methods: List[Dict]) -> Dict[str, Any]:
        """Calculate complexity statistics"""
        complexity_counts = {'Low': 0, 'Medium': 0, 'High': 0}
        
        for method in methods:
            complexity_counts[method['complexity']] += 1
        
        return {
            'total_methods': len(methods),
            'low_complexity': complexity_counts['Low'],
            'medium_complexity': complexity_counts['Medium'],
            'high_complexity': complexity_counts['High']
        }


def save_analysis(analysis: ProjectAnalysis, output_file: str):
    """Save analysis to JSON file"""
    data = asdict(analysis)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"\nAnalysis saved to: {output_file}")


def main():
    print("\nCode Analyzer with LLM Integration\n")
    
    # Get input
    project_path = input("Enter project path: ").strip()
    if not project_path:
        print("Error: Project path required")
        return
    
    project_name = input("Enter project name (default: MyProject): ").strip() or "MyProject"
    output_file = input("Enter output file (default: analysis.json): ").strip() or "analysis.json"
    
    use_llm_input = input("Use LLM for enhanced analysis? (y/n, default: y): ").strip().lower()
    use_llm = use_llm_input != 'n'
    
    # Run analysis
    analyzer = CodeAnalyzer(project_path, use_llm=use_llm)
    analysis = analyzer.analyze(project_name)
    
    # Save results
    save_analysis(analysis, output_file)
    
    # Display summary
    print("\nSummary:")
    print(f"Project: {analysis.project_name}")
    print(f"Architecture: {analysis.architecture_pattern}")
    print(f"Files: {analysis.total_files}")
    print(f"Lines: {analysis.total_lines}")
    print(f"Classes: {len(analysis.classes)}")
    print(f"Methods: {len(analysis.methods)}")
    
    if analysis.technology_stack:
        print(f"\nTechnology Stack:")
        for tech in analysis.technology_stack:
            print(f"  - {tech}")
    
    print(f"\nKey Insights:")
    for i, insight in enumerate(analysis.key_insights, 1):
        print(f"{i}. {insight}")
    print()


if __name__ == "__main__":
    main()
