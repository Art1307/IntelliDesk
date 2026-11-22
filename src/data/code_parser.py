"""Multi-language source code parser and structural chunker for IntelliDesk.

Supports:
- Python (.py) via AST and regex fallback
- Java (.java), C++ (.cpp, .hpp, .cc, .h), C (.c, .h), JavaScript (.js), TypeScript (.ts)
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CodeSymbol:
    """A recognized function, class, or method declaration in source code."""
    name: str
    kind: str  # 'function', 'class', 'method'
    start_line: int
    end_line: int
    docstring: str = ""
    signature: str = ""


@dataclass
class CodeChunk:
    """A structurally bounded code segment with metadata."""
    code: str
    source_file: str
    language: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_kind: str | None = None
    summary: str = ""


class CodeParser:
    """Extracts structural metadata and bounded chunks from source files."""

    SUPPORTED_EXTENSIONS = {
        ".py": "python",
        ".java": "java",
        ".cpp": "cpp",
        ".hpp": "cpp",
        ".cc": "cpp",
        ".c": "c",
        ".h": "c",
        ".js": "javascript",
        ".ts": "typescript",
    }

    @classmethod
    def is_supported(cls, filepath: str | Path) -> bool:
        return Path(filepath).suffix.lower() in cls.SUPPORTED_EXTENSIONS

    @classmethod
    def get_language(cls, filepath: str | Path) -> str:
        return cls.SUPPORTED_EXTENSIONS.get(Path(filepath).suffix.lower(), "text")

    @classmethod
    def parse_python(cls, source: str, filename: str) -> tuple[list[CodeSymbol], str]:
        """Parse Python source using AST to extract symbols and module summary."""
        symbols: list[CodeSymbol] = []
        try:
            tree = ast.parse(source, filename=filename)
        except SyntaxError:
            # Fallback to regex on syntax error
            return cls._parse_generic_symbols(source, "python"), f"Python file {filename}"

        module_doc = ast.get_docstring(tree) or ""

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                cls_doc = ast.get_docstring(node) or ""
                end_lineno = getattr(node, "end_lineno", node.lineno)
                symbols.append(
                    CodeSymbol(
                        name=node.name,
                        kind="class",
                        start_line=node.lineno,
                        end_line=end_lineno,
                        docstring=cls_doc,
                        signature=f"class {node.name}",
                    )
                )
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fn_doc = ast.get_docstring(child) or ""
                        child_end = getattr(child, "end_lineno", child.lineno)
                        args = [a.arg for a in child.args.args if a.arg != "self"]
                        symbols.append(
                            CodeSymbol(
                                name=f"{node.name}.{child.name}",
                                kind="method",
                                start_line=child.lineno,
                                end_line=child_end,
                                docstring=fn_doc,
                                signature=f"def {child.name}({', '.join(args)})",
                            )
                        )
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_doc = ast.get_docstring(node) or ""
                end_lineno = getattr(node, "end_lineno", node.lineno)
                args = [a.arg for a in node.args.args]
                symbols.append(
                    CodeSymbol(
                        name=node.name,
                        kind="function",
                        start_line=node.lineno,
                        end_line=end_lineno,
                        docstring=fn_doc,
                        signature=f"def {node.name}({', '.join(args)})",
                    )
                )

        class_names = [s.name for s in symbols if s.kind == "class"]
        fn_names = [s.name for s in symbols if s.kind == "function"]
        summary = (
            f"Python file {filename}. "
            + (f"Description: {module_doc}. " if module_doc else "")
            + (f"Classes: {', '.join(class_names)}. " if class_names else "")
            + (f"Functions: {', '.join(fn_names)}." if fn_names else "")
        )
        return symbols, summary.strip()

    @classmethod
    def _parse_generic_symbols(cls, source: str, language: str) -> list[CodeSymbol]:
        """Regex-based symbol extractor for Java, C/C++, JS, TS, and invalid Python."""
        symbols: list[CodeSymbol] = []
        lines = source.splitlines()

        # Class regex: class Name
        class_pattern = re.compile(r"^\s*(?:public\s+|export\s+|abstract\s+)*class\s+([A-Za-z0-9_]+)")
        # Function regex: function name(...) or type name(...) or def name(...)
        fn_patterns = [
            re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+|async\s+|function\s+)*([A-Za-z0-9_]+)\s*\([^\)]*\)\s*[{:]"),
            re.compile(r"^\s*(?:const|let|var)\s+([A-Za-z0-9_]+)\s*=\s*(?:async\s*)?\([^\)]*\)\s*=>"),
            re.compile(r"^\s*(?:int|void|char|double|float|bool|auto|string)\s+([A-Za-z0-9_]+)\s*\("),
            re.compile(r"^\s*def\s+([A-Za-z0-9_]+)\s*\("),
        ]

        for i, line in enumerate(lines, start=1):
            m_cls = class_pattern.search(line)
            if m_cls:
                symbols.append(
                    CodeSymbol(
                        name=m_cls.group(1),
                        kind="class",
                        start_line=i,
                        end_line=min(i + 30, len(lines)),
                        signature=line.strip()[:80],
                    )
                )
                continue

            for pat in fn_patterns:
                m_fn = pat.search(line)
                if m_fn:
                    symbols.append(
                        CodeSymbol(
                            name=m_fn.group(1),
                            kind="function",
                            start_line=i,
                            end_line=min(i + 20, len(lines)),
                            signature=line.strip()[:80],
                        )
                    )
                    break

        return symbols

    @classmethod
    def chunk_source_file(
        cls,
        filepath: str | Path,
        max_chunk_lines: int = 50,
        overlap_lines: int = 10,
    ) -> list[CodeChunk]:
        """Split a source file into structural code chunks with symbol metadata."""
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Source file not found: {filepath}")

        source = path.read_text(encoding="utf-8", errors="replace")
        lang = cls.get_language(path)
        lines = source.splitlines()
        total_lines = len(lines)

        if total_lines == 0:
            return []

        if lang == "python":
            symbols, file_summary = cls.parse_python(source, path.name)
        else:
            symbols = cls._parse_generic_symbols(source, lang)
            names = [s.name for s in symbols]
            file_summary = f"{lang.capitalize()} file {path.name} with symbols: {', '.join(names[:10])}."

        chunks: list[CodeChunk] = []

        # If file is short, return as a single chunk
        if total_lines <= max_chunk_lines:
            chunks.append(
                CodeChunk(
                    code=source,
                    source_file=str(path.resolve()),
                    language=lang,
                    start_line=1,
                    end_line=total_lines,
                    summary=file_summary,
                )
            )
            return chunks

        # Map lines to nearest symbol
        symbol_map: dict[int, CodeSymbol] = {}
        for s in symbols:
            for l in range(s.start_line, min(s.end_line + 1, total_lines + 1)):
                symbol_map[l] = s

        start = 0
        while start < total_lines:
            end = min(start + max_chunk_lines, total_lines)
            chunk_lines = lines[start:end]
            chunk_code = "\n".join(chunk_lines)

            # Find representative symbol for this chunk
            primary_symbol = None
            for l in range(start + 1, end + 1):
                if l in symbol_map:
                    primary_symbol = symbol_map[l]
                    break

            sym_name = primary_symbol.name if primary_symbol else None
            sym_kind = primary_symbol.kind if primary_symbol else None
            summary = (
                f"{lang.capitalize()} code in {path.name} (lines {start+1}-{end})"
                + (f" for {sym_kind} {sym_name}" if sym_name else "")
            )

            chunks.append(
                CodeChunk(
                    code=chunk_code,
                    source_file=str(path.resolve()),
                    language=lang,
                    start_line=start + 1,
                    end_line=end,
                    symbol_name=sym_name,
                    symbol_kind=sym_kind,
                    summary=summary,
                )
            )

            if end >= total_lines:
                break
            start += max_chunk_lines - overlap_lines

        return chunks
