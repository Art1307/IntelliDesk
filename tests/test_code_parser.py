"""Unit tests for CodeParser and multi-language code intelligence."""

from pathlib import Path
from src.data.code_parser import CodeParser


def test_code_parser_python(tmp_path: Path):
    code = (
        '"""Test module docstring."""\n\n'
        'class Calculator:\n'
        '    """Performs calculations."""\n'
        '    def add(self, a, b):\n'
        '        return a + b\n\n'
        'def multiply(x, y):\n'
        '    """Multiplies two numbers."""\n'
        '    return x * y\n'
    )
    py_file = tmp_path / "calc.py"
    py_file.write_text(code, encoding="utf-8")

    symbols, summary = CodeParser.parse_python(code, "calc.py")
    assert any(s.name == "Calculator" and s.kind == "class" for s in symbols)
    assert any(s.name == "multiply" and s.kind == "function" for s in symbols)
    assert "Calculator" in summary

    chunks = CodeParser.chunk_source_file(py_file, max_chunk_lines=20)
    assert len(chunks) >= 1
    assert chunks[0].language == "python"
    assert chunks[0].start_line == 1


def test_code_parser_generic_languages(tmp_path: Path):
    java_code = (
        'public class DocumentProcessor {\n'
        '    public void process() {\n'
        '        System.out.println("Processing");\n'
        '    }\n'
        '}\n'
    )
    java_file = tmp_path / "Processor.java"
    java_file.write_text(java_code, encoding="utf-8")

    chunks = CodeParser.chunk_source_file(java_file)
    assert len(chunks) >= 1
    assert chunks[0].language == "java"
    assert "DocumentProcessor" in chunks[0].summary
