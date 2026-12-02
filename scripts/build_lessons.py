"""Execute the lesson notebooks and export their readable Markdown versions.

Run from the repository root: python scripts/build_lessons.py
Notebook text and teaching code are the source; do not edit the exports separately.
"""

from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_LESSONS = range(1, 31)
CHAPTERS = {"lesson": PUBLISHED_LESSONS, "prep": range(1, 4), "camera": range(1, 8),
            "geometry": range(1, 7), "estimation": range(1, 5), "calibration": range(1, 4), "sfm": range(1, 7), "render": range(1, 9), "learning": range(1, 8)}


def github_markdown(text: str) -> str:
    """Protect display math from Markdown parsing with GitHub's math fences.

    A bare ``=`` in a dollar-delimited derivation becomes a setext heading
    before GitHub reaches MathJax. Fenced math keeps the TeX intact. Notebook
    cells retain their dollar delimiters because Jupyter uses those directly.
    GitHub can show math fences inside details as literal code. There, a
    centred div isolates protected inline math with displaystyle instead.
    Ordinary inline prose and the collapsible markup stay unchanged.
    """
    result: list[str] = []
    math_lines: list[str] | None = None
    code_fence: tuple[str, int] | None = None
    details_depth = 0

    def emit_math() -> None:
        if not math_lines or not any(line.strip() for line in math_lines):
            raise ValueError("Empty display-math block")
        if result and result[-1].strip():
            result.append("")
        if details_depth:
            tex = " ".join(line.strip() for line in math_lines)
            if re.search(r"(?<!\\)(?:\\\\)*%", tex):
                raise ValueError("Display math in details cannot contain TeX comments; remove unescaped % before flattening")
            if "`" in tex:
                raise ValueError("Display math in details cannot contain backticks; use a TeX command for the symbol")
            result.extend(['<div align="center">', "", "$`\\displaystyle " + tex + "`$", "", "</div>"])
        else:
            result.extend(["```math", *math_lines, "```"])

    for line in text.splitlines():
        stripped = line.strip()
        fence = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if code_fence is not None:
            result.append(line)
            if (fence and fence[1][0] == code_fence[0]
                    and len(fence[1]) >= code_fence[1] and not fence[2].strip()):
                code_fence = None
            continue
        if not fence and re.search(r"(?<!\\)\\phantom\b", line):
            raise ValueError("GitHub does not allow the phantom macro; use a visible symbol instead")
        if not fence and re.search(r"(?<!\\)\\operatorname\b", line):
            raise ValueError("GitHub does not allow the operatorname macro; use mathrm instead")
        if not fence and math_lines is None:
            # Keep code-span widths so removing a span cannot invent adjacency.
            prose = re.sub(r"(`+).*?\1", lambda match: " " * len(match[0]), line)
            if re.search(r"\w-\$(?!\$)[^$\n]+\$", prose):
                raise ValueError("GitHub needs a word boundary before inline math; rephrase the hyphenated term")
            inline_math = list(re.finditer(r"(?<![\\$])\$(?!\$)(?:\\.|[^$\\\n])+\$(?!\$)", prose))
            for formula in inline_math:
                # GitHub Preview can leave an inline matrix as literal TeX even
                # though the same source is valid in Jupyter and KaTeX.
                if re.search(r"\\begin\{(?:[pbBvV]?matrix|smallmatrix|array)\}", formula[0]):
                    raise ValueError("Matrix environments must use display math for reliable GitHub rendering")
                if formula.end() < len(prose) and prose[formula.end()].isalpha():
                    raise ValueError("GitHub needs a word boundary after inline math; separate the following letters")
            for left, right in zip(inline_math, inline_math[1:]):
                if prose[left.end():right.start()] in ("-", "–", "—"):
                    raise ValueError("GitHub needs spaces around a dash between inline formulas; use one formula or separate prose")
        if math_lines is not None:
            if stripped.endswith("$$"):
                remainder = stripped[:-2]
                if remainder:
                    math_lines.append(remainder)
                emit_math()
                math_lines = None
            else:
                math_lines.append(line)
            continue
        if fence:
            code_fence = (fence[1][0], len(fence[1]))
            result.append(line)
        elif stripped.startswith("$$"):
            remainder = stripped[2:]
            if remainder.endswith("$$"):
                math_lines = [remainder[:-2]]
                emit_math()
                math_lines = None
            else:
                math_lines = [remainder] if remainder else []
        else:
            # Even ]_{\times} can open Markdown emphasis across two formulas.
            # GitHub's protected inline syntax keeps the bracket subscript intact.
            for formula in reversed(inline_math):
                if "]_" in formula[0]:
                    line = line[:formula.start()] + "$`" + formula[0][1:-1] + "`$" + line[formula.end():]
            result.append(line)
            # Code spans and formulas may themselves show HTML as examples.
            tags = re.sub(r"<!--.*?-->", "", prose)
            tags = re.sub(r"(?<![\\$])\$(?!\$)(?:\\.|[^$\\\n])+\$(?!\$)", "", tags)
            for tag in re.finditer(r"</?details(?:\s[^>]*)?>", tags, re.IGNORECASE):
                details_depth = max(0, details_depth + (-1 if tag[0].startswith("</") else 1))
    if math_lines is not None:
        raise ValueError("Unclosed display-math block: missing closing $$")
    return "\n".join(result) + ("\n" if text.endswith("\n") else "")


def markdown_target(language: str, number: int, chapter: str = "lesson") -> Path:
    suffix = "-en" if language == "en" else ""
    return ROOT / "lessons" / language / f"{chapter}-{number:02}{suffix}.md"


def rewrite_links(text: str, source: Path, target: Path) -> str:
    """Keep local links correct when moving from notebooks to lessons."""
    import os

    def replace(match: re.Match) -> str:
        url = match.group(2)
        if re.match(r"(?:https?://|mailto:|#)", url):
            return match.group(0)
        path_part, sep, anchor = url.partition("#")
        resolved = (source.parent / path_part).resolve()
        if resolved.suffix == ".ipynb" and resolved.parent.name in ("ru", "en"):
            chapter_match = re.fullmatch(r"(lesson|prep|camera|geometry|estimation|calibration|sfm|render|learning)-(\d+)", resolved.stem)
            if chapter_match:
                resolved = markdown_target(resolved.parent.name, int(chapter_match[2]), chapter_match[1])
        relative = Path(os.path.relpath(resolved, target.parent)).as_posix()
        return match.group(1) + relative + (sep + anchor if sep else "") + ")"

    return re.sub(r"(!?\[[^\]]*\]\()([^\s)]+)\)", replace, text)


def export_notebook(notebook, source: Path, target: Path, language: str, number: int, chapter: str = "lesson") -> None:
    notebook_link = f"../../notebooks/{language}/{chapter}-{number:02}.ipynb"
    label = "Jupyter-ноутбук" if language == "ru" else "Jupyter notebook"
    parts = [f"[{label}]({notebook_link})\n"]
    image_number = 0
    image_dir = ROOT / "assets" / f"{chapter}{number}" / language
    image_dir.mkdir(parents=True, exist_ok=True)
    for cell in notebook.cells:
        if cell.cell_type == "markdown":
            parts.append(github_markdown(rewrite_links(cell.source, source, target)))
        elif cell.cell_type == "code":
            parts.append("```python\n" + cell.source + "\n```")
            for output in cell.get("outputs", []):
                if output.output_type == "stream":
                    value = "\n".join(line.rstrip() for line in output.text.strip().splitlines())
                    if value:
                        parts.append("```text\n" + value + "\n```")
                elif output.output_type in ("display_data", "execute_result"):
                    data = output.get("data", {})
                    if "image/png" in data:
                        image_number += 1
                        name = f"figure-{image_number:02}.png"
                        (image_dir / name).write_bytes(base64.b64decode(data["image/png"]))
                        alt = f"Рисунок {image_number}" if language == "ru" else f"Figure {image_number}"
                        parts.append(f"![{alt}](../../assets/{chapter}{number}/{language}/{name})")
                    elif "text/markdown" in data:
                        parts.append(github_markdown(data["text/markdown"]))
                    elif "text/plain" in data:
                        value = data["text/plain"].strip()
                        if value and not value.startswith(("<", "VBox(", "HBox(")):
                            parts.append("```text\n" + value + "\n```")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n\n".join(parts).rstrip() + "\n", encoding="utf-8")


def build(execute: bool = True, numbers=PUBLISHED_LESSONS, languages=("ru", "en"), kernel="python3", chapter="lesson") -> None:
    for language in languages:
        for number in numbers:
            source = ROOT / "notebooks" / language / f"{chapter}-{number:02}.ipynb"
            notebook = nbformat.read(source, as_version=4)
            if execute:
                client = NotebookClient(
                    notebook, timeout=300, kernel_name=kernel, store_widget_state=True,
                    resources={"metadata": {"path": str(source.parent)}},
                )
                if kernel == "python3":
                    # A globally registered Python kernel may lack the current
                    # environment's PyTorch. Keep the default build in its caller's environment.
                    client.create_kernel_manager().kernel_spec.argv[0] = sys.executable
                notebook = client.execute()
            notebook.metadata.pop("widgets", None)
            for cell in notebook.cells:
                cell.metadata.pop("execution", None)
                if cell.cell_type == "code":
                    cell.outputs = [
                        output for output in cell.get("outputs", [])
                        if "application/vnd.jupyter.widget-view+json" not in output.get("data", {})
                    ]
            nbformat.validate(notebook)
            nbformat.write(notebook, source)
            export_notebook(notebook, source, markdown_target(language, number, chapter), language, number, chapter)
            print(f"Built {language}/{chapter}-{number:02}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-execute", action="store_true", help="Export existing notebook outputs")
    parser.add_argument("--chapter", choices=CHAPTERS, default="lesson", help="Notebook chapter")
    parser.add_argument("--lessons", type=int, nargs="+", help="Numbers within the selected chapter (default: all)")
    parser.add_argument("--kernel", default="python3", help="Jupyter kernel with course dependencies")
    parser.add_argument("--languages", nargs="+", choices=["ru", "en"],
                        default=["ru", "en"], help="Languages to build (default: both)")
    args = parser.parse_args()
    numbers = args.lessons or CHAPTERS[args.chapter]
    if any(number not in CHAPTERS[args.chapter] for number in numbers):
        parser.error("Lesson number outside the selected chapter")
    build(execute=not args.no_execute, numbers=numbers, languages=args.languages, kernel=args.kernel, chapter=args.chapter)
