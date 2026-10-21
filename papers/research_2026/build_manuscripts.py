"""Convert the bundled Markdown manuscripts into clean, single-column LaTeX papers."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "sources"
SOURCE.mkdir(exist_ok=True)

PAPERS = [
    ("main_technical_report", ROOT / "main_technical_report.md"),
    ("01_recurrent_control_precision", SOURCE / "01_recurrent_control_precision.md"),
    ("02_fixed_budget_lut_metadata", SOURCE / "02_fixed_budget_lut_metadata.md"),
    ("03_packed_execution_reuse", SOURCE / "03_packed_execution_reuse.md"),
    ("04_shared_layer_sessions", SOURCE / "04_shared_layer_sessions.md"),
    ("05_exact_state_continuation", SOURCE / "05_exact_state_continuation.md"),
    ("06_lifetime_aware_promotion", SOURCE / "06_lifetime_aware_promotion.md"),
]


def tex_escape(text: str) -> str:
    mapping = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "$": r"\$", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(mapping.get(char, char) for char in text)


def inline(text: str) -> str:
    # Protect a few Markdown constructs before escaping plain text.
    stash: list[str] = []

    def hold(value: str) -> str:
        stash.append(value)
        return f"@@HOLD{len(stash)-1}@@"

    text = re.sub(r"!\[([^]]*)\]\(([^)]+)\)", lambda m: hold(rf"\href{{{m.group(2)}}}{{{tex_escape(m.group(1))}}}"), text)
    text = re.sub(r"\[([^]]+)\]\(([^)]+)\)", lambda m: hold(rf"\href{{{m.group(2)}}}{{{tex_escape(m.group(1))}}}"), text)
    text = re.sub(r"<((?:https?://)[^>]+)>", lambda m: hold(rf"\url{{{m.group(1)}}}"), text)
    text = re.sub(r"https?://[^\s<>()]+", lambda m: hold(rf"\url{{{m.group(0).rstrip('.,;')}}}"), text)
    text = re.sub(r"(?<![\w/])(?:round[123]/)?evidence/[A-Za-z0-9._/-]+",
                  lambda m: hold(rf"\path{{{m.group(0).rstrip('.')}}}"), text)

    def code(m: re.Match[str]) -> str:
        value = m.group(1)
        if re.fullmatch(r"[0-9a-f]{40}", value):
            parts = [tex_escape(value[i:i + 8]) for i in range(0, len(value), 8)]
            return hold(r"\texttt{" + r"\allowbreak{}".join(parts) + "}")
        return hold(rf"\texttt{{{tex_escape(value)}}}")

    text = re.sub(r"`([^`]+)`", code, text)
    text = re.sub(r"\*\*([^*]+)\*\*", lambda m: hold(rf"\textbf{{{tex_escape(m.group(1))}}}"), text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", lambda m: hold(rf"\emph{{{tex_escape(m.group(1))}}}"), text)
    out = tex_escape(text)
    for i, value in enumerate(stash):
        out = out.replace(tex_escape(f"@@HOLD{i}@@"), value)
    return out


def split_table(line: str) -> list[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [part.strip() for part in line.split("|")]


def is_separator(line: str) -> bool:
    cells = split_table(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def table_tex(headers: list[str], rows: list[list[str]]) -> str:
    cols = len(headers)
    spec = "X" * cols
    out = [r"\begin{table}[htbp]", r"\centering", r"\small", rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}{spec}@{{}}}}", r"\toprule"]
    out.append(" & ".join(inline(x) for x in headers) + r" \\")
    out.append(r"\midrule")
    for row in rows:
        row = (row + [""] * cols)[:cols]
        out.append(" & ".join(inline(x) for x in row) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""])
    return "\n".join(out)


def parse_markdown(md: str) -> tuple[str, str, str]:
    lines = md.replace("\r\n", "\n").split("\n")
    title = "Untitled manuscript"
    body: list[str] = []
    abstract: list[str] = []
    in_abstract = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("# "):
            title = line[2:].strip()
            i += 1
            continue
        if line.strip().lower().startswith("working draft") or line.strip().startswith("Jincheng Shen · Project report"):
            i += 1
            continue
        if re.match(r"^## Abstract\s*$", line, re.I):
            in_abstract = True
            i += 1
            continue
        if in_abstract and line.startswith("## "):
            in_abstract = False
        if in_abstract:
            if line.strip():
                abstract.append(line.strip())
            i += 1
            continue
        body.append(line)
        i += 1

    # The technical report uses a bold keyword line rather than a separate abstract section.
    if not abstract:
        for idx, line in enumerate(body):
            if line.strip().startswith("**Keywords:**"):
                abstract = [x.strip() for x in body[max(0, idx - 1):idx] if x.strip()]
                break

    out: list[str] = []
    i = 0
    paragraph: list[str] = []
    in_code = False
    code_lines: list[str] = []
    in_references = False

    def flush_paragraph() -> None:
        if paragraph:
            out.append("\n\\noindent " + inline(" ".join(x.strip() for x in paragraph)))
            paragraph.clear()

    while i < len(body):
        line = body[i]
        if line.startswith("```"):
            flush_paragraph()
            if not in_code:
                in_code = True
                code_lines = []
            else:
                out.extend([r"\begin{verbatim}", "\n".join(code_lines), r"\end{verbatim}", ""])
                in_code = False
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue
        if not line.strip():
            flush_paragraph()
            i += 1
            continue
        m = re.match(r"^(#{2,4})\s+(.+)$", line)
        if m:
            flush_paragraph()
            if in_references:
                out.append(r"\endgroup")
                in_references = False
            level = len(m.group(1))
            heading_text = re.sub(r"^\d+(?:\.\d+)*(?:\.|\s+|$)\s*", "", m.group(2).strip())
            name = inline(heading_text)
            command = r"\section" if level == 2 else r"\subsection" if level == 3 else r"\subsubsection"
            # Markdown references are more readable as a compact unnumbered section.
            if heading_text.lower() in {"references", "local evidence"}:
                command = r"\section*"
            out.append(f"{command}{{{name}}}")
            if heading_text.lower() == "references":
                out.append(r"\begingroup\footnotesize")
                in_references = True
            i += 1
            continue
        if line.lstrip().startswith("|") and i + 1 < len(body) and is_separator(body[i + 1]):
            flush_paragraph()
            headers = split_table(line)
            i += 2
            rows: list[list[str]] = []
            while i < len(body) and body[i].lstrip().startswith("|") and body[i].strip():
                rows.append(split_table(body[i]))
                i += 1
            out.append(table_tex(headers, rows))
            continue
        if line.startswith("> "):
            flush_paragraph()
            out.append(r"\begin{quote}" + inline(line[2:]) + r"\end{quote}")
            i += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            flush_paragraph()
            items = []
            while i < len(body) and re.match(r"^\d+\.\s+", body[i]):
                items.append(re.sub(r"^\d+\.\s+", "", body[i]))
                i += 1
            out.append(r"\begin{enumerate}[leftmargin=*]" + "\n" + "\n".join(r"\item " + inline(x) for x in items) + "\n" + r"\end{enumerate}")
            continue
        if re.match(r"^[-*]\s+", line):
            flush_paragraph()
            items = []
            while i < len(body) and re.match(r"^[-*]\s+", body[i]):
                items.append(re.sub(r"^[-*]\s+", "", body[i]))
                i += 1
            out.append(r"\begin{itemize}[leftmargin=*]" + "\n" + "\n".join(r"\item " + inline(x) for x in items) + "\n" + r"\end{itemize}")
            continue
        paragraph.append(line)
        i += 1
    flush_paragraph()
    if in_references:
        out.append(r"\endgroup")
    if in_code:
        out.extend([r"\begin{verbatim}", "\n".join(code_lines), r"\end{verbatim}"])
    return title, " ".join(abstract), "\n".join(out)


def document(title: str, abstract: str, body: str) -> str:
    template = r"""\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage{fontspec}
\setmainfont{Georgia}
\setsansfont{Arial}
\usepackage{microtype}
\usepackage{booktabs,tabularx,array,longtable}
\usepackage{enumitem}
\usepackage[dvipsnames]{xcolor}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=MidnightBlue,urlcolor=MidnightBlue,citecolor=MidnightBlue,pdftitle={@@TITLE_META@@},pdfauthor={Jincheng Shen}}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{parskip}
\setlength{\parskip}{5pt}
\setlength{\emergencystretch}{3em}
\titleformat{\section}{\large\sffamily\bfseries\color{MidnightBlue}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\sffamily\bfseries\color{MidnightBlue}}{\thesubsection}{0.6em}{}
\titleformat{\subsubsection}{\normalsize\sffamily\itshape}{\thesubsubsection}{0.6em}{}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\sffamily\color{gray} SSD-RWKV research manuscripts}
\fancyhead[R]{\small\sffamily\color{gray} Jincheng Shen}
\fancyfoot[C]{\small\sffamily\thepage}
\setlength{\headheight}{14pt}
\begin{document}
\begin{center}
{\Huge\sffamily\bfseries\color{MidnightBlue} @@TITLE@@}\\[0.55em]
{\large\sffamily Jincheng Shen}\\
{\small\sffamily SSD-RWKV Engine project · October 2026}
\end{center}
\vspace{0.5em}
\begin{abstract}
@@ABSTRACT@@
\end{abstract}
\vspace{0.5em}
@@BODY@@
\end{document}
"""
    return (template.replace("@@TITLE_META@@", tex_escape(title))
            .replace("@@TITLE@@", inline(title))
            .replace("@@ABSTRACT@@", inline(abstract))
            .replace("@@BODY@@", body))


def main() -> None:
    for slug, source in PAPERS:
        if not source.exists():
            raise FileNotFoundError(source)
        raw = source.read_text(encoding="utf-8")
        title, abstract, body = parse_markdown(raw)
        tex = document(title, abstract, body)
        (ROOT / f"{slug}.tex").write_text(tex, encoding="utf-8")
        target_md = SOURCE / f"{slug}.md"
        if source.resolve() != target_md.resolve():
            shutil.copy2(source, target_md)
        print(f"wrote {slug}.tex")


if __name__ == "__main__":
    main()
