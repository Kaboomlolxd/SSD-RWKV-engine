"""Generate two portable LaTeX manuscripts from a small Markdown subset."""
from __future__ import annotations
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ['main_technical_report', '01_recurrent_control_precision']
BIB = {
 'rwkv': ('B. Peng et al.', 'RWKV: Reinventing RNNs for the Transformer Era', '2305.13048', '2023'),
 'rwkv7': ('B. Peng et al.', 'RWKV-7 "Goose" with Expressive Dynamic State Evolution', '2503.14456', '2025'),
 'rwkvquant': ('Xu et al.', 'RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization', '2505.03803', '2025'),
 'quamba': ('Chiang et al.', 'Quamba: A Post-Training Quantization Recipe for Selective State Space Models', '2410.13229', '2024'),
 'quamba2': ('Chiang et al.', 'Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models', '2503.22879', '2025'),
 'aqlm': ('Egiazarian et al.', 'Extreme Compression of Large Language Models via Additive Quantization', '2401.06118', '2024'),
 'spqr': ('Dettmers et al.', 'SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression', '2306.03078', '2023'),
 'squeezellm': ('Kim et al.', 'SqueezeLLM: Dense-and-Sparse Quantization', '2306.07629', '2023'),
 'lutgemm': ('Park et al.', 'LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models', '2206.09557', '2022'),
 'flexgen': ('Sheng et al.', 'FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU', '2303.06865', '2023'),
 'paged': ('Kwon et al.', 'Efficient Memory Management for Large Language Model Serving with PagedAttention', '2309.06180', '2023'),
 'marconi': ('Pan et al.', 'Marconi: Prefix Caching for the Era of Hybrid LLMs', '2411.19379', '2024'),
 'flash': ('Alizadeh et al.', 'LLM in a flash: Efficient Large Language Model Inference with Limited Memory', '2312.11514', '2023'),
}

def esc(s):
    mp = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}', '$': r'\$', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(mp.get(c, c) for c in s)

def inline(s):
    stash = []
    def hold(v):
        stash.append(v)
        return f'ZZHOLD{len(stash)-1}ZZ'
    s = re.sub(r'\[@([a-z0-9, ]+)\]', lambda m: hold(r'\cite{' + m[1].replace(' ', '') + '}'), s)
    s = re.sub(r'\$([^$]+)\$', lambda m: hold('$' + m[1] + '$'), s)
    s = re.sub(r'`([^`]+)`', lambda m: hold(r'\ '.join(r'\path{' + part + '}' for part in m[1].split(' '))), s)
    s = re.sub(r'\[([^]]+)\]\(([^)]+)\)', lambda m: hold(r'\href{' + m[2] + '}{' + esc(m[1]) + '}'), s)
    s = re.sub(r'\*\*([^*]+)\*\*', lambda m: hold(r'\textbf{' + esc(m[1]) + '}'), s)
    s = esc(s)
    for i, v in enumerate(stash):
        s = s.replace(f'ZZHOLD{i}ZZ', v)
    return s

def convert(md):
    lines = md.splitlines(); title = lines[0][2:]; abstract = []; body = []; in_abstract = False
    for line in lines[1:]:
        if line == '## Abstract':
            in_abstract = True; continue
        if line.startswith('## ') and in_abstract:
            in_abstract = False
        (abstract if in_abstract else body).append(line)
    out = []; paragraph = []
    def flush():
        if paragraph:
            out.append(inline(' '.join(paragraph)) + '\n'); paragraph.clear()
    i = 0
    while i < len(body):
        line = body[i]
        if not line.strip(): flush()
        elif line.startswith('```'):
            flush(); raw = line == '```latex'; block = []; i += 1
            while i < len(body) and not body[i].startswith('```'):
                block.append(body[i]); i += 1
            out.append('\n'.join(block) if raw else '\\begin{Verbatim}[fontsize=\\small,breaklines=true]\n' + '\n'.join(block) + '\n\\end{Verbatim}')
        elif line == '<!-- appendices -->':
            flush(); out.append(r'\FloatBarrier\appendix')
        elif line.startswith('## '):
            flush(); out.append(r'\section{' + inline(line[3:]) + '}')
        elif line.startswith('### '):
            flush(); out.append(r'\subsection{' + inline(line[4:]) + '}')
        elif line.startswith('|'):
            flush(); rows = []
            while i < len(body) and body[i].startswith('|'):
                row = [x.strip() for x in body[i].strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', x) for x in row): rows.append(row)
                i += 1
            out.extend([r'\begin{center}\small', r'\begin{tabularx}{\linewidth}{@{}' + '>{\\raggedright\\arraybackslash}X' * len(rows[0]) + '@{}}', r'\toprule'])
            for j, row in enumerate(rows):
                out.append(' & '.join(inline(x) for x in row) + r' \\')
                if j == 0: out.append(r'\midrule')
            out.extend([r'\bottomrule', r'\end{tabularx}\end{center}']); continue
        elif line.startswith('- '):
            flush(); items = []
            while i < len(body) and body[i].startswith('- '):
                items.append(r'\item ' + inline(body[i][2:])); i += 1
            out.append('\\begin{itemize}\n' + '\n'.join(items) + '\n\\end{itemize}'); continue
        else: paragraph.append(line.strip())
        i += 1
    flush(); keys = []
    for match in re.finditer(r'\[@([a-z0-9, ]+)\]', md):
        for key in match[1].replace(' ', '').split(','):
            if key not in keys: keys.append(key)
    refs = [r'\begin{thebibliography}{99}\small\setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}']
    for key in keys:
        authors, name, arxiv, year = BIB[key]
        refs.append(r'\bibitem{' + key + '}' + esc(authors.rstrip('.')) + '. ' + esc(name) + '. ' + year + '. ' + r'\href{https://arxiv.org/abs/' + arxiv + '}{arXiv:' + arxiv + '}.')
    refs.append(r'\end{thebibliography}')
    return title, inline(' '.join(abstract).strip()), '\n\n'.join(out), '\n'.join(refs)

def document(title, abstract, body, refs):
    template = r'''\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{microtype}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,tabularx,array}
\usepackage{graphicx}
\usepackage{enumitem}
\usepackage{fvextra}
\usepackage{placeins}
\usepackage{xurl}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdfauthor={Jincheng Shen},pdftitle={TITLE},pdfsubject={Research preprint. Copyright 2026 Jincheng Shen. Manuscript licensed under CC BY 4.0.},pdfkeywords={RWKV-7, recurrent inference, quantization, CC BY 4.0}}
\setlength{\emergencystretch}{2em}
\setlength{\parskip}{3pt}
\setlength{\textfloatsep}{14pt plus 2pt minus 2pt}
\setlength{\floatsep}{12pt plus 2pt minus 2pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.75}
\setlist{nosep,leftmargin=*}
\title{TITLE}
\author{Jincheng Shen}
\date{22 October 2026}
\begin{document}
\maketitle
\begingroup
\renewcommand{\thefootnote}{}
\footnotetext{\copyright\ 2026 Jincheng Shen. This manuscript and its author-created figures are licensed under \href{https://creativecommons.org/licenses/by/4.0/}{Creative Commons Attribution 4.0 International (CC BY 4.0)}. Software and third-party materials retain their separate licenses.}
\endgroup
\begin{abstract}
ABSTRACT
\end{abstract}
BODY
\FloatBarrier
REFS
\end{document}
'''
    return template.replace('TITLE', esc(title)).replace('ABSTRACT', abstract).replace('BODY', body).replace('REFS', refs)

def main():
    for name in PAPERS:
        text = (ROOT / 'sources' / (name + '.md')).read_text(encoding='utf-8')
        (ROOT / (name + '.tex')).write_text(document(*convert(text)), encoding='utf-8')
        if name == 'main_technical_report': (ROOT / (name + '.md')).write_text(text, encoding='utf-8')
        print('Generated', name + '.tex')

if __name__ == '__main__': main()
