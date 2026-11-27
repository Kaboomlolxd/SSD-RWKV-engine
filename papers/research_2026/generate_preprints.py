"""Generate the combined paper, or an explicitly selected earlier working note."""
from __future__ import annotations
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAPERS = ['main_technical_report', '01_recurrent_control_precision']
BIB = {
 'hawq2': ('Z. Dong et al.', 'HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks', '1911.03852', '2020'),
 'blimp': ('Warstadt et al.', 'BLiMP: The Benchmark of Linguistic Minimal Pairs for English', '1912.00582', '2020'),
 'rwkv': ('B. Peng et al.', 'RWKV: Reinventing RNNs for the Transformer Era', '2305.13048', '2023'),
 'rwkv7': ('B. Peng et al.', 'RWKV-7 "Goose" with Expressive Dynamic State Evolution', '2503.14456', '2025'),
 'mamba': ('Gu and Dao', 'Mamba: Linear-Time Sequence Modeling with Selective State Spaces', '2312.00752', '2023'),
 'flashattention': ('Dao et al.', 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness', '2205.14135', '2022'),
 'rwkvquant': ('Xu et al.', 'RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization', '2505.03803', '2025'),
 'recurrentquant': ('Xu et al.', 'Low-bit Quantization of Recurrent Neural Network Language Models Using Alternating Direction Methods of Multipliers', '2111.14836', '2021'),
 'gptq': ('Frantar et al.', 'GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers', '2210.17323', '2022'),
 'awq': ('Lin et al.', 'AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration', '2306.00978', '2023'),
 'smoothquant': ('Xiao et al.', 'SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models', '2211.10438', '2022'),
 'mambaquant': ('Xu et al.', 'MambaQuant: Quantizing the Mamba Family with Variance Aligned Rotation Methods', '2501.13484', '2025'),
 'quamba': ('Chiang et al.', 'Quamba: A Post-Training Quantization Recipe for Selective State Space Models', '2410.13229', '2024'),
 'quamba2': ('Chiang et al.', 'Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models', '2503.22879', '2025'),
 'quip': ('Tseng et al.', 'QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks', '2402.04396', '2024'),
 'aqlm': ('Egiazarian et al.', 'Extreme Compression of Large Language Models via Additive Quantization', '2401.06118', '2024'),
 'spqr': ('Dettmers et al.', 'SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression', '2306.03078', '2023'),
 'squeezellm': ('Kim et al.', 'SqueezeLLM: Dense-and-Sparse Quantization', '2306.07629', '2023'),
 'lutgemm': ('Park et al.', 'LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models', '2206.09557', '2022'),
 'flexgen': ('Sheng et al.', 'FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU', '2303.06865', '2023'),
 'paged': ('Kwon et al.', 'Efficient Memory Management for Large Language Model Serving with PagedAttention', '2309.06180', '2023'),
 'marconi': ('Pan et al.', 'Marconi: Prefix Caching for the Era of Hybrid LLMs', '2411.19379', '2024'),
 'flash': ('Alizadeh et al.', 'LLM in a flash: Efficient Large Language Model Inference with Limited Memory', '2312.11514', '2023'),
 'instinfer': ('Pan et al.', 'InstInfer: In-Storage Attention Offloading for Cost-Effective Long-Context LLM Inference', '2409.04992', '2024'),
 'specdecode': ('Leviathan et al.', 'Fast Inference from Transformers via Speculative Decoding', '2211.17192', '2023'),
 'medusa': ('Cai et al.', 'Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads', '2401.10774', '2024'),
 'eagle': ('Li et al.', 'EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty', '2401.15077', '2024'),
 'engram': ('Cheng et al.', 'Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models', '2601.07372', '2026'),
 'engramnine': ('Lin', 'A Collision-Free Hot-Tier Extension for Engram-Style Conditional Memory: A Controlled Study of Training Dynamics', '2601.16531', '2026'),
 'specsampling': ('Chen et al.', 'Accelerating Large Language Model Decoding with Speculative Sampling', '2302.01318', '2023'),
 'entrollm': ('Sanyal et al.', 'EntroLLM: Entropy Encoded Weight Compression for Efficient Large Language Model Inference on Edge Devices', '2505.02380', '2025'),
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
    s = re.sub(r'(?:Table|Figure|Section|Appendix)~\\ref\{[a-zA-Z0-9:._-]+\}', lambda m: hold(m[0]), s)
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
            flush()
            command = r'\section*{' if line == '## Data and code availability' else r'\section{'
            out.append(command + inline(line[3:]) + '}')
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
        if key == 'blimp':
            refs.append(r'\bibitem{blimp} A. Warstadt et al. BLiMP: The Benchmark of Linguistic Minimal Pairs for English. \emph{Transactions of the Association for Computational Linguistics}, 8:377--392, 2020. \href{https://doi.org/10.1162/tacl_a_00321}{doi:10.1162/tacl\_a\_00321}.')
            continue
        authors, name, arxiv, year = BIB[key]
        refs.append(r'\bibitem{' + key + '}' + esc(authors.rstrip('.')) + '. ' + esc(name) + '. ' + year + '. ' + r'\href{https://arxiv.org/abs/' + arxiv + '}{arXiv:' + arxiv + '}.')
    refs.append(r'\end{thebibliography}')
    return title, inline(' '.join(abstract).strip()), '\n\n'.join(out), '\n'.join(refs)

def document(title, abstract, body, refs, paper='main_technical_report'):
    main_body, separator, appendix_body = body.partition(r'\FloatBarrier\appendix')
    body = main_body
    if separator:
        boundary = r'\FloatBarrier\appendix' if paper == 'main_technical_report' else r'\FloatBarrier\clearpage\appendix'
        body += '\n' + boundary + '\n' + appendix_body
    boundary = r'\FloatBarrier' if paper == 'main_technical_report' else r'\FloatBarrier\clearpage'
    body += '\n' + boundary + '\n' + refs
    date = '25 November 2026' if paper == 'main_technical_report' else '12 November 2026'
    notice = '' if paper == 'main_technical_report' else r'''\begin{center}
\footnotesize
\copyright\ 2026 Jincheng Shen. This manuscript and its author-created figures are licensed under \href{https://creativecommons.org/licenses/by/4.0/}{Creative Commons Attribution 4.0 International (CC BY 4.0)}. Software and third-party materials retain their separate licenses.
\end{center}'''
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
\renewcommand{\arraystretch}{1.12}
\raggedbottom
\setlength{\textfloatsep}{14pt plus 2pt minus 2pt}
\setlength{\floatsep}{12pt plus 2pt minus 2pt}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.8}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.75}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpsep}{18pt}
\setlength{\@fpbot}{0pt plus 1fil}
\makeatother
\setlist{nosep,leftmargin=*}
\title{TITLE}
\author{Jincheng Shen}
\date{PAPERDATE}
\begin{document}
\maketitle
NOTICE
\begin{abstract}
ABSTRACT
\end{abstract}
BODY
\end{document}
'''
    return template.replace('TITLE', esc(title)).replace('PAPERDATE', date).replace('NOTICE', notice).replace('ABSTRACT', abstract).replace('BODY', body)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paper', action='append', choices=PAPERS)
    args = parser.parse_args()
    for name in args.paper or ['main_technical_report']:
        text = (ROOT / 'sources' / (name + '.md')).read_text(encoding='utf-8')
        (ROOT / (name + '.tex')).write_text(document(*convert(text), paper=name), encoding='utf-8')
        if name == 'main_technical_report': (ROOT / (name + '.md')).write_text(text, encoding='utf-8')
        print('Generated', name + '.tex')

if __name__ == '__main__': main()
