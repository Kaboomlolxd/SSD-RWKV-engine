"""Build a J.UCS reading copy from the same evidence as the report."""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
PAPER=HERE.parent
ROOT=PAPER.parents[1]
sys.path.insert(0,str(PAPER))
from generate_preprints import BIB,convert,esc

URL="https://lib.jucs.org/files_upload/109/J.UCSLaTeXTemplateV5.zip"
ZIP_SHA="3506bfc490c87b965c8463db3db5ab71d223d43c703910673158248ecee5b77e"
STYLE_SHA="0ce94d0f9455bb9dbc97e0ac813df5b68ea5d9a204e91b5c01d794046ab612e2"


def extract(text,heading,level,with_heading=True):
    marker="#"*level+" "+heading+"\n"
    if text.count(marker)!=1:
        raise ValueError("expected one heading: "+heading)
    body=text.split(marker)[1]
    end=re.search(r"^#{1,"+str(level)+r"} ",body,re.M)
    return ((marker if with_heading else "")+body[:end.start() if end else None]).strip()


def build(kit=None, article="precision"):
    base=ROOT/"_local_paper_studies/jucs-build"
    base.mkdir(parents=True,exist_ok=True)
    cache=base if article=="precision" else base/"engine"
    cache.mkdir(exist_ok=True)
    if kit is None:
        kit=base/"publisher-template.zip"
        if not kit.exists():
            with urllib.request.urlopen(URL,timeout=40) as response:
                raw=response.read()
            if hashlib.sha256(raw).hexdigest()!=ZIP_SHA:
                raise ValueError("publisher template changed; review the new version")
            kit.write_bytes(raw)
    if hashlib.sha256(kit.read_bytes()).hexdigest()!=ZIP_SHA:
        raise ValueError("unexpected publisher archive")
    with zipfile.ZipFile(kit) as z:
        style=z.read("J.UCSLaTeXTemplateV5/jucs2e.sty")
    if hashlib.sha256(style).hexdigest()!=STYLE_SHA:
        raise ValueError("unexpected style")
    (cache/"jucs2e.sty").write_bytes(style)
    canonical=(PAPER/"sources/main_technical_report.md").read_text(encoding="utf-8")
    stem="precision_allocation" if article=="precision" else "engine_systems"
    md=(HERE/("article.md" if article=="precision" else "engine_article.md")).read_text(encoding="utf-8")
    methods=extract(canonical,"Experimental methods",2)
    results=extract(canonical,"Results",2)
    native="Does calibration improve predictions at the same byte budget?"
    inclusions=(("fixed_method","Comparing allocations at the same byte budget",methods),
                    ("calibrated_method","Choosing vectors from calibration text",methods),
                    ("selection_result","Which vectors did calibration choose?",results),
                    ("fixed_result","Equal-budget allocation in complete packs",results),
                    ("task_result","Agreement on English minimal pairs",results),
                    ("primary_result",native,results)) if article=="precision" else (
                    ("http_method","Comparing serving policies on one HTTP workload",methods),
                    ("http_result","Shared and replicated execution on the same HTTP trace",results),
                    ("plan_result","Pack-bound metadata plans",results),
                    ("commit_method","Enforced private commit budget",methods),
                    ("commit_result","Deployment under an enforced private commit budget",results))
    for k,h,txt in inclusions:
        md=md.replace("{{"+k+"}}",extract(txt,h,3))
    if "{{" in md:raise ValueError("unexpanded source inclusion")
    md=md.replace("*additional selected-window loss*","additional selected-window loss")
    md=md.replace("*Emma*","Emma").replace("*Moby-Dick*","Moby-Dick")
    title,abstract,body,_=convert(md)
    keys={k for match in re.findall(r"\[@([a-z0-9, ]+)\]",md) for k in match.replace(" ","").split(",")}
    bib={
        "rwkv7": ("Peng et al. 2025","Peng, B., et al.: RWKV-7 ‘Goose’ with Expressive Dynamic State Evolution; arXiv:2503.14456 (2025)."),
        "rwkvquant": ("Xu et al. 2025","Xu, C., et al.: RWKVQuant: Quantizing the RWKV Family with Proxy Guided Hybrid of Scalar and Vector Quantization; arXiv:2505.03803 (2025)."),
        "hawq2": ("Dong et al. 2020","Dong, Z., et al.: HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks; Advances in Neural Information Processing Systems, 33 (2020)."),
        "blimp": ("Warstadt et al. 2020","Warstadt, A., et al.: BLiMP: The Benchmark of Linguistic Minimal Pairs for English; Transactions of the Association for Computational Linguistics, 8 (2020), 377--392.")}
    if article=="engine":
        bib={key:(BIB[key][0].rstrip(".")+" "+BIB[key][3],
                  esc(BIB[key][0].rstrip(".")+": "+BIB[key][1]+" ("+BIB[key][3]+").")) for key in keys}
    if keys!=set(bib):raise ValueError("references need review")
    refs=[r"\begin{thebibliography}{}"]
    for k,(short,entry) in sorted(bib.items(),key=lambda e:e[1][0]):
        url=("https://doi.org/10.1162/tacl_a_00321" if k=="blimp" else "https://arxiv.org/abs/"+BIB[k][2])
        refs.append(r"\bibitem["+short+"]{"+k+"} "+entry+r" \url{"+url+"}.")
    refs.append(r"\end{thebibliography}")
    preamble=r"""\pdfvariable objcompresslevel=0
\documentclass[10pt,a4paper,oneside]{article}
\usepackage[hidelinks]{hyperref}
\let\ArticleKernelEndDocument\enddocument
\usepackage{jucs2e}
% V5's legacy enddocument skips LaTeX's end hooks, leaving the PDF's
% PGF color-space and pattern objects unwritten. Keep its final spacing,
% then allow the current kernel to close the PDF and all cross-references.
\let\enddocument\ArticleKernelEndDocument
\AtEndDocument{\par\typeset}
\usepackage{graphicx,mathtools,setspace,changepage,caption,microtype,fontspec,ragged2e}
\usepackage{booktabs,tabularx,array,placeins}
\usepackage{titlesec}
\usepackage[a4paper,left=4.6cm,right=4.2cm,top=3.9cm,bottom=6.8cm,headheight=0.5cm,headsep=0.5cm]{geometry}
\setmainfont{Times New Roman}
\titleformat*{\section}{\Large\bfseries}
\titleformat*{\subsection}{\normalsize\bfseries}
\renewcommand{\baselinestretch}{0.9}
\setlength{\emergencystretch}{1em}
\setlength{\tabcolsep}{3.5pt}
\captionsetup{format=plain,labelfont=it,textfont=it,justification=centering}
\urlstyle{same}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyhead[C]{\footnotesize\itshape Shen, J.: Precision allocation in RWKV-7}
\fancyhead[R]{\small\thepage}
\hypersetup{pdfauthor={Jincheng Shen},pdftitle={__TITLE__}}
\begin{document}
\title{{\fontsize{14pt}{14pt}\selectfont __TITLE__}}
\author{\bfseries\fontsize{10pt}{10pt}\selectfont Jincheng Shen}
\maketitle
\thispagestyle{empty}
\begin{abstract}\fontsize{9pt}{10pt}\selectfont __ABSTRACT__\end{abstract}
\begin{keywords}\fontsize{9pt}{10pt}\selectfont Recurrent language models, weight quantization, precision allocation, CPU inference, model evaluation\end{keywords}
\begin{category}\fontsize{9pt}{10pt}\selectfont I.2.7, C.4\end{category}
"""
    if article=="engine":
        preamble=preamble.replace("Precision allocation in RWKV-7", "CPU recurrent inference with SSD-RWKV")
        preamble=preamble.replace("Recurrent language models, weight quantization, precision allocation, CPU inference, model evaluation", "Recurrent inference, CPU serving, weight streaming, resource accounting, model deployment")
    tex=preamble.replace("__TITLE__",esc(title)).replace("__ABSTRACT__",abstract)+"\n"+body+"\n\\FloatBarrier\n"+"\n".join(refs)+"\n\\end{document}\n"
    (HERE/(stem+".tex")).write_bytes(tex.encode("utf-8"))
    (cache/(stem+".tex")).write_bytes(tex.encode("utf-8"))
    (cache/"figures").mkdir(exist_ok=True)
    for fig in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}",tex):
        shutil.copy2(PAPER/"figures"/fig,cache/"figures"/fig)
    env=dict(os.environ); engine=["lualatex"]
    if "MiKTeX" in subprocess.check_output(["lualatex","--version"],text=True):
        # Process-local: permit missing TeX packages without an interactive
        # package prompt. No persistent change to the user's MiKTeX settings.
        env.update(MIKTEX_MPM_AUTOINSTALL="1",MIKTEX_AUTOINSTALL="1")
        engine.append("--enable-installer")
    for _ in range(2):
        with (cache/"build-output.log").open("wb") as log:
            subprocess.run([*engine,"--no-shell-escape","--interaction=nonstopmode","--halt-on-error",stem+".tex"],cwd=cache,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    shutil.copy2(cache/(stem+".pdf"),HERE/(stem+".pdf"))
    print(HERE/(stem+".pdf"),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kit",type=Path,help="local unchanged publisher archive (otherwise cached/downloaded)")
    ap.add_argument("--article",choices=("precision","engine"),default="precision")
    args=ap.parse_args()
    build(args.kit,args.article)
