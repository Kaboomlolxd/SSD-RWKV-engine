"""Prepare local submission candidates. Does not upload, push, or grant a license.

--stage needs the ignored original study archive. --package needs built PDFs.
The engine source is read only. Archive contents use an explicit file list.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parents[1]
STUDY = REPO / '_local_paper_studies/2026-10-21'
RELEASE = PAPER / 'release/2026-10-22'
ARTIFACT = RELEASE / 'research-artifact'
REVISION = '8ded4aa7f491843831dd750d1592cdcb5859aa38'
RECORDED = [
 'evidence/artifact_manifest.json','evidence/fixed_budget_lut.json','evidence/codec_execution.json',
 'evidence/real_state_storage.json','evidence/promotion_replay.json',
 'round2/evidence/control_families.json','round2/evidence/corpus_quality.json',
 'round2/evidence/control_factorial.json','round2/evidence/datasets.json',
 'round2/evidence/evaluation_windows.json','round2/evidence/reuse_crossover.json',
 'round2/evidence/same_api_batch.json','round2/evidence/state_continuation.json',
 'round2/evidence/matrix_promotion.json','round2/evidence/summary.json',
 'round3/evidence/complementary_replication.json','round3/evidence/replication_summary.json',
 'round2/RESEARCH_PLAN.md','round3/REPLICATION_PLAN.md',
]
SCRIPTS = ['experiments/run_studies.py','experiments/paired_lut_quality.py',
 'round2/experiments/quality_research.py','round2/experiments/systems_research.py',
 'round2/experiments/analyze_results.py','round3/experiments/replication.py',
 'round3/experiments/analyze_replication.py']

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')
def jsonwrite(path, value): write(path, json.dumps(value, indent=2) + '\n')
def copy(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, dest)
def filelist(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
def sums(root, paths):
    write(root / 'SHA256SUMS.txt', ''.join(sha(p) + '  ' + p.relative_to(root).as_posix() + '\n' for p in paths if p.name != 'SHA256SUMS.txt'))
def archive(path, root, paths):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths: z.write(p, p.relative_to(root).as_posix())

def stage():
    ARTIFACT.mkdir(parents=True, exist_ok=True); provenance = []
    def record(source, dest, adaptation):
        provenance.append(dict(source=str(source.relative_to(REPO)).replace('\\','/'),
                               copy=dest.relative_to(ARTIFACT).as_posix(),
                               original_sha256=sha(source), copy_sha256=sha(dest), adaptation=adaptation))
    for name in RECORDED:
        source=STUDY/name; dest=ARTIFACT/'recorded'/name; copy(source,dest); record(source,dest,'none')
    for name in SCRIPTS:
        source=STUDY/name; original=source.read_text(encoding='utf-8'); t=original
        if name=='experiments/run_studies.py':
            t=t.replace('ROOT = BASE.parents[1]', "ROOT = Path(os.environ['RWKV_RESEARCH_REPO']).expanduser().resolve()\nif not (ROOT / 'rwkv_ssd').is_dir(): raise FileNotFoundError('RWKV_RESEARCH_REPO must identify the engine checkout')\nfor relative in ['tmp','evidence','round2/evidence','round2/tmp','round3/evidence']:\n    (BASE / relative).mkdir(parents=True, exist_ok=True)")
            for var,env,path in [('CKPT','RWKV_RESEARCH_CKPT','test_model/rwkv7-g1d-0.1b-20260129-ctx8192.pth'),('BIN','RWKV_RESEARCH_FP16','test_model/rwkv7-g1d-0.1b-20260129-ctx8192-FP16.bin'),('PACK','RWKV_RESEARCH_GROUPED_PACK','test_model/trinity_eval/trinity_grouped_0.1b')]:
                t=t.replace(f"{var} = ROOT / '{path}'", f"{var} = Path(os.environ.get('{env}', str(ROOT / '{path}'))).resolve()")
            t=t.replace("batch_pack=ROOT/'test_model/runtime_pack'", "batch_pack=Path(os.environ.get('RWKV_RESEARCH_DENSE_PACK', str(ROOT/'test_model/runtime_pack'))).resolve()")
        if name=='round2/experiments/systems_research.py':
            t=t.replace("pack_dir=ROOT/'test_model/runtime_pack'", "pack_dir=Path(os.environ.get('RWKV_RESEARCH_DENSE_PACK', str(ROOT/'test_model/runtime_pack'))).resolve()")
        if name=='round2/experiments/quality_research.py':
            anchor="raw=p.read_bytes();rows.append("
            replacement="raw=p.read_bytes()\n        expected={'wikitext2_test':'d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0','ptb_test':'dd65dff31e70846b2a6030a87482edcd5d199130cdcfa1f3dccbb033728deee0'}\n        if hashlib.sha256(raw).hexdigest()!=expected[name]: raise ValueError('Dataset hash differs from the recorded input: '+name)\n        rows.append("
            if anchor not in t: raise ValueError('Missing dataset validation insertion point')
            t=t.replace(anchor,replacement)
        compile(t,name,'exec')
        dest=ARTIFACT/'native'/name; write(dest,t)
        record(source,dest,'repository and input paths, output directories, dataset hash assertion' if t!=original else 'none')
    for label,source in [('dense',REPO/'test_model/runtime_pack/manifest.json'),('grouped-u8',REPO/'test_model/trinity_eval/trinity_grouped_0.1b/manifest.json')]:
        data=json.loads(source.read_text()); data['meta']['source_checkpoint']='models/rwkv7-g1d-0.1b-20260129-ctx8192.pth'
        dest=ARTIFACT/'recorded/inputs'/(label+'.manifest.sanitized.json'); jsonwrite(dest,data)
        record(source,dest,'only private source_checkpoint path replaced')
    for name in ['analyze_evidence.py','make_figure.py']: copy(PAPER/'artifact_tools'/name,ARTIFACT/name)
    copy(PAPER/'audit_recorded_evidence.py', ARTIFACT/'audit_recorded_evidence.py')
    copy(PAPER/'REPRODUCE.md', ARTIFACT/'README.md'); copy(REPO/'LICENSE',ARTIFACT/'LICENSE-engine-and-scripts.txt'); copy(REPO/'NOTICE',ARTIFACT/'NOTICE'); copy(PAPER/'LICENSE-evidence.txt', ARTIFACT/'LICENSE-evidence.txt')
    jsonwrite(ARTIFACT/'provenance.json',dict(engine_revision=REVISION,recorded_date='2026-10-21',prepared_date='2026-10-22',
      note='Recorded JSON is copied byte-for-byte. Preexisting local changes were present during measurement; no pristine-checkout native reproduction is claimed. Native copies contain documented portability/input-validation changes. First-party software uses the license and NOTICE included in this package.', files=provenance))
    subprocess.run([sys.executable,str(ARTIFACT/'analyze_evidence.py')], check=True)
    subprocess.run([sys.executable,str(ARTIFACT/'audit_recorded_evidence.py')], check=True)
    subprocess.run([sys.executable,str(ARTIFACT/'make_figure.py'),str(ARTIFACT/'analysis/recomputed_summary.json'),str(PAPER/'figures/control_precision.pdf')],check=True)
    for figure in ['control_precision.pdf','precision_contrasts.pdf','supporting_evidence.pdf']:
        copy(PAPER/'figures'/figure, ARTIFACT/'figures'/figure)
    print('Staged evidence and figure. Build the manuscripts, then run --package.')

def metadata(slug, kind):
    md=(PAPER/'sources'/(slug+'.md')).read_text()
    title=md.splitlines()[0][2:]
    abstract=md.split('## Abstract\n',1)[1].split('\n## ',1)[0].strip().replace('\n',' ')
    return {'title':title,'creator':{'given_name':'Jincheng','family_name':'Shen','affiliation':None,'orcid':None},
      'resource_type':kind,'description':abstract,'version':'2026.10 release candidate',
      'keywords':['RWKV-7','recurrent inference','quantization','reproducibility'],
      'publication_date':None,'license':'cc-by-4.0','doi':None,'arxiv_id':None,
      'pending_fields':['Actual first-public date','Real DOI if reserved'],
      'status':'Local candidate. Field sheet, not an API submission payload.',
      'overlap':'The technical report and focused paper share the precision experiment. The other five evaluations are report appendices.',
      'manuscript_rights':'CC BY 4.0 for this manuscript, its editable source and author-created figures. See LICENSE-manuscripts.txt.',
      'software_rights':'Current engine and research scripts use SSD-RWKV Engine License 1.0 with NOTICE and network attribution obligations; older snapshots retain their included terms.'}

def package():
    if not (ARTIFACT/'analysis/recomputed_summary.json').is_file(): raise FileNotFoundError('Run --stage first')
    copy(PAPER/'REPRODUCE.md',ARTIFACT/'README.md')
    copy(REPO/'LICENSE',ARTIFACT/'LICENSE-engine-and-scripts.txt')
    copy(REPO/'NOTICE',ARTIFACT/'NOTICE')
    copy(PAPER/'LICENSE-evidence.txt',ARTIFACT/'LICENSE-evidence.txt')
    sums(ARTIFACT,filelist(ARTIFACT))
    evidence_paths=[ARTIFACT/'recorded'/name for name in RECORDED]
    evidence_paths += [ARTIFACT/'native'/name for name in SCRIPTS]
    evidence_paths += [ARTIFACT/name for name in ['analyze_evidence.py','audit_recorded_evidence.py','make_figure.py','README.md','LICENSE-engine-and-scripts.txt','NOTICE','LICENSE-evidence.txt','provenance.json','SHA256SUMS.txt','analysis/recomputed_summary.json','analysis/rigor_audit.json','figures/control_precision.pdf','figures/precision_contrasts.pdf','figures/supporting_evidence.pdf','recorded/inputs/dense.manifest.sanitized.json','recorded/inputs/grouped-u8.manifest.sanitized.json']]
    archive(RELEASE/'research-evidence.zip',ARTIFACT,evidence_paths)
    records=[]
    for label,slug,kind in [('main-report','main_technical_report','Publication / Report'),('precision-paper','01_recurrent_control_precision','Publication / Preprint')]:
        stage_dir=RELEASE/('arxiv-'+label); stage_dir.mkdir(exist_ok=True)
        copy(PAPER/(slug+'.tex'),stage_dir/'main.tex')
        required_figures = ['control_precision.pdf','supporting_evidence.pdf'] if label == 'main-report' else ['control_precision.pdf','precision_contrasts.pdf']
        for figure in required_figures:
            copy(PAPER/'figures'/figure,stage_dir/'figures'/figure)
        archive(RELEASE/('arxiv-'+label+'.zip'),stage_dir,[stage_dir/'main.tex']+[stage_dir/'figures'/figure for figure in required_figures])
        dest=RELEASE/('zenodo-'+label);dest.mkdir(exist_ok=True)
        copy(PAPER/(slug+'.pdf'),dest/(slug+'.pdf'));copy(RELEASE/('arxiv-'+label+'.zip'),dest/'source.zip');copy(PAPER/'LICENSE-manuscripts.txt',dest/'LICENSE-manuscripts.txt')
        fields=metadata(slug,kind);jsonwrite(dest/'record-fields.json',fields)
        write(dest/'description.txt',fields['description']+'\n\n'+fields['overlap']+'\n\n'+fields['manuscript_rights']+'\n')
        bib='@misc{shen2026'+label.replace('-','')+',\n  author = {Shen, Jincheng},\n  title = {'+fields['title']+'},\n  year = {2026},\n  note = {Unpublished release candidate; no public identifier assigned}\n}\n'
        write(dest/'CITATION.bib',bib)
        # Remove only this script's earlier draft metadata file, if present.
        old_cff=dest/'CITATION.cff'
        if old_cff.is_file():old_cff.unlink()
        records.append(fields)
    dest=RELEASE/'zenodo-artifact';dest.mkdir(exist_ok=True)
    copy(RELEASE/'research-evidence.zip',dest/'research-evidence.zip')
    jsonwrite(dest/'record-fields.json',{'title':'SSD-RWKV research evidence and reproduction scripts',
      'creator':{'given_name':'Jincheng','family_name':'Shen','affiliation':None,'orcid':None},'resource_type':'Dataset',
      'description':'Recorded measurements, selected token windows, analysis and native experiment copies supporting the SSD-RWKV technical report and precision paper. Weights, native binaries, full corpora and state snapshots are excluded.',
      'publication_date':None,'doi':None,'status':'Local candidate; human field sheet, not API payload.',
      'rights':'Author-created evidence records and derived analysis outputs use the scoped CC BY 4.0 statement in LICENSE-evidence.txt. Research software uses the included SSD-RWKV Engine License 1.0 and NOTICE, including network attribution obligations. Third-party corpus/checkpoint rights are not granted by this record.',
      'pending_fields':['Actual first-public date','Reserved DOI and related manuscript identifiers']})
    for name in ['SUBMISSION_GUIDE.md','LICENSING_OPTIONS.md','REPRODUCE.md','LICENSE-evidence.txt']:copy(PAPER/name,RELEASE/name)
    jsonwrite(RELEASE/'release-status.json',{'status':'Prepared local candidates; not uploaded','author':'Jincheng Shen','affiliation':None,
      'papers':records,'evidence_archive_bytes':(RELEASE/'research-evidence.zip').stat().st_size,
       'license_decision_pending':False,'artifact_data_rights_pending':False,'native_clean_machine_rerun':False,'engine_revision':REVISION})
    targets=[RELEASE/'research-evidence.zip',RELEASE/'arxiv-main-report.zip',RELEASE/'arxiv-precision-paper.zip',RELEASE/'release-status.json']
    for name in ['zenodo-main-report','zenodo-precision-paper','zenodo-artifact']:targets += filelist(RELEASE/name)
    targets += [RELEASE/name for name in ['SUBMISSION_GUIDE.md','LICENSING_OPTIONS.md','REPRODUCE.md','LICENSE-evidence.txt']]
    sums(RELEASE,sorted(targets))
    print('Prepared',RELEASE)
    for name in ['research-evidence.zip','arxiv-main-report.zip','arxiv-precision-paper.zip']:print(name,(RELEASE/name).stat().st_size,'bytes')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',action='store_true');p.add_argument('--package',action='store_true');a=p.parse_args()
    if not(a.stage or a.package):p.error('Choose --stage or --package')
    if a.stage:stage()
    if a.package:package()
