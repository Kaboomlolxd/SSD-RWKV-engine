from pathlib import Path
import subprocess
out=Path('papers/review_2026-10-27/final_render'); out.mkdir(parents=True, exist_ok=True)
files=['papers/paper1_o1_streaming_foundation.pdf','papers/paper2_compression_thermal.pdf','papers/paper3_scheduler_prefetch.pdf','papers/paper4_resilient_model_arrays.pdf','papers/blockpack_engram_paper.pdf','papers/research_2026/main_technical_report.pdf','papers/research_2026/01_recurrent_control_precision.pdf']
for f in files:
 name=Path(f).stem
 subprocess.run(['pdftoppm','-png','-f','1','-singlefile','-r','110',f,str(out/name)],check=True,stdout=subprocess.DEVNULL)
print(len(list(out.glob('*.png'))))
