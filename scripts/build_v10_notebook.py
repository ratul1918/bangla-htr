#!/usr/bin/env python3
"""Build the self-contained Colab workflow for resuming V10 to epoch 60."""
from pathlib import Path
import nbformat as nbf

OUT = Path(__file__).resolve().parents[2] / "BN_HTR_V10_RESUME_EPOCH60.ipynb"
nb = nbf.v4.new_notebook(metadata={"colab":{"name":OUT.name,"provenance":[],"gpuType":"A100"},"accelerator":"GPU","kernelspec":{"name":"python3","display_name":"Python 3"}})

def md(s): return nbf.v4.new_markdown_cell(s)
def code(s): return nbf.v4.new_code_cell(s)

nb.cells = [
md("""# Bangla HTR V10 — resume through epoch 60

This notebook restores the complete V10 training state from `last_model.pt`, preserves the supplied `best_model.pt`, and continues through epoch 60. It keeps the ResNet/CNN → temporal refiner → Transformer → CTC architecture.

The acceptance targets are **validation CER < 0.10** and **validation WER < 0.20**. These are measured outcomes; the notebook reports whether they are reached. The held-out test stays sealed until model and decoder selection are complete."""),
md("## 1. Mount Drive and configure paths"),
code("""from google.colab import drive
drive.mount('/content/drive')
import json, shutil, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd
import torch

def run_live(command, cwd=None):
    # Stream combined stdout/stderr and raise if the training process fails.
    process = subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end='', flush=True)
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)

DRIVE_ROOT = Path('/content/drive/MyDrive/bangla-htr')
CODE_ZIP = Path('/content/drive/MyDrive/BN_HTR_V10_RESUME_EPOCH60_CODE.zip')
EXTRACT_ROOT = Path('/content/bangla_htr_v10_epoch60')
PROJECT_DIR = EXTRACT_ROOT / 'bangla-htr-v10'
# The screenshots show this experiment folder directly under My Drive.
V10_RUN_DIR = Path('/content/drive/MyDrive/V10_high_accuracy_seed42')
LAST_MODEL = V10_RUN_DIR / 'last_model.pt'
BEST_MODEL = V10_RUN_DIR / 'best_model.pt'
METADATA_DIR = DRIVE_ROOT / 'metadata_corrected_v6'
# Optional exact path to the 4.16 GB outer archive. Leave as None to locate it.
MANUAL_DATASET_ARCHIVE = None
DATASET_EXTRACT_DIR = Path('/content/bn_htr_v10_dataset')
RUNTIME_CONFIG = Path('/content/v10_epoch60_runtime.yaml')
TARGET_EPOCH = 60
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT ENABLED')
print('Resume:', LAST_MODEL, '| best:', BEST_MODEL)"""),
md("## 2. Install code and validate both supplied checkpoints"),
code("""missing = [str(p) for p in (CODE_ZIP, LAST_MODEL, BEST_MODEL) if not p.is_file()]
if missing: raise FileNotFoundError('Missing required files: ' + json.dumps(missing, indent=2))
last_info = torch.load(LAST_MODEL, map_location='cpu', weights_only=False)
best_info = torch.load(BEST_MODEL, map_location='cpu', weights_only=False)
for name, state in [('last_model.pt', last_info), ('best_model.pt', best_info)]:
    if state.get('format_version') != 10 or state.get('model_family') != 'BN_HTR_V10_HIGH_ACCURACY':
        raise ValueError(f'{name} is not a compatible V10 checkpoint')
if int(last_info['epoch']) >= TARGET_EPOCH:
    raise ValueError(f"last_model.pt is already at epoch {last_info['epoch']}; it must be below {TARGET_EPOCH}")
if float(best_info.get('best_val_cer', float('inf'))) > float(last_info.get('best_val_cer', float('inf'))) + 1e-12:
    raise ValueError('best_model.pt does not match the best CER recorded by last_model.pt')
if EXTRACT_ROOT.exists(): shutil.rmtree(EXTRACT_ROOT)
EXTRACT_ROOT.mkdir(parents=True)
with zipfile.ZipFile(CODE_ZIP) as z: z.extractall(EXTRACT_ROOT)
subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(PROJECT_DIR/'requirements.txt')],check=True)
print('Compatible checkpoint epoch:', last_info['epoch'])"""),
md("## 3. Extract the dataset from its fixed Drive path"),
code("""# "Shared with me" is not mounted by Colab automatically. Add a shortcut to
# the receiving account's My Drive, then remount Drive before running this cell.
if MANUAL_DATASET_ARCHIVE:
    DATASET_ARCHIVE=Path(MANUAL_DATASET_ARCHIVE)
    candidates=[DATASET_ARCHIVE] if DATASET_ARCHIVE.is_file() else []
else:
    likely_paths=[
        DRIVE_ROOT/'Dataset'/'BN-HTR_Dataset.zip',
        Path('/content/drive/MyDrive/BN-HTR_Dataset.zip'),
    ]
    candidates=[p for p in likely_paths if p.is_file()]
    if not candidates:
        search_roots=[Path('/content/drive/MyDrive'),Path('/content/drive/Shareddrives')]
        candidates=sorted({p.resolve() for root in search_roots if root.exists()
                           for pattern in ('BN-HTR_Dataset.zip','BN-HTRd*.zip','BN-HTR*d*Dataset*.zip')
                           for p in root.rglob(pattern)
                           if 'CODE' not in p.name.upper()})

if len(candidates)!=1:
    raise FileNotFoundError(
        'Colab cannot see exactly one BN-HTR dataset archive. Found: '
        f'{candidates}. In the Google account running Colab, open Shared with me, '
        'right-click the 4.16 GB archive (or its Dataset folder), choose Organize > '
        'Add shortcut, place it in My Drive, remount Drive, and rerun. You may also '
        'set MANUAL_DATASET_ARCHIVE to its mounted shortcut path in section 1.'
    )
DATASET_ARCHIVE=candidates[0]
print('Using dataset archive:',DATASET_ARCHIVE)

def find_dataset_dirs(root):
    matches=[]
    for lines in Path(root).rglob('Lines'):
        dataset=lines.parent.parent
        if (lines.parent.name=='Segmentation_Images'
                and dataset.name=='BN-HTR_Dataset'
                and (dataset/'Recognition_Ground_Truth_Texts').is_dir()):
            matches.append(dataset.resolve())
    return sorted(set(matches))

outer_marker=DATASET_EXTRACT_DIR/'.outer_extraction_complete'
if not outer_marker.is_file():
    if DATASET_EXTRACT_DIR.exists(): shutil.rmtree(DATASET_EXTRACT_DIR)
    DATASET_EXTRACT_DIR.mkdir(parents=True)
    print('Extracting outer archive:', DATASET_ARCHIVE)
    with zipfile.ZipFile(DATASET_ARCHIVE) as archive:
        archive.extractall(DATASET_EXTRACT_DIR)
    outer_marker.write_text(str(DATASET_ARCHIVE),encoding='utf-8')

dataset_dirs=find_dataset_dirs(DATASET_EXTRACT_DIR)
if not dataset_dirs:
    # Some downloads contain BN-HTR_Dataset.zip inside another ZIP/folder.
    nested_zips=sorted(DATASET_EXTRACT_DIR.rglob('BN-HTR_Dataset.zip'))
    for nested_zip in nested_zips:
        nested_output=nested_zip.parent/'BN_HTR_nested_extracted'
        nested_marker=nested_output/'.nested_extraction_complete'
        if not nested_marker.is_file():
            if nested_output.exists(): shutil.rmtree(nested_output)
            nested_output.mkdir(parents=True)
            print('Extracting nested ZIP:',nested_zip)
            with zipfile.ZipFile(nested_zip) as archive:
                archive.extractall(nested_output)
            nested_marker.write_text(str(nested_zip),encoding='utf-8')
    dataset_dirs=find_dataset_dirs(DATASET_EXTRACT_DIR)

if len(dataset_dirs)!=1:
    raise RuntimeError(f'Expected one valid BN-HTR_Dataset after extraction; found {dataset_dirs}')
DATASET_DIR=dataset_dirs[0]
DATA_ROOT=DATASET_DIR.parent
print('Dataset directory:',DATASET_DIR)
print('DATA_ROOT passed to V10:',DATA_ROOT)"""),
md("## 4. Create and verify the epoch-60 configuration"),
code("""sys.path.insert(0,str(PROJECT_DIR))
from src.configuration import load_config, save_config
from src.data.split_validator import validate_splits
config=load_config(PROJECT_DIR/'configs/v10_high_accuracy.yaml')
config['data'].update({'root':str(DATA_ROOT),'train_csv':str(METADATA_DIR/'train.csv'),'val_csv':str(METADATA_DIR/'val.csv'),'test_csv':str(METADATA_DIR/'test.csv')})
config['training'].update({'epochs':TARGET_EPOCH,'device':'cuda' if torch.cuda.is_available() else 'cpu'})
config['targets'].update({'validation_cer':0.10,'validation_wer':0.20})
save_config(config,RUNTIME_CONFIG)
if not torch.cuda.is_available(): raise RuntimeError('Enable a GPU runtime before training.')
report=validate_splits({s:Path(config['data'][f'{s}_csv']) for s in ('train','val','test')},data_root=DATA_ROOT,hash_images=False,inspect_images=False,max_label_graphemes=int(config['data'].get('max_label_graphemes',200)))
if not report['passed']: raise RuntimeError('Split integrity failure: '+json.dumps(report['serious'],indent=2))
print('Split integrity PASS; target epoch:',TARGET_EPOCH)"""),
md("""## 5. LIVE training — resume through epoch 60

This cell streams every training line as it is produced. It is safe to rerun after a disconnect because `last_model.pt` is saved after every completed epoch. It restores weights, optimizer, scheduler, scaler, and history, resets the patience counter, and bypasses early stopping so epoch 60 is completed. The supplied best checkpoint remains unless validation CER improves."""),
code("""# LIVE training. Safe to rerun after a disconnect; completed epochs remain in V10_RUN_DIR.
latest = torch.load(LAST_MODEL, map_location='cpu', weights_only=False)
latest_epoch = int(latest['epoch'])
del latest

if latest_epoch >= TARGET_EPOCH:
    print(f'Target {TARGET_EPOCH} reached. No training started.')
else:
    print(f'Resuming epoch {latest_epoch + 1} through {TARGET_EPOCH}', flush=True)
    run_live([
        sys.executable, '-u', str(PROJECT_DIR / 'scripts/train_v10.py'),
        '--config', str(RUNTIME_CONFIG),
        '--resume', str(LAST_MODEL),
        '--best-checkpoint', str(BEST_MODEL),
        '--run-dir', str(V10_RUN_DIR),
        '--reset-early-stopping',
        '--run-to-target-epoch',
    ], cwd=PROJECT_DIR)

completed = torch.load(LAST_MODEL, map_location='cpu', weights_only=False)
assert int(completed['epoch']) == TARGET_EPOCH, completed['epoch']
print('Completed epoch:', completed['epoch'])"""),
md("## 6. Review the best model and threshold result"),
code("""best_metrics=json.loads((V10_RUN_DIR/'best_metrics.json').read_text())
status=json.loads((V10_RUN_DIR/'target_status.json').read_text())
history=pd.read_csv(V10_RUN_DIR/'metrics.csv')
display(pd.DataFrame([best_metrics]))
display(history[['epoch','train_total_loss','val_loss','val_cer','val_grapheme_cer','val_wer']].tail(20))
print(json.dumps(status,indent=2,ensure_ascii=False))
print('PASS: CER < 0.10 and WER < 0.20' if status['cer_target_met'] and status['wer_target_met'] else 'TARGET NOT YET MET: do not claim the thresholds as achieved.')"""),
md("## 7. Compare greedy and beam decoding on validation"),
code("""out=V10_RUN_DIR/'decoder_validation.json'
subprocess.run([sys.executable,str(PROJECT_DIR/'scripts/compare_decoders.py'),'--checkpoint',str(BEST_MODEL),'--beam-widths','5','10','20','30','--output',str(out)],cwd=PROJECT_DIR,check=True)
display(pd.DataFrame(json.loads(out.read_text())['results']))"""),
md("## 8. Optional locked held-out test"),
code("""RUN_FINAL_HELD_OUT_TEST=False
FROZEN_DECODER='greedy'; FROZEN_BEAM_WIDTH=10
if not RUN_FINAL_HELD_OUT_TEST: print('Held-out test remains sealed.')
else:
    output=V10_RUN_DIR/'test_evaluation_frozen'
    if (output/'final_metrics.json').exists(): raise RuntimeError('Refusing to overwrite the frozen test result')
    cmd=[sys.executable,str(PROJECT_DIR/'scripts/evaluate.py'),'--checkpoint',str(BEST_MODEL),'--output-dir',str(output),'--decoder',FROZEN_DECODER]
    if FROZEN_DECODER=='beam': cmd += ['--beam-width',str(FROZEN_BEAM_WIDTH)]
    subprocess.run(cmd,cwd=PROJECT_DIR,check=True)
    print((output/'final_metrics.json').read_text())""")]
nbf.write(nb,OUT)
print(OUT)
