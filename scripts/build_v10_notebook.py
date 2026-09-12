#!/usr/bin/env python3
"""Build the authoritative validation-only epoch-80 recovery notebook in place."""
from pathlib import Path
import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "notebooks" / "V10_high_accuracy_seed42_FINAL.ipynb"
nb = nbf.v4.new_notebook(metadata={"colab": {"name": OUT.name, "provenance": [], "gpuType": "A100"},
                                    "accelerator": "GPU",
                                    "kernelspec": {"name": "python3", "display_name": "Python 3"}})

def md(value):
    return nbf.v4.new_markdown_cell(value)

def code(value):
    return nbf.v4.new_code_cell(value)

nb.cells = [
    md("""# Bangla HTR V10 — final optimization recovery (epoch 80 → 130)

Authoritative Colab workflow for the existing V10 codebase. It preserves the
recorded ResNet/temporal-refiner/Transformer/character+grapheme CTC architecture,
vocabulary, and writer-independent split. It starts from best epoch-80 weights,
creates a fresh discriminative optimizer and warmup-cosine schedule, and stops
on validation CER plateau.

Baseline through epoch 80: CER 0.0827355, WER 0.281073, grapheme CER 0.113824,
exact accuracy 0.153137. These are measured baselines, not promises.

TEST SET NOT ACCESSED DURING MODEL SELECTION."""),
    md("## 1. Google Drive mount, environment, and paths"),
    code("""from google.colab import drive
drive.mount('/content/drive')
import copy, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd
import torch

DRIVE_ROOT = Path('/content/drive/MyDrive/bangla-htr')
CODE_ZIP = Path('/content/drive/MyDrive/V10_high_accuracy_seed42_FINAL.zip')
EXTRACT_ROOT = Path('/content/v10_final_optimization_code')
PROJECT_DIR = EXTRACT_ROOT / 'V10_high_accuracy_seed42_FINAL' / 'bangla-htr-v10'
SOURCE_CANDIDATES = [Path('/content/drive/MyDrive/V10_high_accuracy_seed42'),
                     DRIVE_ROOT / 'experiments' / 'V10_high_accuracy_seed42']
FINAL_RUN_DIR = DRIVE_ROOT / 'experiments' / 'V10_final_optimization_seed42'
METADATA_DIR = DRIVE_ROOT / 'metadata_corrected_v6'
MANUAL_DATASET_ARCHIVE = None
DATASET_EXTRACT_DIR = Path('/content/bn_htr_v10_dataset')
RUNTIME_CONFIG = Path('/content/v10_final_optimization_runtime.yaml')
TARGET_EPOCH, FINAL_EPOCHS = 130, 50
os.environ.update({'PYTHONHASHSEED': '42', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})

def run_live(command, cwd=None):
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end='', flush=True)
    result = process.wait()
    if result:
        raise subprocess.CalledProcessError(result, command)

if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU runtime before training.')
print('GPU:', torch.cuda.get_device_name(0))
print('TEST SET NOT ACCESSED DURING MODEL SELECTION')"""),
    md("## 2. Codebase detection and epoch-80 checkpoint discovery"),
    code("""if not CODE_ZIP.is_file():
    raise FileNotFoundError(CODE_ZIP)
sources = [path for path in SOURCE_CANDIDATES
           if (path / 'best_model.pt').is_file() and (path / 'last_model.pt').is_file()]
if not sources:
    raise FileNotFoundError('No source run with best_model.pt and last_model.pt: ' + str(SOURCE_CANDIDATES))
SOURCE_RUN_DIR = sources[0]
SOURCE_BEST, SOURCE_LAST = SOURCE_RUN_DIR / 'best_model.pt', SOURCE_RUN_DIR / 'last_model.pt'
if EXTRACT_ROOT.exists():
    shutil.rmtree(EXTRACT_ROOT)
EXTRACT_ROOT.mkdir(parents=True)
with zipfile.ZipFile(CODE_ZIP) as archive:
    for member in archive.namelist():
        if not (EXTRACT_ROOT / member).resolve().is_relative_to(EXTRACT_ROOT.resolve()):
            raise ValueError('Unsafe ZIP member: ' + member)
    archive.extractall(EXTRACT_ROOT)
run_live([sys.executable, '-m', 'pip', 'install', '-q', '-r',
          str(PROJECT_DIR / 'requirements.txt')])
best_info = torch.load(SOURCE_BEST, map_location='cpu', weights_only=False)
last_info = torch.load(SOURCE_LAST, map_location='cpu', weights_only=False)
if best_info.get('model_family') != 'BN_HTR_V10_HIGH_ACCURACY':
    raise ValueError('Source best_model.pt is not a V10 checkpoint')
if int(best_info.get('epoch', 0)) < 80 or int(last_info.get('epoch', 0)) < 80:
    raise ValueError('Both supplied checkpoints must be complete through epoch 80')
if best_info.get('vocabulary') != last_info.get('vocabulary') or best_info.get('grapheme_vocabulary') != last_info.get('grapheme_vocabulary'):
    raise ValueError('Source best/last vocabulary mismatch')
print('Source run:', SOURCE_RUN_DIR, '| best epoch:', best_info['epoch'], '| last epoch:', last_info['epoch'])"""),
    md("## 3. Dataset discovery, configuration, and immutable split preflight"),
    code("""if MANUAL_DATASET_ARCHIVE:
    candidates = [Path(MANUAL_DATASET_ARCHIVE)] if Path(MANUAL_DATASET_ARCHIVE).is_file() else []
else:
    candidates = [path for path in (DRIVE_ROOT / 'Dataset' / 'BN-HTR_Dataset.zip',
                                    Path('/content/drive/MyDrive/BN-HTR_Dataset.zip')) if path.is_file()]
    if not candidates:
        roots = [Path('/content/drive/MyDrive'), Path('/content/drive/Shareddrives')]
        candidates = sorted({path.resolve() for root in roots if root.exists()
                             for pattern in ('BN-HTR_Dataset.zip', 'BN-HTRd*.zip', 'BN-HTR*d*Dataset*.zip')
                             for path in root.rglob(pattern) if 'CODE' not in path.name.upper()})
if len(candidates) != 1:
    raise FileNotFoundError('Expected exactly one visible dataset archive; found ' + str(candidates))
DATASET_ARCHIVE = candidates[0]

def find_dataset_dirs(root):
    return sorted({lines.parent.parent.resolve() for lines in Path(root).rglob('Lines')
                   if lines.parent.name == 'Segmentation_Images'
                   and lines.parent.parent.name == 'BN-HTR_Dataset'
                   and (lines.parent.parent / 'Recognition_Ground_Truth_Texts').is_dir()})

marker = DATASET_EXTRACT_DIR / '.outer_extraction_complete'
if not marker.is_file():
    if DATASET_EXTRACT_DIR.exists():
        shutil.rmtree(DATASET_EXTRACT_DIR)
    DATASET_EXTRACT_DIR.mkdir(parents=True)
    with zipfile.ZipFile(DATASET_ARCHIVE) as archive:
        archive.extractall(DATASET_EXTRACT_DIR)
    marker.write_text(str(DATASET_ARCHIVE), encoding='utf-8')
dataset_dirs = find_dataset_dirs(DATASET_EXTRACT_DIR)
if not dataset_dirs:
    # The shared Drive download can be an outer ZIP containing the dataset ZIP.
    for nested in sorted(DATASET_EXTRACT_DIR.rglob('BN-HTR_Dataset.zip')):
        output = nested.parent / 'BN_HTR_nested_extracted'
        nested_marker = output / '.nested_extraction_complete'
        if not nested_marker.is_file():
            if output.exists():
                shutil.rmtree(output)
            output.mkdir(parents=True)
            with zipfile.ZipFile(nested) as archive:
                archive.extractall(output)
            nested_marker.write_text(str(nested), encoding='utf-8')
    dataset_dirs = find_dataset_dirs(DATASET_EXTRACT_DIR)
if len(dataset_dirs) != 1:
    raise RuntimeError('Expected one BN-HTR_Dataset after extraction; found ' + str(dataset_dirs))
DATA_ROOT = dataset_dirs[0].parent
sys.path.insert(0, str(PROJECT_DIR))
from src.configuration import load_config, save_config
from src.data.split_validator import validate_splits
config = load_config(PROJECT_DIR / 'configs' / 'v10_final_optimization.yaml')
source_config = best_info['config']
for section in ('model', 'v10', 'image', 'decoder'):
    config[section] = copy.deepcopy(source_config[section])
config['data'] = copy.deepcopy(source_config['data'])
config['data'].update(root=str(DATA_ROOT), train_csv=str(METADATA_DIR / 'train.csv'),
                      val_csv=str(METADATA_DIR / 'val.csv'), test_csv=str(METADATA_DIR / 'test.csv'),
                      writer_independent=True)
config['training'].update(epochs=TARGET_EPOCH, scheduler_epochs=FINAL_EPOCHS,
                          device='cuda', num_workers=0, pin_memory=True)
config['experiment'].update(name='V10_final_optimization_seed42', seed=42, deterministic=True)
config['augmentation'] = {'enabled': True, 'strength': 'light'}
config['grapheme_aux'] = {'enabled': True, 'character_weight': 1.0, 'weight': 0.05}
save_config(config, RUNTIME_CONFIG)
split_paths = {split: Path(config['data'][f'{split}_csv']) for split in ('train', 'val')}
split_report = validate_splits(split_paths, data_root=DATA_ROOT, hash_images=False,
                               inspect_images=False, max_label_graphemes=200)
if not split_report['passed']:
    raise RuntimeError(json.dumps(split_report['serious'], ensure_ascii=False, indent=2))
print('Writer-independent split preflight: PASS')
print(json.dumps(split_report['overlaps'], ensure_ascii=False, indent=2))
print('TEST SET NOT ACCESSED DURING MODEL SELECTION')"""),
    md("## 4. Validation-only epoch-80 baseline"),
    code("""baseline_output = SOURCE_RUN_DIR / 'epoch80_baseline_validation.json'
if not baseline_output.exists():
    run_live([sys.executable, str(PROJECT_DIR / 'scripts' / 'evaluate_v10_excellent.py'),
              '--checkpoint', str(SOURCE_BEST), '--config', str(RUNTIME_CONFIG),
              '--output', str(baseline_output), '--beam-widths', '10'], cwd=PROJECT_DIR)
baseline_report = json.loads(baseline_output.read_text(encoding='utf-8'))
display(pd.DataFrame([baseline_report['selected']]))
print('Baseline validation complete; test split was not loaded.')"""),
    md("## 5. Final-stage setup and live training (automatic resume)"),
    code("""if FINAL_RUN_DIR.exists() and (FINAL_RUN_DIR / 'training_summary.json').is_file():
    summary = json.loads((FINAL_RUN_DIR / 'training_summary.json').read_text(encoding='utf-8'))
    print('Final stage already ended:', summary.get('stop_reason'), 'at epoch', summary.get('last_epoch'))
elif (FINAL_RUN_DIR / 'last_model.pt').is_file():
    command = [sys.executable, '-u', str(PROJECT_DIR / 'scripts' / 'train_v10.py'),
               '--config', str(RUNTIME_CONFIG), '--resume', str(FINAL_RUN_DIR / 'last_model.pt'),
               '--run-dir', str(FINAL_RUN_DIR)]
    print('Resuming last_model.pt with optimizer/scheduler/scaler/history state')
    run_live(command, cwd=PROJECT_DIR)
else:
    if FINAL_RUN_DIR.exists() and any(FINAL_RUN_DIR.iterdir()):
        raise RuntimeError('Final run directory is non-empty but has no last_model.pt')
    command = [sys.executable, '-u', str(PROJECT_DIR / 'scripts' / 'train_v10.py'),
               '--config', str(RUNTIME_CONFIG), '--init-checkpoint', str(SOURCE_BEST),
               '--restart-optimization', '--run-dir', str(FINAL_RUN_DIR)]
    print('Starting weights-only restart from best_model.pt')
    run_live(command, cwd=PROJECT_DIR)
print('TEST SET NOT ACCESSED DURING MODEL SELECTION')"""),
    md("## 6. Best checkpoint, validation plots/tables, confusions, and export"),
    code("""best_metrics = json.loads((FINAL_RUN_DIR / 'best_metrics.json').read_text(encoding='utf-8'))
summary = json.loads((FINAL_RUN_DIR / 'training_summary.json').read_text(encoding='utf-8'))
history = json.loads((FINAL_RUN_DIR / 'training_history.json').read_text(encoding='utf-8'))
frame = pd.DataFrame(history)
columns = ['epoch', 'train_total_loss', 'train_char_loss', 'train_grapheme_loss',
           'val_loss', 'val_cer', 'val_grapheme_cer', 'val_wer', 'val_exact_accuracy',
           'val_prediction_reference_ratio', 'val_blank_rate']
display(frame[[column for column in columns if column in frame]].tail(20))
display(pd.DataFrame([best_metrics]))
for name in ('character_confusions.json', 'grapheme_confusions.json'):
    path = FINAL_RUN_DIR / name
    if path.is_file():
        payload = json.loads(path.read_text(encoding='utf-8'))
        print(name, 'S/D/I:', payload.get('operations'))
        display(pd.DataFrame(payload.get('top_confusions', [])).head(20))
plot_path = FINAL_RUN_DIR / 'training_curves.png'
if plot_path.is_file():
    from IPython.display import Image, display as ipy_display
    ipy_display(Image(filename=str(plot_path)))

BASELINE = {'cer': 0.0827355, 'wer': 0.281073, 'grapheme_cer': 0.113824, 'exact_accuracy': 0.153137}
print('BASELINE THROUGH EPOCH 80')
for key, value in BASELINE.items():
    print(f'{key} = {value:.7f}')
print('FINAL OPTIMIZATION BEST')
for key in ('cer', 'wer', 'grapheme_cer', 'exact_accuracy'):
    print(f'{key} = {float(best_metrics[key]):.7f}')
print('Best epoch =', best_metrics.get('epoch'))
print('Absolute CER improvement =', BASELINE['cer'] - float(best_metrics['cer']))
print('Relative CER improvement =', (BASELINE['cer'] - float(best_metrics['cer'])) / BASELINE['cer'])
print('Absolute WER improvement =', BASELINE['wer'] - float(best_metrics['wer']))
print('Relative WER improvement =', (BASELINE['wer'] - float(best_metrics['wer'])) / BASELINE['wer'])
print('Held-out test set was not evaluated.')

export_path = FINAL_RUN_DIR / 'V10_final_optimization_validation_artifacts.zip'
with zipfile.ZipFile(export_path, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in FINAL_RUN_DIR.rglob('*'):
        if path.is_file() and path != export_path and 'validation_diagnostics' not in path.parts:
            archive.write(path, path.relative_to(FINAL_RUN_DIR))
print('Export:', export_path)
print('Best checkpoint:', FINAL_RUN_DIR / 'best_model.pt')
print('TEST SET NOT ACCESSED DURING MODEL SELECTION')"""),
]

OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as handle:
    nbf.write(nb, handle)
print(OUT)
