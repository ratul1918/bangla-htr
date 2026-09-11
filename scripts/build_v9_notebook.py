#!/usr/bin/env python3
"""Generate the production V9 Colab orchestration notebook."""

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "BN_HTR_v9_Q1.ipynb"
nb = nbf.v4.new_notebook(metadata={"colab": {"name": OUT.name, "provenance": []},
    "kernelspec": {"name": "python3", "display_name": "Python 3"},
    "language_info": {"name": "python", "version": "3.x"}})
c = []
md = lambda text: c.append(nbf.v4.new_markdown_cell(text))
code = lambda text: c.append(nbf.v4.new_code_cell(text))

md("""# Bangla HTR V9 — Grapheme-Aware and Error-Aware Sequence Learning

**Objective:** determine whether grapheme-aware auxiliary CTC supervision and train-derived error-aware weighting reduce systematic Bengali HTR errors and improve unseen-writer generalization over V8.

> **Test-set rule:** this notebook trains, tunes, selects checkpoints, and analyzes errors using **train + validation only**. It never invokes the held-out test evaluator. Test metadata is read solely to assert writer disjointness.""")
code("""import copy, hashlib, json, os, platform, shutil, subprocess, sys, tempfile, unicodedata, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib.pyplot as plt
print('Core imports ready')""")
code("""from google.colab import drive
drive.mount('/content/drive')""")
code("""DRIVE_ROOT = Path('/content/drive/MyDrive/bangla-htr')
CODE_ZIP = DRIVE_ROOT / 'bangla-htr-colab-code-v9.zip'
CODE_EXTRACT_ROOT = Path('/content/bangla_htr_v9_code')
PROJECT_DIR = CODE_EXTRACT_ROOT / 'bangla-htr-v9'
EXPERIMENTS_DIR = DRIVE_ROOT / 'experiments'
# This Drive folder is historically named V7_result, but contains the completed V8 run.
V8_RUN_DIR = EXPERIMENTS_DIR / 'V7_result'
V8_BEST_CHECKPOINT = V8_RUN_DIR / 'best_model.pt'
V9_RUN_DIR = EXPERIMENTS_DIR / 'V9_grapheme_error_aware_seed42'
V9_LAST_CHECKPOINT = V9_RUN_DIR / 'last_model.pt'
CONFIG_PATH = PROJECT_DIR / 'configs/v9_grapheme_error_aware.yaml'
RUNTIME_CONFIG = Path('/content/bangla_htr_v9_runtime.yaml')
METADATA_DIR = DRIVE_ROOT / 'metadata_corrected_v6'
PREFLIGHT_ENV_PATH = Path('/content/v9_preflight_environment.json')
MANUAL_DATA_ROOT = None
print({k: str(v) for k, v in {'CODE_ZIP': CODE_ZIP, 'PROJECT_DIR': PROJECT_DIR, 'V8_BEST_CHECKPOINT': V8_BEST_CHECKPOINT,
      'V9_RUN_DIR': V9_RUN_DIR, 'CONFIG_PATH': CONFIG_PATH}.items()})""")
code("""if not CODE_ZIP.is_file():
    raise FileNotFoundError(f'V9 code ZIP not found: {CODE_ZIP}')

# Extract the code ZIP only when its content changes.
zip_digest = hashlib.sha256(CODE_ZIP.read_bytes()).hexdigest()
digest_marker = CODE_EXTRACT_ROOT / '.v9_zip_sha256'
if not digest_marker.is_file() or digest_marker.read_text().strip() != zip_digest:
    if CODE_EXTRACT_ROOT.exists():
        shutil.rmtree(CODE_EXTRACT_ROOT)
    CODE_EXTRACT_ROOT.mkdir(parents=True)
    with zipfile.ZipFile(CODE_ZIP) as archive:
        archive.extractall(CODE_EXTRACT_ROOT)
    digest_marker.write_text(zip_digest, encoding='utf-8')

def required_dataset_paths(root):
    dataset = Path(root) / 'BN-HTR_Dataset'
    return (
        dataset / 'Segmentation_Images' / 'Lines',
        dataset / 'Segmentation_Images' / 'Words',
        dataset / 'Recognition_Ground_Truth_Texts',
    )

def is_data_root(root):
    return all(path.is_dir() for path in required_dataset_paths(root))

def discover_roots(search_root):
    roots = set()
    search_root = Path(search_root)
    if not search_root.is_dir():
        return roots
    for segmentation in search_root.rglob('Segmentation_Images'):
        dataset = segmentation.parent
        if (
            (segmentation / 'Lines').is_dir()
            and (segmentation / 'Words').is_dir()
            and (dataset / 'Recognition_Ground_Truth_Texts').is_dir()
        ):
            if dataset.name == 'BN-HTR_Dataset':
                roots.add(dataset.parent.resolve())
    return roots

if MANUAL_DATA_ROOT is not None:
    DATA_ROOT = Path(MANUAL_DATA_ROOT).expanduser()
    if DATA_ROOT.name == 'BN-HTR_Dataset':
        DATA_ROOT = DATA_ROOT.parent
    if not is_data_root(DATA_ROOT):
        raise FileNotFoundError(f'Invalid MANUAL_DATA_ROOT: {DATA_ROOT}')
else:
    candidates = set()

    # Reuse an already-extracted dataset when available.
    for search_root in (
        Path('/content/bn_htr_v9_dataset'),
        Path('/content/bn_htr_v9_dataset_nested'),
        Path('/content/bn_htr_v9_dataset_normalized'),
        DRIVE_ROOT / 'Dataset',
    ):
        candidates.update(discover_roots(search_root))

    if not candidates:
        # Drive folder shortcuts may not be traversed by pathlib.rglob().
        # os.walk(..., followlinks=True) handles both ordinary and shortcut folders.
        def normalized_archive_name(name):
            return name.lower().replace('-', '').replace('_', '').replace(' ', '')

        dataset_zip_paths = []
        archive_search_roots = (
            DRIVE_ROOT / 'Dataset',
            Path('/content/drive/.shortcut-targets-by-id'),
            Path('/content/drive/Shareddrives'),
        )
        visited_directories = set()
        for archive_search_root in archive_search_roots:
            if not archive_search_root.is_dir():
                continue
            for current_root, directories, filenames in os.walk(
                archive_search_root, followlinks=True
            ):
                resolved_root = str(Path(current_root).resolve())
                if resolved_root in visited_directories:
                    directories[:] = []
                    continue
                visited_directories.add(resolved_root)
                for filename in filenames:
                    if normalized_archive_name(filename) == 'bnhtrdataset.zip':
                        dataset_zip_paths.append(Path(current_root) / filename)

        dataset_zip_paths = list(dict.fromkeys(
            path.resolve() for path in dataset_zip_paths if path.is_file()
        ))
        if len(dataset_zip_paths) != 1:
            raise FileNotFoundError(
                'Expected exactly one BN-HTR_Dataset.zip in My Drive or its '
                f'shortcut targets, found: {list(map(str, dataset_zip_paths))}'
            )

        DATASET_ZIP = dataset_zip_paths[0]
        DATASET_EXTRACT_ROOT = Path('/content/bn_htr_v9_dataset')
        DATASET_EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
        outer_marker = DATASET_EXTRACT_ROOT / '.outer_extraction_complete'
        if not outer_marker.is_file():
            print('Extracting dataset:', DATASET_ZIP)
            with zipfile.ZipFile(DATASET_ZIP) as archive:
                archive.extractall(DATASET_EXTRACT_ROOT)
            outer_marker.write_text(str(DATASET_ZIP), encoding='utf-8')
        else:
            print('Reusing extracted dataset:', DATASET_EXTRACT_ROOT)

        candidates.update(discover_roots(DATASET_EXTRACT_ROOT))

        # Support distributions that wrap the actual dataset in another ZIP.
        if not candidates:
            nested_archives = [
                path for path in DATASET_EXTRACT_ROOT.rglob('*.zip')
                if 'automatic' not in path.name.lower()
                and 'sample' not in path.name.lower()
            ]
            preferred = [path for path in nested_archives if 'dataset' in path.name.lower()]
            selected = preferred if len(preferred) == 1 else nested_archives
            if len(selected) != 1:
                raise RuntimeError(
                    f'Could not select exactly one nested dataset ZIP: {list(map(str, selected))}'
                )

            NESTED_EXTRACT_ROOT = Path('/content/bn_htr_v9_dataset_nested')
            NESTED_EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
            nested_marker = NESTED_EXTRACT_ROOT / '.nested_extraction_complete'
            if not nested_marker.is_file():
                print('Extracting nested dataset:', selected[0])
                with zipfile.ZipFile(selected[0]) as archive:
                    archive.extractall(NESTED_EXTRACT_ROOT)
                nested_marker.write_text(str(selected[0]), encoding='utf-8')

            candidates.update(discover_roots(NESTED_EXTRACT_ROOT))

            # Normalize a release whose dataset directory has a different name.
            if not candidates:
                structural_matches = []
                for segmentation in NESTED_EXTRACT_ROOT.rglob('Segmentation_Images'):
                    dataset = segmentation.parent
                    if (
                        (segmentation / 'Lines').is_dir()
                        and (segmentation / 'Words').is_dir()
                        and (dataset / 'Recognition_Ground_Truth_Texts').is_dir()
                    ):
                        structural_matches.append(dataset.resolve())
                if len(structural_matches) == 1:
                    normalized_root = Path('/content/bn_htr_v9_dataset_normalized')
                    normalized_root.mkdir(parents=True, exist_ok=True)
                    alias = normalized_root / 'BN-HTR_Dataset'
                    if not alias.exists():
                        alias.symlink_to(structural_matches[0], target_is_directory=True)
                    candidates.add(normalized_root.resolve())

    if len(candidates) != 1:
        raise RuntimeError(
            'Expected exactly one usable dataset root after extraction, found: '
            f'{sorted(map(str, candidates))}'
        )
    DATA_ROOT = next(iter(candidates))

critical = [
    PROJECT_DIR / 'src',
    PROJECT_DIR / 'scripts' / 'train_v9.py',
    CONFIG_PATH,
    V8_BEST_CHECKPOINT,
    METADATA_DIR / 'train.csv',
    METADATA_DIR / 'val.csv',
    METADATA_DIR / 'test.csv',
]
missing = [str(path) for path in critical if not path.exists()]
if missing:
    raise FileNotFoundError(
        'Critical V9 inputs are missing: ' + json.dumps(missing, indent=2)
    )
if V9_RUN_DIR.exists() and any(V9_RUN_DIR.iterdir()) and not V9_LAST_CHECKPOINT.is_file():
    print('Incomplete non-resumable V9 run detected:', V9_RUN_DIR)
    print('The training-command cell will preserve it under a timestamped failed-run name.')

print('V9 ZIP extracted:', CODE_ZIP)
print('Project directory:', PROJECT_DIR)
print('Dataset ZIP or directory resolved successfully.')
print('Dataset root:', DATA_ROOT)
print('Dataset directory:', DATA_ROOT / 'BN-HTR_Dataset')
print('Preflight paths exist and no experiment will be overwritten.')""")
code("""sys.path.insert(0, str(PROJECT_DIR))
from src.v8_runtime import environment_metadata, seed_everything, select_device
SEED = 42
seed_everything(SEED, deterministic=True)
DEVICE = select_device('auto')
environment = {**environment_metadata(SEED), 'python': sys.version, 'torch': torch.__version__,
               'cuda_available': torch.cuda.is_available(),
               'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               'device': str(DEVICE), 'test_evaluated': False}
PREFLIGHT_ENV_PATH.write_text(json.dumps(environment, indent=2), encoding='utf-8')
print(json.dumps(environment, indent=2))""")
code("""from src.configuration import load_config, resolve_path
from src.models.factory import build_model
from src.data.vocabulary import GraphemeVocabulary, graphemes, normalize_text
from src.experiment import build_loaders, build_vocabulary
from src.data.split_validator import validate_splits, validate_ctc_feasibility
from src.v9.model import GraphemeAwareCTC, load_v8_weights_only
from src.v9.data import DualTargetCollator, token_difficulty
from src.v9.loss import V9MultiTaskCTCLoss
runtime = load_config(CONFIG_PATH)
runtime['data'].update(root=str(DATA_ROOT), train_csv=str(METADATA_DIR / 'train.csv'),
                       val_csv=str(METADATA_DIR / 'val.csv'), test_csv=str(METADATA_DIR / 'test.csv'))
runtime['experiment']['output_dir'] = str(EXPERIMENTS_DIR)
runtime['training']['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
from src.configuration import save_config
save_config(runtime, RUNTIME_CONFIG)
assert runtime['data']['tokenization'] == 'codepoint'
assert runtime['model']['type'] == 'resnet_transformer_ctc'
assert runtime['image']['min_width'] == 640
print('Repository modules and V9 runtime configuration verified:', RUNTIME_CONFIG)""")
code("""v8_checkpoint = torch.load(V8_BEST_CHECKPOINT, map_location='cpu', weights_only=False)
print('V8 checkpoint keys:', sorted(v8_checkpoint))
if 'model_state_dict' not in v8_checkpoint:
    raise ValueError('V8 checkpoint lacks model_state_dict')
print('V8 epoch:', v8_checkpoint.get('epoch'))
print('V8 model tensors:', len(v8_checkpoint['model_state_dict']))""")
code("""V8_REFERENCE = {'cer': 0.1432, 'grapheme_cer': 0.1948, 'wer': 0.4368,
 'exact_accuracy': 0.056, 'blank_rate': 0.423, 'prediction_reference_ratio': 0.971,
 'character_substitutions': 5077, 'character_deletions': 3532, 'character_insertions': 1469}
for candidate in (V8_RUN_DIR / 'best_metrics.json', V8_RUN_DIR / 'training_summary.json'):
    if candidate.is_file():
        print(candidate.name, json.dumps(json.loads(candidate.read_text(encoding='utf-8')), ensure_ascii=False, indent=2)[:5000])
print('Published V8 comparison reference:', V8_REFERENCE)""")
code("""print(yaml.safe_dump({key: runtime.get(key) for key in ('experiment','model','training','grapheme_aux','error_aware','early_stopping')}, sort_keys=False))
assert runtime['grapheme_aux']['weight'] in (0.1, 0.2, 0.3)
assert runtime['early_stopping']['monitor'] == 'val_cer'
assert runtime['early_stopping']['patience'] == 8""")
code("""data = runtime['data']
split_paths = {name: resolve_path(data[f'{name}_csv']) for name in ('train','val','test')}
split_report = validate_splits(split_paths, data_root=resolve_path(data['root']),
    hash_images=False, inspect_images=False, max_label_graphemes=int(data.get('max_label_graphemes', 200)))
if not split_report['passed']:
    raise RuntimeError('Split or writer leakage detected: ' + json.dumps(split_report['serious'], ensure_ascii=False))
print('Writer-independent train/validation/test integrity verified.')
print(json.dumps(split_report, ensure_ascii=False, indent=2)[:6000])""")
code("""cases = ['অ', 'ক', 'কি', 'কী', 'ক্র', 'ক্ষ', 'জ্ঞ', 'শ্র', 'ড়', 'কং', 'ক্‍ষ']
for text in cases:
    normalized = normalize_text(text)
    clusters = graphemes(normalized)
    assert normalized == unicodedata.normalize('NFC', text)
    assert ''.join(clusters) == normalized
    print(repr(text), [f'U+{ord(ch):04X}' for ch in normalized], clusters)
assert graphemes('ক্ষ') == ['ক্ষ']
print('NFC and extended Unicode grapheme sanity tests passed.')""")
code("""char_vocab = build_vocabulary(runtime)
train_frame = pd.read_csv(split_paths['train'], keep_default_na=False)
graph_vocab = GraphemeVocabulary.build(train_frame['text'].astype(str), add_unk=True, strategy='grapheme')
base_model = build_model({**runtime['model'], 'pretrained': False}, len(char_vocab))
v9_model = GraphemeAwareCTC(base_model, len(graph_vocab))
ctc_report = validate_ctc_feasibility({'train': split_paths['train'], 'val': split_paths['val']},
    resolve_path(data['root']), char_vocab, int(runtime['image']['height']), int(runtime['image']['max_width']),
    lambda widths: v9_model.output_lengths(widths.clamp_min(int(runtime['image']['min_width']))))
ratios = [row.get('input_target_ratio') for values in ctc_report.get('splits', {}).values()
          for row in ([values] if isinstance(values, dict) else []) if row.get('input_target_ratio') is not None]
print('CTC splits:', json.dumps(ctc_report.get('splits', {}), indent=2))
print('Invalid CTC count:', len(ctc_report.get('infeasible', [])))
from PIL import Image
from src.data.split_validator import _resolve_image
input_frames_all, target_lengths_all, frame_target_ratios = [], [], []
for split_name in ('train', 'val'):
    frame = pd.read_csv(split_paths[split_name], keep_default_na=False)
    for _, row in frame.iterrows():
        image_path = _resolve_image(str(row['image_path']), split_paths[split_name], resolve_path(data['root']))
        with Image.open(image_path) as image: original_width, original_height = image.size
        resized_width = min(int(runtime['image']['max_width']), max(1, round(original_width * int(runtime['image']['height']) / original_height)))
        effective_width = max(resized_width, int(runtime['image']['min_width']))
        frames = int(v9_model.output_lengths(torch.tensor([effective_width]))[0])
        target_length = len(char_vocab.encode(str(row['text'])))
        input_frames_all.append(frames); target_lengths_all.append(target_length)
        frame_target_ratios.append(frames / max(1, target_length))
print({'min_T': min(input_frames_all), 'max_target_length': max(target_lengths_all),
       'mean_T_target_ratio': float(np.mean(frame_target_ratios)),
       'invalid_CTC_count': len(ctc_report.get('infeasible', []))})
if ctc_report.get('infeasible') and data.get('ctc_infeasible_policy') == 'error':
    raise RuntimeError('Character CTC infeasibility detected')""")
code("""initialization = load_v8_weights_only(v9_model, V8_BEST_CHECKPOINT, map_location='cpu')
print('Loaded keys:', len(initialization['loaded_keys']))
print('Missing keys:', initialization['missing_keys'])
print('Unexpected keys:', initialization['unexpected_keys'])
assert initialization['weights_only'] and not initialization['optimizer_restored']""")
code("""base_train, base_val = build_loaders(runtime, char_vocab, v9_model, smoke_test=True)
dual_collator = DualTargetCollator(base_train.collate_fn, graph_vocab)
sample_batch = dual_collator([base_train.dataset[i] for i in range(min(2, len(base_train.dataset)))])
with torch.no_grad():
    char_logits, graph_logits, input_lengths = v9_model(sample_batch['images'], sample_batch['widths'])
print('Character logits:', tuple(char_logits.shape), 'grapheme logits:', tuple(graph_logits.shape), 'lengths:', input_lengths.tolist())
assert torch.isfinite(char_logits).all() and torch.isfinite(graph_logits).all()""")
code("""loss_fn = V9MultiTaskCTCLoss(char_vocab.blank_id, graph_vocab.blank_id,
    grapheme_weight=float(runtime['grapheme_aux']['weight']), error_aware=True,
    char_token_weights=token_difficulty(char_vocab), grapheme_token_weights=token_difficulty(graph_vocab))
losses = loss_fn(char_logits, graph_logits, input_lengths, sample_batch)
for name, value in losses.items(): print(name, float(value))
assert all(torch.isfinite(value) for value in losses.values())
assert torch.allclose(losses['total'], losses['char'] + losses['auxiliary'])""")
code("""smoke_model = copy.deepcopy(v9_model).to(DEVICE)
smoke_optimizer = torch.optim.AdamW(smoke_model.parameters(), lr=1e-6)
smoke_batch = {key: value.to(DEVICE) if torch.is_tensor(value) else value for key, value in sample_batch.items()}
smoke_loss_fn = copy.deepcopy(loss_fn).to(DEVICE)
smoke_optimizer.zero_grad(set_to_none=True)
s_char, s_graph, s_lengths = smoke_model(smoke_batch['images'], smoke_batch['widths'])
s_losses = smoke_loss_fn(s_char, s_graph, s_lengths, smoke_batch)
s_losses['total'].backward()
finite_gradients = all(p.grad is None or torch.isfinite(p.grad).all() for p in smoke_model.parameters())
assert finite_gradients
smoke_optimizer.step()
del smoke_model, smoke_optimizer, smoke_batch, s_char, s_graph, s_losses
if torch.cuda.is_available(): torch.cuda.empty_cache()
print('Isolated forward/backward/optimizer smoke test passed; V9_RUN_DIR was not touched.')""")
code("""assert split_report['passed']
assert initialization['unexpected_keys'] == []
assert all(key.startswith('grapheme_head.') for key in initialization['missing_keys'])
print('V9 PREFLIGHT PASSED')""")
code("""TRAIN_COMMAND = [sys.executable, '-u', str(PROJECT_DIR / 'scripts/train_v9.py'),
                 '--config', str(RUNTIME_CONFIG), '--run-dir', str(V9_RUN_DIR)]
if V9_LAST_CHECKPOINT.is_file():
    resume_state = torch.load(V9_LAST_CHECKPOINT, map_location='cpu', weights_only=False)
    if resume_state.get('format_version') != 9 or resume_state.get('model_family') != 'BN_HTR_V9_GRAPHEME_AWARE':
        raise RuntimeError('Existing last_model.pt is not a resumable V9 checkpoint')
    TRAIN_COMMAND += ['--resume', str(V9_LAST_CHECKPOINT)]
else:
    if V9_RUN_DIR.exists() and any(V9_RUN_DIR.iterdir()):
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        failed_run = V9_RUN_DIR.with_name(f'{V9_RUN_DIR.name}_failed_{timestamp}')
        if failed_run.exists():
            raise FileExistsError(f'Failed-run backup path already exists: {failed_run}')
        V9_RUN_DIR.rename(failed_run)
        print('Preserved incomplete V9 run at:', failed_run)
    TRAIN_COMMAND += ['--init-checkpoint', str(V8_BEST_CHECKPOINT)]
print('Training mode:', 'resume V9 full state' if '--resume' in TRAIN_COMMAND else 'fresh V9 from V8 weights only')
print('Command:', ' '.join(TRAIN_COMMAND))""")
code("""process = subprocess.Popen(TRAIN_COMMAND, cwd=PROJECT_DIR, stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in iter(process.stdout.readline, ''):
    print(line, end='', flush=True)
process.stdout.close()
return_code = process.wait()
if return_code != 0:
    raise RuntimeError(f'V9 training failed with return code {return_code}')""")
code("""if not V9_LAST_CHECKPOINT.is_file(): raise FileNotFoundError(V9_LAST_CHECKPOINT)
last_state = torch.load(V9_LAST_CHECKPOINT, map_location='cpu', weights_only=False)
last_history = last_state.get('history', [])
last_row = last_history[-1]
print({'epoch': last_state['epoch'], 'best_epoch': min(last_history, key=lambda r: r['val_cer'])['epoch'],
       'best_CER': last_state['best_val_cer'], 'current_CER': last_row['val_cer'],
       'LR': last_row['learning_rates'], 'early_stopping': last_state.get('early_stopping')})""")
code("""best_metrics_path = V9_RUN_DIR / 'best_metrics.json'
if not best_metrics_path.is_file(): raise FileNotFoundError(best_metrics_path)
V9_METRICS = json.loads(best_metrics_path.read_text(encoding='utf-8'))
print('Validation-only V9 best metrics:')
print(json.dumps(V9_METRICS, ensure_ascii=False, indent=2))
for name in ('character_confusions.json','grapheme_confusions.json','writer_metrics.json','confidence_analysis.json'):
    path = V9_RUN_DIR / name
    print(name, 'available' if path.is_file() else 'not produced because required metadata was unavailable')""")
code("""rows = []
for label, v8_key, v9_key in [('CER','cer','cer'),('Grapheme CER','grapheme_cer','grapheme_cer'),('WER','wer','wer'),
 ('Exact accuracy','exact_accuracy','exact_accuracy'),('Blank rate','blank_rate','blank_rate'),
 ('Prediction/ref ratio','prediction_reference_ratio','prediction_reference_ratio'),
 ('Substitutions','character_substitutions','character_substitutions'),('Deletions','character_deletions','character_deletions'),
 ('Insertions','character_insertions','character_insertions')]:
    old, new = V8_REFERENCE[v8_key], V9_METRICS[v9_key]
    rows.append({'Metric': label, 'V8': old, 'V9': new, 'Absolute Change': new-old,
                 'Relative Change': (new-old)/old if old else np.nan})
comparison = pd.DataFrame(rows)
display(comparison)""")
code("""history = pd.read_csv(V9_RUN_DIR / 'metrics.csv')
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0,0].plot(history.epoch, history.train_total_loss, label='train'); axes[0,0].plot(history.epoch, history.val_loss, label='validation'); axes[0,0].set_title('Loss'); axes[0,0].legend()
axes[0,1].plot(history.epoch, history.val_cer); axes[0,1].set_title('Character CER')
axes[1,0].plot(history.epoch, history.val_grapheme_cer, label='grapheme CER'); axes[1,0].plot(history.epoch, history.val_wer, label='WER'); axes[1,0].legend()
axes[1,1].plot(history.epoch, history.lr); axes[1,1].set_title('Maximum learning rate')
for ax in axes.flat: ax.set_xlabel('Epoch'); ax.grid(alpha=.25)
fig.tight_layout(); display(fig)""")
code("""for name in ('best_model.pt','last_model.pt'):
    path = V9_RUN_DIR / name
    if not path.is_file() or path.stat().st_size == 0: raise RuntimeError(f'Invalid checkpoint: {path}')
best_state = torch.load(V9_RUN_DIR / 'best_model.pt', map_location='cpu', weights_only=False)
print('Best epoch:', best_state['epoch'], 'best validation CER:', best_state['best_val_cer'])
print('Both V9 checkpoints verified.')""")
code("""best_row = min(last_history, key=lambda row: row['val_cer'])
first_row = last_history[0]
print('CER improved vs V8:', V9_METRICS['cer'] < V8_REFERENCE['cer'])
print('Grapheme CER improved vs V8:', V9_METRICS['grapheme_cer'] < V8_REFERENCE['grapheme_cer'])
print('Substitutions decreased:', V9_METRICS['character_substitutions'] < V8_REFERENCE['character_substitutions'])
print('Deletions decreased:', V9_METRICS['character_deletions'] < V8_REFERENCE['character_deletions'])
print('Prediction/reference ratio moved toward 1:', abs(V9_METRICS['prediction_reference_ratio']-1) < abs(V8_REFERENCE['prediction_reference_ratio']-1))
print('Enabled features:', {'grapheme_aux': runtime['grapheme_aux'], 'error_aware': runtime['error_aware'],
      'writer_analysis': runtime['writer_analysis'], 'confidence_analysis': runtime['confidence_analysis']})
print('Overfitting indication:', bool(best_row['epoch'] < last_history[-1]['epoch'] and last_history[-1]['val_cer'] > best_row['val_cer']))
print('HELD-OUT TEST SET HAS NOT BEEN EVALUATED.')""")

nb["cells"] = c
nbf.write(nb, OUT)
print(f"Wrote {OUT} with {len(c)} cells")
