import copy, sys
from pathlib import Path
import pytest
import torch
from src.v10.continuation import (
    excellent_status,
    accumulation_divisor,
    assert_vocabulary,
    best_metrics_from_history,
    is_better_metrics,
    stage_for_epoch,
)
from src.configuration import load_config, save_config
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from prepare_v10_excellent import prepare
from train_v9 import make_optimizer, optimizer_step, set_visual_encoder_trainable
from src.training.scheduler import build_scheduler
from src.models.factory import build_model
from src.v10.model import V10GraphemeAwareCTC
from src.data.vocabulary import GraphemeVocabulary
from src.v9.loss import V9MultiTaskCTCLoss
from src.training.checkpoint import average_model_checkpoints

@pytest.mark.parametrize('cer,wer,accuracy,passed',[(.05,.15,.501,True),(.03,.08,.9,True),(.01,.02,.9,True),(.051,.1,.8,False),(.04,.151,.8,False),(.04,.1,.5,False),(float('nan'),.1,.8,False)])
def test_joint_goals(cer,wer,accuracy,passed):
    assert excellent_status(dict(samples=10,cer=cer,wer=wer,exact_accuracy=accuracy))['excellent_target_met'] is passed

def test_empty_metrics_never_pass():
    assert not excellent_status({})['excellent_target_met']
    assert not excellent_status(dict(samples=0,cer=0,wer=0,exact_accuracy=1))['excellent_target_met']


def test_checkpoint_selection_uses_requested_tie_breakers():
    incumbent = {"cer": 0.08, "grapheme_cer": 0.12, "wer": 0.30, "exact_accuracy": 0.10, "loss": 0.4}
    assert is_better_metrics({**incumbent, "grapheme_cer": 0.11}, incumbent)
    assert not is_better_metrics({**incumbent, "cer": 0.081}, incumbent)
    history = [{"epoch": 1, "val_cer": 0.08, "val_grapheme_cer": 0.12, "val_wer": 0.3, "val_exact_accuracy": 0.1, "val_loss": 0.4, "val_samples": 2},
               {"epoch": 2, "val_cer": 0.08, "val_grapheme_cer": 0.11, "val_wer": 0.3, "val_exact_accuracy": 0.1, "val_loss": 0.4, "val_samples": 2}]
    assert best_metrics_from_history(history)["epoch"] == 2


def test_fine_tuning_curriculum_resolves_freeze_stages():
    stages = [{"name": "A", "duration_epochs": 2, "freeze_visual_encoder": True},
              {"name": "B", "duration_epochs": 3, "freeze_visual_encoder": False},
              {"name": "C", "duration_epochs": None, "freeze_visual_encoder": False}]
    assert stage_for_epoch(stages, 1)["name"] == "A"
    assert stage_for_epoch(stages, 3)["name"] == "B"
    assert stage_for_epoch(stages, 6)["name"] == "C"

def test_partial_gradient_window_matches_mean():
    a=torch.tensor(2.,requires_grad=True);b=torch.tensor(2.,requires_grad=True)
    for i,x in enumerate([1.,3.,4.]):((a-x)**2/accumulation_divisor(i,3,8)).backward()
    torch.stack([(b-x)**2 for x in [1.,3.,4.]]).mean().backward()
    torch.testing.assert_close(a.grad,b.grad)
    assert [accumulation_divisor(i,10,8) for i in range(10)]==[8]*8+[2]*2

def tiny():
    return V10GraphemeAwareCTC(build_model(dict(type='cnn_transformer_ctc',in_channels=1,d_model=32,transformer_layers=1,attention_heads=4,feedforward_dim=64,dropout=0),5),5,temporal_kernel=3,refinement_dropout=0)

def test_backward_and_optimizer_resume():
    torch.manual_seed(42);model=tiny()
    cfg={'training':{'learning_rate':1e-4,'scheduler':'plateau','epochs':20,'gradient_accumulation_steps':1}}
    optimizer=make_optimizer(model,cfg);scheduler,interval=build_scheduler(optimizer,cfg['training'],2)
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    chars,graphs,lengths=model(torch.randn(2,1,64,96),torch.tensor([96,96]))
    batch={'targets':torch.tensor([1,2,1,2]),'target_lengths':torch.tensor([2,2]),'grapheme_targets':torch.tensor([1,2,1,2]),'grapheme_target_lengths':torch.tensor([2,2])}
    loss=V9MultiTaskCTCLoss(0,0,.1)(chars,graphs,lengths,batch)['total']
    before=model.sequence_head.classifier.weight.detach().clone();scaler.scale(loss).backward()
    assert optimizer_step(scaler,optimizer,scheduler,interval,model,5)
    assert torch.isfinite(loss) and not torch.equal(before,model.sequence_head.classifier.weight)
    scheduler.step(.2);replacement=tiny();replacement.load_state_dict(model.state_dict(),strict=True)
    restored=make_optimizer(replacement,cfg);restored.load_state_dict(optimizer.state_dict())
    rs,_=build_scheduler(restored,cfg['training'],2);rs.load_state_dict(scheduler.state_dict())
    assert rs.state_dict()==scheduler.state_dict()
    assert len(restored.state)==len(optimizer.state)>0


def test_visual_encoder_freeze_does_not_change_architecture():
    model = tiny()
    state_keys = set(model.state_dict())
    set_visual_encoder_trainable(model, False)
    assert not any(parameter.requires_grad for parameter in model.visual_encoder.parameters())
    assert set(model.state_dict()) == state_keys
    set_visual_encoder_trainable(model, True)
    assert all(parameter.requires_grad for parameter in model.visual_encoder.parameters())
    assert set(model.state_dict()) == state_keys

def fake(epoch,weight):
    return dict(format_version=10,model_family='BN_HTR_V10_HIGH_ACCURACY',epoch=epoch,best_val_cer=.1,model_state_dict={'weight':torch.tensor([weight])},vocabulary={'tokens':['blank','a']},grapheme_vocabulary={'tokens':['blank','a']},history=[{'epoch':epoch}])

def fixture(tmp):
    config=load_config(ROOT/'configs/v10_high_accuracy.yaml')
    for split in ('train','val','test'):
        p=tmp/f'{split}.csv';p.write_text('image_path,text\nx,a\n');config['data'][f'{split}_csv']=str(p)
    p=tmp/'runtime.yaml';save_config(config,p)
    torch.save(fake(46,2.),tmp/'last_model.pt');torch.save(fake(36,1.),tmp/'best_model.pt')
    return p

def test_plan_fixed_and_backups_preserved(tmp_path):
    config=fixture(tmp_path);original=(tmp_path/'last_model.pt').read_bytes();plan=prepare(tmp_path,config)
    assert plan['target_epoch']==66
    initial=torch.load(tmp_path/'excellent_restart_input.pt',weights_only=False)
    assert initial['epoch']==46 and initial['model_state_dict']['weight'].item()==1
    assert (tmp_path/'last_model.pt').read_bytes()==original
    assert (tmp_path/'before_excellent_20epochs/last_model.pt').read_bytes()==original
    torch.save(fake(50,3.),tmp_path/'last_model.pt');assert prepare(tmp_path,config)==plan

def test_changed_split_rejected(tmp_path):
    config=fixture(tmp_path);prepare(tmp_path,config);(tmp_path/'val.csv').write_text('changed')
    with pytest.raises(ValueError,match='Split CSVs changed'):prepare(tmp_path,config)

def test_checkpoint_vocabulary_rejected(tmp_path):
    config=fixture(tmp_path);bad=fake(36,1.);bad['vocabulary']={'tokens':['blank','b']};torch.save(bad,tmp_path/'best_model.pt')
    with pytest.raises(ValueError,match='vocabulary mismatch'):prepare(tmp_path,config)

def test_token_order_checked():
    vocab=GraphemeVocabulary.build(['ab'],strategy='codepoint');state={'vocabulary':vocab.to_dict(),'grapheme_vocabulary':vocab.to_dict()}
    assert_vocabulary(state,vocab,vocab);state=copy.deepcopy(state);state['vocabulary']['tokens'].reverse()
    with pytest.raises(ValueError,match='token-to-class'):assert_vocabulary(state,vocab,vocab)


def test_target_length_normalized_ctc_uses_per_token_loss():
    torch.manual_seed(7)
    char_logits = torch.randn(1, 5, 4)
    graph_logits = torch.randn(1, 5, 4)
    batch = {
        "targets": torch.tensor([1, 2]),
        "target_lengths": torch.tensor([2]),
        "grapheme_targets": torch.tensor([1, 2]),
        "grapheme_target_lengths": torch.tensor([2]),
    }
    raw = V9MultiTaskCTCLoss(0, 0, 0.1)(
        char_logits, graph_logits, torch.tensor([5]), batch
    )
    normalized = V9MultiTaskCTCLoss(0, 0, 0.1, normalize_by_target_length=True)(
        char_logits, graph_logits, torch.tensor([5]), batch
    )
    torch.testing.assert_close(normalized["char"], raw["char"] / 2)
    torch.testing.assert_close(normalized["grapheme"], raw["grapheme"] / 2)


def test_checkpoint_average_keeps_newest_integer_batchnorm_counter(tmp_path):
    common = {"vocabulary": {"tokens": ["blank", "a"]}}
    first = {
        **common,
        "epoch": 4,
        "model_state_dict": {
            "weight": torch.tensor([1.0]),
            "num_batches_tracked": torch.tensor(4),
        },
    }
    second = {
        **common,
        "epoch": 7,
        "model_state_dict": {
            "weight": torch.tensor([3.0]),
            "num_batches_tracked": torch.tensor(7),
        },
    }
    one, two = tmp_path / "one.pt", tmp_path / "two.pt"
    output = tmp_path / "average.pt"
    torch.save(first, one)
    torch.save(second, two)
    averaged = average_model_checkpoints([one, two], output)
    torch.testing.assert_close(
        averaged["model_state_dict"]["weight"], torch.tensor([2.0])
    )
    assert averaged["model_state_dict"]["num_batches_tracked"].item() == 7
