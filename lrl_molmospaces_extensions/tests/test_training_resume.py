from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import state_dict as sd

from lrl_molmospaces_extensions.training.resume import reconcile_unused_optimizer_state


def test_missing_unused_output_state_remains_empty_but_trained_state_loads(tmp_path):
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.used = nn.Linear(2, 2, bias=False)
            self.transformer.ln_f = nn.Linear(2, 2, bias=False)

    torch.manual_seed(9)
    model = Tiny()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    sample = torch.tensor([[0.2, -0.4]])
    model.transformer.used(sample).square().sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    original = {'model': sd.get_model_state_dict(model), 'optim': sd.get_optimizer_state_dict(model, optimizer)}
    assert 'transformer.ln_f.weight' not in original['optim']['state']
    path = tmp_path / 'checkpoint'
    dcp.save(original, checkpoint_id=path)
    restored = Tiny()
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.01)
    state = {'model': sd.get_model_state_dict(restored), 'optim': sd.get_optimizer_state_dict(restored, restored_optimizer)}
    assert 'transformer.ln_f.weight' in state['optim']['state']
    metadata = dcp.FileSystemReader(path).read_metadata()
    assert reconcile_unused_optimizer_state(state, metadata) == ['transformer.ln_f.weight']
    dcp.load(state, checkpoint_id=path)
    sd.set_model_state_dict(restored, state['model'])
    sd.set_optimizer_state_dict(restored, restored_optimizer, state['optim'])
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    used = restored_optimizer.state[restored.transformer.used.weight]
    for key, value in optimizer.state[model.transformer.used.weight].items():
        torch.testing.assert_close(used[key], value, rtol=0, atol=0)
    assert not restored_optimizer.state[restored.transformer.ln_f.weight]
    saved_used = {key: value.clone() for key, value in used.items()}
    # The next optimizer update must equal uninterrupted training.
    for m, optim in [(model, optimizer), (restored, restored_optimizer)]:
        m.transformer.used(sample).square().sum().backward()
        optim.step()
    torch.testing.assert_close(model.transformer.used.weight, restored.transformer.used.weight, rtol=0, atol=0)

    # Exercise the actual MolmoBot loader entrypoint used by the launch adapter.
    from lrl_molmospaces_extensions.training.resume import install_resume_adapter
    from olmo.train import checkpointer
    install_resume_adapter()
    native_restored = Tiny()
    native_optimizer = torch.optim.AdamW(native_restored.parameters(), lr=0.01)
    checkpointer.load_model_and_optim_state(str(path), native_restored, native_optimizer)
    for key, value in saved_used.items():
        torch.testing.assert_close(native_optimizer.state[native_restored.transformer.used.weight][key], value, rtol=0, atol=0)
    assert not native_optimizer.state[native_restored.transformer.ln_f.weight]


def test_missing_trained_or_partial_state_is_not_silently_ignored():
    with pytest.raises(ValueError, match='Unexpected'):
        reconcile_unused_optimizer_state({'optim': {'state': {'trained.weight': {'step': 1}}}},
            SimpleNamespace(state_dict_metadata={}))
    with pytest.raises(ValueError, match='Partially'):
        reconcile_unused_optimizer_state({'optim': {'state': {'transformer.ln_f.weight': {'step': 1, 'exp_avg': 2}}}},
            SimpleNamespace(state_dict_metadata={'optim.state.transformer.ln_f.weight.step': 1}))
