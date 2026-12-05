"""Restore Adam state when unused language-output parameters have no moments.

PyTorch initializes fresh Adam placeholders for all optimizer parameters during
get_optimizer_state_dict(). A flow-only checkpoint can omit moments for the
language output norm/head because they never received gradients. Keep those
entries empty, as Adam expects for parameters it has not updated, while retaining
strict loading for trained parameters and all existing optimizer tensors.
"""
import logging

LOG = logging.getLogger(__name__)
UNUSED_LANGUAGE_OUTPUTS = frozenset({
    'transformer.ln_f.weight', 'transformer.ln_f.bias',
    'transformer.ff_out.weight', 'transformer.ff_out.bias',
})


def reconcile_unused_optimizer_state(state_dict, metadata):
    saved = metadata.state_dict_metadata
    reconciled = []
    for name, fields in state_dict.get('optim', {}).get('state', {}).items():
        missing = [key for key in fields if f'optim.state.{name}.{key}' not in saved]
        if not missing:
            continue
        if len(missing) != len(fields):
            raise ValueError(f'Partially missing optimizer state: {name}; refusing to discard trained moments')
        if name not in UNUSED_LANGUAGE_OUTPUTS or f'model.{name}' not in saved:
            raise ValueError(f'Unexpected missing optimizer state: {name}')
        fields.clear()
        reconciled.append(name)
    return reconciled


def install_resume_adapter():
    """Patch this launch process only; leave the MolmoBot checkout unchanged."""
    from olmo.train import checkpointer
    from olmo.train import distributed_checkpointing as checkpointing
    if getattr(checkpointer.load_model_and_optim_state, '_lrl_unused_state_adapter', False):
        return
    original_load = checkpointer.load_model_and_optim_state

    def compatible_load(directory, model, optim=None, **kwargs):
        if optim is None:
            return original_load(directory, model, optim, **kwargs)
        reader = checkpointing.RemoteFileSystemReader(str(directory),
            thread_count=kwargs.get('thread_count'), pre_download=kwargs.get('pre_download', False),
            work_dir=kwargs.get('work_dir'))
        metadata = reader.read_metadata()
        original_prepare = checkpointing._prepare_state_dict

        def prepare(model, optim=None, **options):
            state = original_prepare(model, optim, **options)
            repaired = reconcile_unused_optimizer_state(state, metadata)
            if repaired:
                LOG.warning('Restoring unused language-output optimizer entries as empty: %s; trained moments remain strict', repaired)
            return state

        checkpointing._prepare_state_dict = prepare
        try:
            return original_load(directory, model, optim, **kwargs)
        finally:
            checkpointing._prepare_state_dict = original_prepare

    compatible_load._lrl_unused_state_adapter = True
    checkpointer.load_model_and_optim_state = compatible_load
