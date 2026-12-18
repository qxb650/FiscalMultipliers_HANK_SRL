import os
import pickle
from types import SimpleNamespace

import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

###########
# HELPERS #
###########

def _path(folder_path, file_name):
    if not file_name.endswith('.pkl'): file_name = f'{file_name}.pkl'
    return os.path.join(folder_path, file_name)

def _map_nested(f, d):
    """ map over nested dicts (nnx pure dicts can have int keys, which jax.tree.map may not sort) """
    if isinstance(d, dict): return {k: _map_nested(f, v) for k, v in d.items()}
    return f(d)

def _to_numpy(x):
    return np.asarray(x) if isinstance(x, (jax.Array, np.ndarray)) else x

def _make_to_device(model):
    """ floats are cast to model.dtype, everything else (e.g. adam step counters) keeps its dtype """
    def to_device(x):
        x = np.asarray(x)
        if np.issubdtype(x.dtype, np.floating):
            return jnp.asarray(x, dtype=model.dtype, device=model.device)
        return jnp.asarray(x, device=model.device)
    return to_device

########
# META #
########

def _meta(model):

    par, train = model.par, model.train

    meta = {
        'use_nn': train['use_nn'],
        'parametrize_m_z': train['parametrize_m_z'],
        'price_lags': train['price_lags'],
        'N_a': par['N_a'],
        'N_z': par['N_z'],
        'dtype': str(jnp.dtype(model.dtype)),
    }

    if train['use_nn']:
        meta['neurons'] = list(train['neurons'])
    else:
        meta['N_Y'] = par['N_Y']
        meta['N_B'] = par['N_B']

    return meta

def _check_meta(model, meta_saved):

    meta_now = _meta(model)

    if meta_saved['use_nn'] != meta_now['use_nn']:
        kind = lambda b: 'nn' if b else 'grids'
        raise ValueError(f"Saved solution is {kind(meta_saved['use_nn'])}, but model is set up with {kind(meta_now['use_nn'])}. "
                         f"Set train['use_nn'] = {meta_saved['use_nn']} when constructing the model.")

    mismatch = {k: (meta_saved[k], meta_now[k]) for k in meta_now
                if k != 'dtype' and k in meta_saved and meta_saved[k] != meta_now[k]}
    if mismatch:
        msg = ', '.join(f'{k}: saved={v[0]}, model={v[1]}' for k, v in mismatch.items())
        raise ValueError(f'Saved solution does not match model setup ({msg})')

    if meta_saved.get('dtype') != meta_now['dtype']:
        print(f"Warning: solution saved as {meta_saved.get('dtype')}, casting to {meta_now['dtype']}")

######
# NN #
######

def _get_state_nn(model, save_opt):

    state = {'policy': _map_nested(_to_numpy, nnx.to_pure_dict(nnx.state(model.policy)))}

    # ModelAndOptimizer state: adam moments, step counter (drives lr schedule) and model params
    if save_opt:
        state['opt'] = _map_nested(_to_numpy, nnx.to_pure_dict(nnx.state(model.opt)))

    return state

def _update_module(module, pure_dict, to_device):
    """ in-place update, so model.opt and model.opt_pre keep pointing at model.policy """
    state = nnx.state(module)
    nnx.replace_by_pure_dict(state, _map_nested(to_device, pure_dict))
    nnx.update(module, state)

def _set_state_nn(model, state, load_opt, to_device):

    _update_module(model.policy, state['policy'], to_device)

    if load_opt:
        if 'opt' in state:
            _update_module(model.opt, state['opt'], to_device)
        else:
            print('Warning: no optimizer state in file, optimizer starts fresh')

#########
# GRIDS #
#########

def _get_state_grids(model, save_opt):

    # policy is an array (parametrize_m_z) or a dict with first_col and diff_col
    state = {'policy': jax.tree.map(_to_numpy, model.policy)}

    if save_opt:
        state['opt_state'] = jax.tree.map(_to_numpy, model.opt_state)

    return state

def _set_state_grids(model, state, load_opt, to_device):

    policy = jax.tree.map(to_device, state['policy'])

    # check structure and shapes against the policy set up in __init__
    if jax.tree.structure(policy) != jax.tree.structure(model.policy):
        raise ValueError('Saved grid policy has a different structure than the model policy (check parametrize_m_z)')

    shapes_saved = jax.tree.map(jnp.shape, policy)
    shapes_now = jax.tree.map(jnp.shape, model.policy)
    if shapes_saved != shapes_now:
        raise ValueError(f'Saved grid policy shapes {shapes_saved} do not match model {shapes_now}')

    model.policy = policy

    if load_opt and 'opt_state' in state:
        model.opt_state = jax.tree.map(to_device, state['opt_state'])
    else:
        if load_opt: print('Warning: no optimizer state in file, optimizer starts fresh')
        model.opt_state = model.opt.init(model.policy)

##############
# SAVE, LOAD #
##############

def save_model(model, folder_path, file_name, save_opt=True, save_sol=True):
    """ save policy (grids or nn), optionally optimizer state and training history in sol """

    if model.train['use_nn']:
        state = _get_state_nn(model, save_opt)
    else:
        state = _get_state_grids(model, save_opt)

    out = {'meta': _meta(model), 'state': state}

    if save_sol:
        out['sol'] = {k: _to_numpy(v) for k, v in vars(model.sol).items()}

    os.makedirs(folder_path, exist_ok=True)
    path = _path(folder_path, file_name)
    with open(path, 'wb') as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)

    return path

def load_model(model, folder_path, file_name, load_opt=True, load_sol=True):
    """ load into a model constructed with the same setup (use_nn, parametrize_m_z, neurons, grid sizes) """

    with open(_path(folder_path, file_name), 'rb') as f:
        out = pickle.load(f)

    _check_meta(model, out['meta'])
    to_device = _make_to_device(model)

    if model.train['use_nn']:
        _set_state_nn(model, out['state'], load_opt, to_device)
    else:
        _set_state_grids(model, out['state'], load_opt, to_device)

    if load_sol and 'sol' in out:
        model.sol = SimpleNamespace(**{k: to_device(v) if isinstance(v, np.ndarray) else v
                                       for k, v in out['sol'].items()})