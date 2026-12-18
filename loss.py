import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle
from flax import nnx

from srl_repo_funcs import apply_A_T
from _aux import clip_policy_grid, apply_A, marg_U, inverse_marg_U, fischer_burmeister
from sim import sim_Tperiods, build_AUY
from nn import eval_nn

################
# DeepSimulate #
################

def loss_sim(device, dtype, par, train, policy, init_states_update, key):

    # 1. unpack specs for simulation
    sigma_eps_B_tilde = par['sigma_eps_B_tilde']
    T = train['T_update']
    N = train['N']

    # 2. unpack initial states for simulation
    Blag_0 = init_states_update['Blag_0']
    B_0 = init_states_update['B_0']
    price_lags_0 = init_states_update['price_lags_0']
    D_0 = init_states_update['D_0']
    eps_seq = init_states_update['eps_seq']

    # 3. simulate with gradients
    out_sim = sim_Tperiods(device, dtype, par, train, policy, T, N, Blag_0, B_0, D_0, price_lags_0, eps_seq) #  sigma_eps_B_tilde, key, 

    # 4. unpack weighted utility for all worlds
    U_w_it = out_sim['U_w'] # (N,T_update)

    # 5. unpack worlds where markets cleared
    mkt_cleared_i = jnp.all(out_sim['mkt_cleared'], axis=1) # (N,)
    mkt_cleared_i = jax.lax.stop_gradient(mkt_cleared_i)

    # 6. compute obj for cleared worlds
    U_w_i = jnp.where(mkt_cleared_i, U_w_it.sum(axis=1), 0.00) # (N,)
    U_w = U_w_i.sum(axis=0)/jnp.maximum(mkt_cleared_i.sum(), 1) # scalar
    negU = -U_w # scalar

    # 7. unpack final states in graded simulation and save in dict
    final_states_update = {
        'Blag_T' : out_sim['Blag'][:,-1],
        'B_T' : out_sim['B'][:,-1],
        'D_T' : out_sim['D'][:,-1]
    }

    return negU, (final_states_update)

def grad_step_sim(device, dtype, par, train, policy, opt_object, opt_extra_object, init_states_update, key):

    # 1. define value and grad function, depending on nn or grids
    value_and_grad = nnx.value_and_grad if train['use_nn'] else jax.value_and_grad

    # 2. define obj function
    obj = lambda policy: loss_sim(device, dtype, par, train, policy, init_states_update, key)

    # 3. compute obj and gradients
    (negU, aux), grad = value_and_grad(obj, has_aux=True)(policy)
    final_states_update = aux

    # 4. take step, given nn or grids
    if train['use_nn']:
        opt = opt_object
        opt.update(grad)
        opt_state = None

        return policy, opt, final_states_update

    else:
        opt = opt_extra_object
        opt_state = opt_object
        update, opt_state = opt.update(grad, opt_state, policy)
        policy = optax.apply_updates(policy, update)

        # ensure policy is within bounds after update
        policy = clip_policy_grid(train, policy)

        return policy, opt_state, final_states_update

###########
# DeepFOC #
###########

def loss_foc(device, dtype, par, train, policy, init_states_update):

    beta = par['beta']
    r = par['r_DSS']
    key = train['key']
    N = train['N']
    n_quad = train['n_quad']
    gh_x, gh_w = train['gh_x'], train['gh_w'] # (n_quad,), (n_quad,)

    Blag_it = init_states_update['Blag_0'] # (N,)
    B_it = init_states_update['B_0'] # (N,)
    D_it = init_states_update['D_0'] # (N,J)
    price_lags_it = init_states_update['price_lags_0'] # (N,price_lags)

    # construct A-matrix and do market clearing in period t
    A_it, _, Y_it, _ = jax.vmap(lambda bl, b, d, ylag: build_AUY(device, dtype, par, train, policy, bl, b, d, ylag))(Blag_it, B_it, D_it, price_lags_it)

    # compute consumption, cash-on-hand and marginal utility in period t on grids and reshape to (N,J)
    c_it, m_it = jax.vmap(lambda y, bl, b, ylag: eval_nn(par, train, policy, y, bl, b, ylag))(Y_it, Blag_it, B_it, price_lags_it) # (N,N_a,N_z)
    mu_it = marg_U(c_it).reshape((N,-1)) # (N,J)
    c_it = c_it.reshape((N,-1)) # (N,J)
    m_it = m_it.reshape((N,-1)) # (N,J)

   # state transition to period t+1 given quadrature and period t policy
    Blag_itplus = B_it
    B_itplus = (1 - par['rho_B'])*par['B_DSS'] + par['rho_B']*B_it[:,None] + gh_x[None,:] # (N,n_quad)
    if train['price_lags'] > 0:
        price_lags_itplus = jnp.concatenate([Y_it[:,None], price_lags_it[:,:-1]], axis=1)
    else:
        price_lags_itplus = price_lags_it
    
    D_itplus = jax.vmap(apply_A_T)(A_it, D_it) # (N,J)

    # do market clearing in period t+1
    _, _, Y_itplus, _ = jax.vmap( # outer vmap over N-dimension
        jax.vmap( # inner vmap over quad dimension
            lambda bl, b, d, ylag: build_AUY(device, dtype, par, train, policy, bl, b, d, ylag), in_axes=(None, 0, None, None) 
            ), in_axes=(0, 0, 0, 0)
        )(Blag_itplus, B_itplus, D_itplus, price_lags_itplus)

    # compute consumption, cash-on-hand and marginal utility in period t+1 on grids and reshape to (N,n_quad,J)
    c_itplus, m_itplus = jax.vmap( # outer vmap over N-dimension
        jax.vmap(lambda y, bl, b, ylag: eval_nn(par, train, policy, y, bl, b, ylag), # inner vmap over quad dimension
                in_axes=(0, 0, 0, None)),
        in_axes=(0, 0, 0, 0)
    )(Y_itplus, jnp.repeat(Blag_itplus[:,None], gh_x.shape[0], axis=1), B_itplus, price_lags_itplus) # (N,n_quad,N_a,N_z)
    mu_itplus = marg_U(c_itplus).reshape((N, n_quad, -1)) # (N,n_quad,J)

    # compute expected marginal utility in period t+1, conditional on quadrature
    emu_cond_itplus = jax.vmap(
        jax.vmap(
            apply_A, in_axes=(None, 0)
        ), in_axes=(0, 0))(A_it, mu_itplus) # (N,n_quad,J)

    # compute expected marginal utility in period t+1, unconditional on quadrature
    emu_itplus = jnp.sum(emu_cond_itplus * gh_w[None,:,None], axis=1) # (N,J)

    # compute euler error
    ee_it = inverse_marg_U(beta*(1+r)*emu_itplus)/c_it - 1 # (N,J)
    constraint_it = (m_it-c_it)/m_it
    fb_it = fischer_burmeister(ee_it, constraint_it)

    return (fb_it**2).mean(), (None, None)

def grad_step_foc(device, dtype, par, train, policy, opt_object, opt_extra_object, init_states_update, key):

    # 1. define value and grad function, depending on nn or grids
    value_and_grad = nnx.value_and_grad if train['use_nn'] else jax.value_and_grad

    # 2. define obj function
    obj = lambda policy: loss_foc(device, dtype, par, train, policy, init_states_update)

    # 3. compute obj and gradients
    (negU, aux), grad = value_and_grad(obj, has_aux=True)(policy)
    final_states_update = aux

    # 4. take step, given nn or grids
    if train['use_nn']:
        opt = opt_object
        opt.update(grad)
        opt_state = None

        return policy, opt, final_states_update

    else:
        opt = opt_extra_object
        opt_state = opt_object
        update, opt_state = opt.update(grad, opt_state, policy)
        policy = optax.apply_updates(policy, update)

        # ensure policy is within bounds after update
        policy = clip_policy_grid(train, policy)

        return policy, opt_state, final_states