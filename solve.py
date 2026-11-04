import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle

from srl_repo_funcs import generate_uniform_m0
from _aux import penalize, policy_change, clip_policy, draw_Bs, print_func
from sim import sim_Tperiods, sample_states, sample_states_warmup, sample_initial_states

def neg_lifetime_U(device, dtype, par, train, policy, Bs0, D0, key):

   T_update = train['T_update']
   N = train['N']
   sigma_eps_B_tilde = par['sigma_eps_B_tilde']

   # simulate
   out_sim = sim_Tperiods(device, dtype, par, train, policy, T_update, N, Bs0, D0, sigma_eps_B_tilde, key)

   # unpack U
   U_w = out_sim['U_w']
   U_w_MC = U_w.mean()

   # add penalty to U for non-monotonicity in asset dimension of policy
   penalty = penalize(par, train, policy)

   # construct objective
   negU = -(U_w_MC + penalty)

   # unpack final states
   BsT = out_sim['BsT']
   DT = out_sim['DT']
   final_states = {
      'BsT' : BsT,
      'DT' : DT
   }

   # unpack info about simulation
   Y_info = {
      'Y_mean' : out_sim['Y'].mean(),
      'Y_low_bound_share' : jnp.sum(jnp.isclose(out_sim['Y'], par['Y_min'])),
      'Y_high_bound_share' : jnp.sum(jnp.isclose(out_sim['Y'], par['Y_max'])),
      'Y_min' : jnp.min(out_sim['Y']),
      'Y_max' : jnp.max(out_sim['Y'])
   }

   return negU, (Y_info, final_states)

def grad_step(device, dtype, par, train, policy, opt, opt_state, Bs0, D0, key):

   # 1. compute -U and grads
   obj = lambda policy: neg_lifetime_U(device, dtype, par, train, policy, Bs0, D0, key)
   (negU, aux), grad = jax.value_and_grad(obj, has_aux=True)(policy)
   Y_info, final_states = aux
   train_info = (negU, Y_info)

   # 2. take step
   update, opt_state = opt.update(grad, opt_state, policy)
   policy = optax.apply_updates(policy, update)

   # 3. ensure policy is within bounds
   policy = clip_policy(train, policy)

   return policy, opt_state, train_info, final_states

def solve_SRL(model):

   device = model.device
   dtype = model.dtype

   par = model.par
   train = model.train
   sol = model.sol
   DSS = model.DSS

   # 1. unpack policy and optimizer
   policy = model.policy
   opt = model.opt
   opt_state = model.opt_state

   # 2. unpack key and episodes
   key = train['key']
   episodes = train['episodes']
   warm_up_episodes = train['warm_up_episodes']

   # 3. allocate for training stats
   grad_step_jitted = jax.jit(lambda policy, opt_state, Bs0, D0, subkey: grad_step(device, dtype, par, train, policy, opt, opt_state, Bs0, D0, subkey))
   sample_states_warmup_jitted = jax.jit(lambda key: sample_states_warmup(device, dtype, par, train, DSS, key))
   sample_states_jitted = jax.jit(lambda policy, final_states, episode, key: sample_states(device, dtype, par, train, policy, final_states, key))

   final_states = sample_initial_states(device, dtype, par, train, DSS, key)

   # 5. train
   for episode in range(episodes):

      key, sample_key, grad_key = jax.random.split(key, 3)

      # sample step: get Bs0 and D0 for next simulation with agg risk
      if episode < warm_up_episodes:
         Bs0, D0 = sample_states_warmup_jitted(sample_key)

      else:
         Bs0, D0 = sample_states_jitted(policy, final_states, episode, sample_key)

      # update step
      new_policy, opt_state, train_info, final_states = grad_step_jitted(policy, opt_state, Bs0, D0, grad_key)
      max_change = policy_change(train, policy, new_policy)

      # print
      print_func(model, episode, train_info, max_change)

      policy = new_policy
      model.policy = new_policy
      model.D0 = D0
      model.Bs0 = Bs0
      model.opt_state = opt_state