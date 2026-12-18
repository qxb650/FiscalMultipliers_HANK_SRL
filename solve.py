import jax
import numpy as np
import jax.numpy as jnp
from consav.markov import rouwenhorst, log_rouwenhorst
import matplotlib.pyplot as plt
import optax
from types import SimpleNamespace
import pickle
from flax import nnx
from copy import deepcopy

from sim import sample_states, validate, print_save_validate
from nn import grad_step_pre_training
from loss import grad_step_sim, grad_step_foc

def solve_SRL(model):

   device = model.device
   dtype = model.dtype

   par = model.par
   train = model.train
   sol = model.sol
   DSS = model.DSS
   SSJ = model.SSJ

   key = train['key']
   episodes = train['episodes']
   pre_training_episodes = train['pre_training_episodes']
   warm_up_episodes = train['warm_up_episodes']
   print_iter = train['print_iter']
   print_iter_pre = train['print_iter_pre']

   # 1. unpack policy
   policy = model.policy

   # 2. unpack optimizer objects depending on policy parametrization
   if train['use_nn']:
      opt_object = model.opt
      opt_pre = model.opt_pre
      opt_extra_object = None

   else:
      opt_object = model.opt_state
      opt_extra_object = model.opt

   # 3. jit gradient steps
   jit = nnx.jit if train['use_nn'] else jax.jit

   grad_step_pre_training_jitted = jit(lambda policy, opt_pre, key:
                                          grad_step_pre_training(par, train, SSJ, DSS, policy, opt_pre, key))

   if train['DeepFOC']:
      grad_step_jitted = jit(lambda policy, opt_object, init_states_update, subkey:
                              grad_step_foc(device, dtype, par, train, policy, opt_object, opt_extra_object, init_states_update, subkey))

   else:
      grad_step_jitted = jit(lambda policy, opt_object, init_states_update, subkey:
                              grad_step_sim(device, dtype, par, train, policy, opt_object, opt_extra_object, init_states_update, subkey))
   
   # 4. jit state sampling functions
   sample_states_warmup_jitted = jit(lambda key: sample_states(device, dtype, par, train, DSS, None, None, None, key, warmup=True))
   sample_states_jitted = jit(lambda policy, init_states_update, final_states_update, key:
                                 sample_states(device, dtype, par, train, DSS, policy, init_states_update, final_states_update, key))

   # split key to validation data, initial states, and for training
   key, key_validate, key_initial = jax.random.split(key, 3)

   # 5. draw validation data and jit function to validate
   validation_data = sample_states(device, dtype, par, train, DSS, None, None, None, key_validate, validate=True)
   validate_jitted = jit(lambda policy, episode:
                            validate(device, dtype, par, train, DSS, jax.lax.stop_gradient(policy), validation_data, episode, print_=True))
   
   # 6. draw initial training data
   init_states_update = sample_states_warmup_jitted(key_initial)
   final_states_update = None # will be overwritten

   # 7. do pre-training
   for pre_episode in range(pre_training_episodes):
      loss_value_pre = grad_step_pre_training_jitted(policy, opt_pre, key)

      if pre_episode % print_iter_pre == 0:
         validate_save, _ = validate_jitted(policy, pre_episode)
         print_save_validate(device, dtype, train, sol, validate_save, pre_episode, pre=True)

   model.pre_policy = deepcopy(policy)

   # 8. train
   for episode in range(episodes):

      # a. split key
      key, sample_key, grad_key = jax.random.split(key, 3)

      # b. sample step
      if episode < warm_up_episodes:
         init_states_update = sample_states_warmup_jitted(sample_key)

      else:
         init_states_update = sample_states_jitted(policy, init_states_update, final_states_update, sample_key)

      # c. update step
      policy, opt_object, final_states_update = grad_step_jitted(policy, opt_object, init_states_update, grad_key)

      # d. validation step
      if episode % print_iter == 0:
         validate_save, validate_sim = validate_jitted(policy, episode)
         print_save_validate(device, dtype, train, sol, validate_save, episode)
         model.validation = validate_sim

      model.policy = policy