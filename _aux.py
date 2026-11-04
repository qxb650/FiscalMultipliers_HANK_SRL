
import numpy as np
import jax
import jax.numpy as jnp
import pickle

from srl_repo_funcs import from_diff_to_cshare, outofbound_penalty, nondecreasing_penalty_a, generate_uniform_m0


def utility(c):
    return jnp.log(c)

def compute_Z(par, Y, Btilde_lag, Btilde):

    # compute bond level with smooth max
    B_lag = par['B_min'] + par['omega_B']*jnp.log(1+jnp.exp((Btilde_lag - par['B_min'])/par['omega_B']))
    B = par['B_min'] + par['omega_B']*jnp.log(1+jnp.exp((Btilde - par['B_min'])/par['omega_B']))

    # compute tax level
    T = (1+par['r_DSS'])*B_lag + par['G_DSS'] - B

    # compute Z
    Z = Y - T

    return Z

def next_period_B(device, dtype, par, B_lag, sigma_eps_B_tilde, key):

   B_DSS = par['B_DSS']
   rho_B = par['rho_B']

   # draw eps_B
   _, eps_B_key = jax.random.split(key)
   eps_B = sigma_eps_B_tilde * jax.random.normal(eps_B_key)
   
   # draw B from AR(1)
   B = (1 - rho_B) * B_DSS + rho_B * B_lag + eps_B

   return B

def draw_Bs(device, dtype, par, sigma_eps_B_tilde, key):

   B_DSS = par['B_DSS']
   rho_B = par['rho_B']

   B_std = sigma_eps_B_tilde/(jnp.sqrt(1-rho_B**2))
   
   # draw B_lag from ergodic distribution
   B_key, B_lag_key = jax.random.split(key) # KEY CHECK
   B_lag = B_DSS + B_std * jax.random.normal(B_lag_key)
   
   # draw B from AR(1)
   B = next_period_B(device, dtype, par, B_lag, sigma_eps_B_tilde, B_key)

   return (B_lag, B)

def penalize(par, train, policy):

   cshares = from_diff_to_cshare(par, train, policy)
   penalty = outofbound_penalty(cshares)+nondecreasing_penalty_a(par, cshares)

   return penalty

def policy_change(train, old_policy, new_policy):

   if train['use_diffs']:
      # compute 0.999 quantile of all absolute policy changes
      change = jax.tree_util.tree_map(
                        lambda old, new: jnp.quantile(jnp.abs(old - new), 0.999),
                        old_policy, new_policy,
                     )
      
      # return max across policy objects
      max_change = max(c.item() for c in change.values())

   else:
      max_change = jnp.quantile(jnp.abs(old_policy - new_policy), 0.999)

   return max_change

def gen_initial_guess(par, train):

   return train['policy_guess']*jnp.ones_like(par['m_grid'])

def gen_initial_guess_from_DSS(par, train, DSS):

   z_policies = []
   for i_z in range(par['N_z']):
      m_z = par['m_grid'][:,i_z]
      c_z = jnp.interp(m_z, DSS['m_endo'][i_z], DSS['c_endo'][i_z])
      c_z = c_z[:, None, :, :, :]
      z_policies.append(c_z)

   c = jnp.concatenate(z_policies, axis=1)
   c_shares = jnp.clip(c / par['m_grid'], train['policy_min'], train['policy_max'])

   return c_shares

def discretize_assets(amin,amax,n_a):

   # a. find maximum ubar of uniform grid corresponding to desired maximum amax of asset grid
   ubar = np.log(1 + np.log(1 + amax - amin))

   # b. make uniform grid
   u_grid = np.linspace(0,ubar,n_a)

   # c. double-exponentiate uniform grid and add amin to get grid from amin to amax
   return amin + np.exp(np.exp(u_grid) - 1) - 1

def clip_policy(train, policy):

   use_diffs = train['use_diffs']
   policy_min = train['policy_min']
   policy_max = train['policy_max']
   diff_min = train['diff_min']
   diff_max = train['diff_max']

   if use_diffs:
      policy['first_col'] = jnp.clip(policy['first_col'], min=policy_min, max=policy_max)
      policy['diff_col'] = jnp.clip(policy['diff_col'], min=diff_min, max=diff_max)

   else:
      policy = jnp.clip(policy, min=policy_min, max=policy_max)

   return policy

def print_func(model, episode, train_info, max_change):

   negU, Y_info = train_info

   Y_mean = Y_info['Y_mean']
   Y_min = Y_info['Y_min']
   Y_max = Y_info['Y_max']
   Y_low_bound_share = Y_info['Y_low_bound_share']
   Y_high_bound_share = Y_info['Y_high_bound_share']
   print(f'episode = {episode}\tU = {-negU:.3f}\tY_mean = {Y_mean:.3f}\t\tY_bound_shares = [{Y_low_bound_share:.0f}, {Y_high_bound_share:.0f}]\t\t[Y_min, Y_max] = [{Y_min:.3f},{Y_max:.3f}]\t\tmax change = {max_change:.5f}')

   model.sol.Y_mean = model.sol.Y_mean.at[episode].set(Y_mean)
   model.sol.U = model.sol.U.at[episode].set(-negU)
   model.sol.max_change = model.sol.max_change.at[episode].set(max_change)